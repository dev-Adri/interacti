"""`.interacti` project files: a zip holding project.json, meshes/<asset id>.npz and, for CAD parts, breps/<asset id>.brep."""
from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
import zipfile
from dataclasses import MISSING, fields
from pathlib import Path

import numpy as np

from .. import __version__
from ..model import MAX_BREP, SHAPE_DEFAULTS, Body, Constraint, Coupling, MeshAsset, PoseControl, Scene, World

FORMAT = "interacti-project"
FORMAT_VERSION = 1
EXTENSION = ".interacti"
MAX_JSON = 256 * 1024 ** 2          # decompressed sizes
MAX_TOTAL = 4 * 1024 ** 3
MAX_ENTRIES = 20_000


class ProjectError(ValueError):
    """The project cannot be saved or opened; the message is meant for the user."""


# -- saving ------------------------------------------------------------------------------------------
def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"cannot store a {type(o).__name__}")


def atomic_write(path, write) -> None:
    """Call write(file) on a temporary neighbour, then move it over ``path``. The old file survives any failure."""
    path = Path(path).resolve()         # write through symbolic links
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name[:60]}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            write(fh)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            mode = path.stat().st_mode & 0o777
        except FileNotFoundError:
            mask = os.umask(0)
            os.umask(mask)
            mode = 0o666 & ~mask
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _asset_bytes(a: MeshAsset) -> bytes:
    arrays = {"vertices": np.asarray(a.vertices), "faces": np.asarray(a.faces)}
    for i, (v, f) in enumerate(a.hulls):
        arrays[f"hull{i}_vertices"], arrays[f"hull{i}_faces"] = np.asarray(v), np.asarray(f)
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **arrays)
    return buffer.getvalue()


def save_project(scene: Scene, path) -> None:
    """Write atomically. Only assets used by a body are stored. Raises ProjectError; the old file is kept then."""
    path = Path(path)
    try:
        scene.validate()
        used = {b.asset for b in scene.bodies.values() if b.shape == "mesh"}
        assets, entries, breps = [], [], []
        for i, a in enumerate(a for a in scene.assets.values() if a.id in used):
            safe = re.fullmatch(r"[A-Za-z0-9_-]{1,100}", a.id)
            stem = a.id if safe else f"asset.{i}"
            entry = f"meshes/{stem}.npz"
            assets.append({"id": a.id, "name": a.name, "source": a.source, "file": entry, "hulls": len(a.hulls),
                           "trust_hulls": a.trust_hulls})
            entries.append((entry, a))
            if a.brep:
                if len(a.brep) > MAX_BREP:
                    raise ProjectError(f"{path.name} was not saved: the CAD shape of '{a.name}' is too large.")
                assets[-1]["brep"] = f"breps/{stem}.brep"
                breps.append((assets[-1]["brep"], a.brep))
        document = {"format": FORMAT, "format_version": FORMAT_VERSION, "app_version": __version__,
                    "scene": scene.to_dict(), "assets": assets}
        text = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=1, default=_plain).encode("utf-8")

        def write(fh):
            with zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
                z.writestr("project.json", text)
                for entry, a in entries:
                    z.writestr(entry, _asset_bytes(a))
                for entry, data in breps:
                    z.writestr(entry, data)

        atomic_write(path, write)
    except ProjectError:
        raise
    except OSError as e:
        raise ProjectError(f"{path.name} could not be saved: {e.strerror or e}.") from e
    except (ValueError, TypeError, OverflowError, MemoryError) as e:
        raise ProjectError(f"{path.name} was not saved: {e}") from e


# -- loading -----------------------------------------------------------------------------------------
def load_project(path) -> Scene:
    path = Path(path)
    try:
        with zipfile.ZipFile(path) as z:
            return _load(z, path.name)
    except ProjectError:
        raise
    except FileNotFoundError as e:
        raise ProjectError(f"{path.name} does not exist.") from e
    except zipfile.BadZipFile as e:
        raise ProjectError(f"{path.name} is not an Interacti project, or it is damaged.") from e
    except OSError as e:
        raise ProjectError(f"{path.name} could not be opened: {e.strerror or e}.") from e
    except MemoryError as e:
        raise ProjectError(f"{path.name} is damaged or too large for the available memory.") from e
    except Exception as e:      # anything a hand-edited or corrupted file can provoke
        raise ProjectError(f"{path.name} is damaged: {str(e)[:300] or type(e).__name__}") from e


def _check_archive(infos, limit, what):
    if len(infos) > MAX_ENTRIES:
        raise ProjectError(f"{what} contains too many entries.")
    names = set()
    for i in infos:
        n = i.filename
        if n.startswith(("/", "\\")) or "\\" in n or ":" in n or ".." in n.split("/") or "\0" in n:
            raise ProjectError(f"{what} contains an unsafe file name ('{n[:60]}') and was not opened.")
        if n in names:
            raise ProjectError(f"{what} is damaged: '{n[:60]}' appears twice.")
        if i.flag_bits & 1:
            raise ProjectError(f"{what} is encrypted, which is not supported.")
        names.add(n)
    if sum(i.file_size for i in infos) > limit:     # zipfile never yields more than the declared size
        raise ProjectError(f"{what} unpacks to an unreasonable size and was not opened.")
    return names


def _load(z: zipfile.ZipFile, name: str) -> Scene:
    names = _check_archive(z.infolist(), MAX_TOTAL, name)
    if "project.json" not in names:
        raise ProjectError(f"{name} is not an Interacti project.")
    if z.getinfo("project.json").file_size > MAX_JSON:
        raise ProjectError(f"{name} unpacks to an unreasonable size and was not opened.")

    def no_constant(text):
        raise ValueError(f"contains the invalid number {text}")

    try:
        d = json.loads(z.read("project.json").decode("utf-8"), parse_constant=no_constant)
    except RecursionError as e:
        raise ProjectError(f"{name} is damaged.") from e
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ProjectError(f"{name} is not an Interacti project.")
    version = d.get("format_version")
    if type(version) is not int or version < 1:
        raise ProjectError(f"{name} is damaged: it has no valid format version.")
    if version > FORMAT_VERSION:
        raise ProjectError(f"{name} was made with a newer version of Interacti ({str(d.get('app_version', '?'))[:20]}). "
                           "Update Interacti to open it.")
    scene = d.get("scene")
    _check_scene(scene)
    assets = {}
    for a in _typed(d.get("assets", []), list, "assets"):
        _typed(a, dict, "assets")
        for key in ("id", "name", "source", "file"):
            _typed(a.get(key), str, f"assets: {key}")
        if a["file"] not in names:
            raise ProjectError(f"{name} is damaged: the mesh of '{a['name']}' is missing.")
        assets[a["id"]] = asset = _load_asset(z.read(a["file"]), a)
        brep = _typed(a.get("brep", ""), str, "assets: brep")       # absent in older projects and for plain meshes
        if brep:
            if brep not in names:
                raise ProjectError(f"{name} is damaged: the CAD shape of '{a['name']}' is missing.")
            if z.getinfo(brep).file_size > MAX_BREP:
                raise ProjectError(f"{name} unpacks to an unreasonable size and was not opened.")
            asset.brep = z.read(brep)       # only ever parsed in the helper process
    return Scene.from_dict(scene, assets)


def _load_asset(data: bytes, a: dict) -> MeshAsset:
    label = f"The mesh '{a['name']}'"
    with zipfile.ZipFile(io.BytesIO(data)) as inner:
        _check_archive(inner.infolist(), MAX_TOTAL, label)
    with np.load(io.BytesIO(data), allow_pickle=False) as n:
        count = _typed(a.get("hulls", 0), int, "hulls")
        if not 0 <= count <= MAX_ENTRIES:
            raise ProjectError(f"{label} is damaged.")
        vertices, faces = _mesh_arrays(n["vertices"], n["faces"], label)
        hulls = [_mesh_arrays(n[f"hull{i}_vertices"], n[f"hull{i}_faces"], label) for i in range(count)]
    trust = _typed(a.get("trust_hulls", False), bool, "assets: trust_hulls")        # absent in older projects
    return MeshAsset(id=a["id"], name=a["name"], vertices=vertices, faces=faces, source=a["source"], hulls=hulls,
                     trust_hulls=trust)


def _mesh_arrays(v, f, label):
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind != "f" or f.ndim != 2 or f.shape[1] != 3 \
            or f.dtype.kind not in "iu" or not len(v) or not len(f) or not np.isfinite(v).all() \
            or f.min() < 0 or f.max() >= len(v):
        raise ProjectError(f"{label} is damaged.")
    v.setflags(write=False)
    f.setflags(write=False)
    return v, f


# The model trusts its own field types, so check a file's against the dataclass defaults before building it
def _typed(value, kind, where):
    ok = isinstance(value, kind) and not (kind is not bool and isinstance(value, bool))
    if not ok:
        raise ValueError(f"'{where}' has an unexpected value")
    return value


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"'{where}' is not a valid number")


def _check_object(kind, data, need_id=True):
    _typed(data, dict, kind.__name__)
    label = str(data.get("name", kind.__name__))[:60]
    if need_id:
        _typed(data.get("id"), str, f"{label}: id")
    for f in fields(kind):
        if f.name not in data:
            continue
        value, where = data[f.name], f"{label}: {f.name}"
        default = f.default if f.default is not MISSING else f.default_factory()
        if default is None:                                 # asset, body_a, body_b
            if value is not None:
                _typed(value, str, where)
        elif isinstance(default, bool):
            _typed(value, bool, where)
        elif isinstance(default, (int, float)):
            _number(value, where)
        elif isinstance(default, str):
            _typed(value, str, where)
        elif isinstance(default, dict):
            for k, v in _typed(value, dict, where).items():
                _number(v, f"{where}.{k}")
        elif f.name != "channels":                          # fixed-length vectors
            if len(_typed(value, list, where)) != len(default):
                raise ValueError(f"'{where}' must have {len(default)} numbers")
            for v in value:
                _number(v, where)


def _check_scene(d):
    _typed(d, dict, "scene")
    for key in ("name", "notes"):
        _typed(d.get(key, ""), str, key)
    _check_object(World, d.get("world", {}), need_id=False)
    ids = {}
    for key, kind in (("bodies", Body), ("constraints", Constraint), ("couplings", Coupling), ("controls", PoseControl)):
        ids[key] = set()
        for o in _typed(d.get(key, []), list, key):
            _check_object(kind, o)
            if o["id"] in ids[key]:
                raise ValueError(f"the id {o['id'][:40]} is used twice")
            ids[key].add(o["id"])
    for b in d.get("bodies", []):
        required = SHAPE_DEFAULTS.get(b.get("shape", "box"), {})
        missing = set(required) - set(b.get("size", required))
        if missing:
            raise ValueError(f"{b.get('name', 'Body')}: its {', '.join(sorted(missing))} is missing")
    for c in d.get("controls", []):
        for ch in _typed(c.get("channels", []), list, "channels"):
            _typed(ch, dict, "channel")
            _typed(ch.get("constraint"), str, "channel: constraint")
            for key in ("axis", "at0", "at1"):
                _number(ch.get(key), f"channel: {key}")
    for name, values in _typed(d.get("presets", {}), dict, "presets").items():
        for k, v in _typed(values, dict, f"preset {name}").items():
            _number(v, f"preset {name}")
    _typed(d.get("collisions_enabled", True), bool, "collisions_enabled")
    for pose in _typed(d.get("reference", {}), dict, "reference").values():
        if [len(_typed(v, list, "reference")) for v in _typed(pose, list, "reference")] != [3, 4]:
            raise ValueError("'reference' has an unexpected value")
        for v in pose[0] + pose[1]:
            _number(v, "reference")
        if not any(pose[1]):
            raise ValueError("'reference' has an unexpected value")
    for change in _typed(d.get("drag_changes", {}), dict, "drag_changes").values():
        if len(_typed(change, list, "drag_changes")) != 2:
            raise ValueError("'drag_changes' has an unexpected value")
        for pair in change:
            if len(_typed(pair, list, "drag_changes")) != 2:
                raise ValueError("'drag_changes' has an unexpected value")
            for v in pair:
                _number(v, "drag_changes")
    for pair in _typed(d.get("exclusions", []), list, "exclusions"):
        if len(_typed(pair, list, "exclusions")) != 2 or not all(isinstance(x, str) for x in pair):
            raise ValueError("'exclusions' has an unexpected value")
