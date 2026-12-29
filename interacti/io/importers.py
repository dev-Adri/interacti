"""Import CAD and mesh files as bodies. No Qt; safe to call from a worker thread.

    result = import_file("gripper.step", decompose=True, progress=lambda text, fraction: ...)
    scene.merge(result.scene_part)

`progress` may raise to cancel: the exception reaches the caller unchanged and helper processes are stopped.
"""
from __future__ import annotations

import json
import os
import re
import select
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..model import MAX_BREP, Body, MeshAsset, Scene, new_id
from . import _formats, _meshops as ops
from ._formats import ImportError_, RawFile, RawPart

__all__ = ["SUPPORTED", "FILE_FILTER", "UNITS", "ImportError_", "ImportResult", "import_file", "decompose_asset"]

SUPPORTED = {
    ".step": "STEP CAD", ".stp": "STEP CAD", ".iges": "IGES CAD", ".igs": "IGES CAD", ".brep": "OpenCASCADE BREP",
    ".stl": "STL mesh", ".obj": "Wavefront OBJ", ".glb": "glTF binary", ".gltf": "glTF", ".3mf": "3MF",
    ".ply": "PLY mesh", ".off": "OFF mesh",
}
UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}
DENSITY = 1000.0            # kg/m3
MIN_MASS = 0.001            # kg
MAX_TRIANGLES = 200_000     # per body
MAX_PIECES = 64             # disconnected pieces of one mesh that become separate bodies
CAD_TIMEOUT = 600.0         # s
BAKE_TIMEOUT = 120.0        # s, for keeping the exact CAD shapes
MAX_BREPS = 512 * 1024 ** 2 # bytes of exact CAD shapes per file
HULL_BUDGET = 120.0         # s, no new part is started after this
HULL_TIMEOUT = 180.0        # s, hard limit

_CAD = {".step": "step", ".stp": "step", ".iges": "iges", ".igs": "iges", ".brep": "brep"}
_LOADERS = {".stl": _formats.load_stl, ".obj": _formats.load_obj, ".glb": _formats.load_gltf,
            ".gltf": _formats.load_gltf, ".3mf": _formats.load_3mf, ".ply": _formats.load_ply,
            ".off": _formats.load_off}
_Y_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def _file_filter() -> str:
    def patterns(extensions):       # Qt's own dialog is case sensitive on Linux
        return " ".join(f"*{e} *{e.upper()}" for e in extensions)

    labels: dict[str, list] = {}
    for extension, label in SUPPORTED.items():
        labels.setdefault(label, []).append(extension)
    return ";;".join([f"All supported files ({patterns(SUPPORTED)})",
                      *(f"{label} ({patterns(e)})" for label, e in labels.items())])


FILE_FILTER = _file_filter()


@dataclass
class ImportResult:
    scene_part: Scene
    warnings: list[str] = field(default_factory=list)
    bounds_m: np.ndarray = field(default_factory=lambda: np.zeros((2, 3)))    # world [min, max], metres


class _Cancelled(BaseException):
    """Carries an exception raised by the caller's progress callback past our own error handling."""


def _ticker(progress):
    def tick(text: str, fraction: float):
        if progress is not None:
            try:
                progress(text, float(min(max(fraction, 0.0), 1.0)))
            except BaseException as e:
                raise _Cancelled() from e
    return tick


def import_file(path, *, unit: str | None = None, up: str = "auto", split: bool = True, decompose: bool = False,
                progress=None) -> ImportResult:
    """Read a CAD or mesh file. Raises ImportError_ with a readable message when that is not possible.

    unit: "mm" | "cm" | "m" | "in" for formats without reliable units; None = the format's default.
    up:   which file axis points up: "auto" (Y for glTF and OBJ, otherwise Z), "y" or "z".
    split: one body per part; otherwise everything becomes a single body.
    decompose: compute convex pieces for collisions, see `decompose_asset`.
    """
    path = Path(path)
    if unit is not None and unit not in UNITS:
        raise ImportError_(f"Unknown unit '{unit}'. Use one of: {', '.join(UNITS)}.")
    if up not in ("auto", "y", "z"):
        raise ImportError_("The up axis must be 'auto', 'y' or 'z'.")
    extension = path.suffix.lower()
    if extension not in SUPPORTED:
        raise ImportError_(f"{path.name}: this file type is not supported. Supported: {', '.join(SUPPORTED)}.")
    tick = _ticker(progress)
    try:
        if not path.is_file():
            raise ImportError_(f"{path.name} does not exist or is not a file.")
        if path.stat().st_size == 0:
            raise ImportError_(f"{path.name} is empty.")
        tick(f"Reading {path.name}", 0.0)
        with np.errstate(all="ignore"):
            raw = _read_cad(path, _CAD[extension], tick) if extension in _CAD else _LOADERS[extension](path)
            return _build(path, raw, unit, up, split, decompose, tick)
    except _Cancelled as e:
        raise e.__cause__
    except ImportError_:
        raise
    except OSError as e:
        raise ImportError_(f"{path.name} could not be read: {e.strerror or e}.") from e
    except MemoryError as e:
        raise ImportError_(f"{path.name} is damaged or too large for the available memory.") from e
    except Exception as e:  # parsers meet arbitrary garbage; never leak a traceback to the user
        raise ImportError_(f"{path.name} is damaged or uses an unsupported variant of the format "
                           f"({type(e).__name__}: {str(e)[:200]}).") from e


# -- building bodies ---------------------------------------------------------------------------------
@dataclass
class _Piece:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    color: list | None
    share: tuple | None = None      # equal keys = same shape up to translation
    solids: list = field(default_factory=list)      # [(key into RawFile.breps, matrix to world metres)]


def _build(path, raw: RawFile, unit, up, split, decompose, tick) -> ImportResult:
    warnings = list(raw.warnings)
    scale = UNITS[unit] if unit else raw.unit if raw.unit else 1.0 if raw.y_up else UNITS["mm"]
    if unit and path.suffix.lower() in _CAD and raw.unit:
        scale = raw.unit
        if unit != "mm":
            warnings.append("The CAD file states its own units, so the chosen import unit was not used.")
    y_up = raw.y_up if up == "auto" else up == "y"
    to_world = (_Y_UP if y_up else np.eye(4)) @ np.diag([scale, scale, scale, 1.0])

    pieces = _pieces(raw, to_world, split, warnings, tick)
    if not pieces:
        raise ImportError_(f"{path.name} contains no surfaces to import.")
    if not split and len(pieces) > 1:
        pieces = [_merge(pieces)]
    if len(pieces) == 1 and (not split or not pieces[0].name):
        pieces[0].name = path.stem
    _unique_names(pieces, path.stem)

    scene = Scene(name=path.stem)
    assets: dict[tuple, tuple] = {}
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    open_parts, flat_parts = [], []
    exact: dict[str, list] = {}         # asset id -> CAD shapes and their matrices to local millimetres
    for n, p in enumerate(pieces):
        if n % 16 == 0:
            tick("Creating bodies", 0.6 + 0.1 * n / len(pieces))
        v, f = p.vertices, p.faces
        lo, hi = np.minimum(lo, v.min(axis=0)), np.maximum(hi, v.max(axis=0))
        if p.share in assets:
            asset, volume, offset = assets[p.share]
            centroid = v[0] - offset
        else:
            volume, centroid, closed = ops.volume_properties(v, f)
            if volume <= 0:
                flat_parts.append(p.name)
            elif not closed:
                open_parts.append(p.name)
            local = v - centroid
            faces = f.astype(np.int32)
            local.setflags(write=False)
            faces.setflags(write=False)
            asset = MeshAsset(id=new_id("mesh"), name=p.name, vertices=local, faces=faces, source=path.name)
            scene.assets[asset.id] = asset
            if p.solids:
                exact[asset.id] = [(k, _local_mm(m, centroid)) for k, m in p.solids]
            if p.share is not None:
                assets[p.share] = asset, volume, v[0] - centroid
        body = Body(name=p.name, shape="mesh", size={}, asset=asset.id, position=centroid.tolist(),
                    mass=max(volume * DENSITY, MIN_MASS), group=path.stem if len(pieces) > 1 else "")
        if p.color is not None:
            body.color = [float(c) for c in p.color]
        scene.add_body(body)

    if exact:
        _keep_breps(scene.assets, exact, raw.breps, warnings, lambda t, x: tick(t, 0.7))

    if open_parts:
        warnings.append(f"{_listing(open_parts)}: the surface is not closed, so the mass was estimated from "
                        "the convex hull. Check it in the properties panel.")
    if flat_parts:
        warnings.append(f"{_listing(flat_parts)}: flat surface without volume; it may not collide properly.")
    if len(pieces) > 300:
        warnings.append(f"The file contains {len(pieces)} parts; the simulation may be slow.")
    _check_size(lo, hi, scale, warnings)

    if decompose:
        items = list(scene.assets.values())
        filled: set[int] = set()
        hulls = _hulls([(a.vertices, a.faces) for a in items], lambda t, x: tick(t, 0.7 + 0.3 * x), filled)
        failed = [a.name for a, h in zip(items, hulls) if not h and a.name not in flat_parts]
        for a, h in zip(items, hulls):
            a.hulls = h                 # not shared with anyone yet
        if failed:
            warnings.append(f"{_listing(failed)}: no detailed collision shape could be computed; "
                            "the convex hull is used instead, which closes holes and hollows. "
                            "Use Fit concave shape in the Inspector to try again.")
        if filled:
            warnings.append(_filled_warning([items[i].name for i in sorted(filled)]))
    scene.validate()
    tick("Done", 1.0)
    return ImportResult(scene, warnings, np.array([lo, hi]))


def _pieces(raw: RawFile, to_world, split, warnings, tick) -> list[_Piece]:
    cleaned: dict = {}
    out, reduced, kept_whole = [], 0, 0
    for n, part in enumerate(raw.parts):
        tick("Cleaning up meshes", 0.5 + 0.1 * n / len(raw.parts))
        if part.mesh not in cleaned:
            v, f = raw.meshes[part.mesh]
            shells, simplified, whole = _clean(v, f, split and raw.split)
            cleaned[part.mesh] = shells
            reduced += simplified
            kept_whole += whole
        m = to_world @ part.matrix
        if not np.isfinite(m).all():
            raise ImportError_("The file contains invalid (non-finite) placements.")
        if not len(cleaned[part.mesh]):
            continue
        mirrored = np.linalg.det(m[:3, :3]) < 0
        shape_key = tuple(np.round(m[:3, :3] / (np.abs(m[:3, :3]).max() or 1), 9).ravel()), float(np.abs(m[:3, :3]).max())
        shells = cleaned[part.mesh]
        for k, (v, f) in enumerate(shells):
            v = v @ m[:3, :3].T + m[:3, 3]
            if np.abs(v).max() > 1e6:
                raise ImportError_("The model is implausibly large or far from the origin. Check the import unit.")
            name = part.name if len(shells) == 1 else f"{part.name} {k + 1}".strip() if part.name else ""
            # a mesh that was split no longer matches its CAD shape
            solids = [(part.mesh, m)] if raw.exact and len(shells) == 1 else []
            out.append(_Piece(name, v, f[:, ::-1] if mirrored else f, part.color, (part.mesh, k, *shape_key), solids))
    if reduced:
        warnings.append(f"{reduced} detailed mesh(es) were simplified to about {MAX_TRIANGLES:,} triangles.")
    if kept_whole:
        warnings.append(f"The mesh consists of more than {MAX_PIECES} disconnected pieces, so it was kept as one body.")
    return out


def _clean(v, f, split):
    """[(vertices, faces)] per solid, plus whether it was simplified / had too many pieces to split."""
    v, f = np.asarray(v, float), np.asarray(f, np.int64)
    if len(f):
        v, f = ops.compact(v, f)
        if not np.isfinite(v).all():
            raise ImportError_("The file is damaged: it contains invalid (NaN or infinite) coordinates.")
        v, f = ops.weld(v, f)
    if not len(f) or not ops.areas(v, f).max() > 0:
        return [], False, False
    f, labels = ops.orient(v, f)
    count = int(labels.max()) + 1
    whole = split and count > MAX_PIECES
    if split and 1 < count <= MAX_PIECES:
        order = np.argsort(labels, kind="stable")
        groups = np.split(f[order], np.cumsum(np.bincount(labels))[:-1])
        shells = [ops.compact(v, g) for g in groups]
        # stray slivers left over from bad tessellation are not parts
        extent = [float(np.ptp(s[0], axis=0).max()) for s in shells]
        shells = [s for s, e in zip(shells, extent) if len(s[1]) >= 4 or e > 0.2 * max(extent)]
    else:
        shells = [(v, f)]
    simplified = False
    for i, (sv, sf) in enumerate(shells):
        if len(sf) > MAX_TRIANGLES * 1.05:
            sv, sf = ops.simplify(sv, sf, MAX_TRIANGLES)
            sv, sf = ops.weld(sv, sf, 1e-7)
            shells[i] = sv, ops.orient(sv, sf)[0]
            simplified = True
    return shells, simplified, whole


def _merge(pieces) -> _Piece:
    offsets = np.cumsum([0] + [len(p.vertices) for p in pieces[:-1]])
    v = np.concatenate([p.vertices for p in pieces])
    f = np.concatenate([p.faces + o for p, o in zip(pieces, offsets)])
    color = _formats.dominant([p.color for p in pieces], [ops.areas(p.vertices, p.faces).sum() for p in pieces])
    if len(f) > MAX_TRIANGLES * 1.5:
        v, f = ops.simplify(v, f, MAX_TRIANGLES)
        v, f = ops.compact(v, f)
    return _Piece("", v, f, color, solids=[s for p in pieces for s in p.solids])


def _unique_names(pieces, stem):
    used, total = set(), {}
    for p in pieces:
        p.name = re.sub(r"[\x00-\x1f\x7f]+", " ", p.name).strip()[:120]
        total[p.name] = total.get(p.name, 0) + 1
    counters: dict[str, int] = {}
    reserved = {n for n, k in total.items() if n and k == 1}
    for p in pieces:
        base, name = p.name or stem, p.name
        if not name or name in used:
            while True:
                counters[base] = counters.get(base, 0 if not p.name else 1) + 1
                name = f"{base} {counters[base]}"
                if name not in used and name not in reserved:
                    break
        used.add(name)
        p.name = name


def _listing(names, limit=3) -> str:
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _check_size(lo, hi, scale, warnings):
    size = float((hi - lo).max())
    if 0.0005 <= size <= 20:
        return
    if size < 1e-3:
        text = f"{size * 1e6:.3g} micrometres"
    else:
        text = f"{size:.4g} m"
    fits = [u for u, s in UNITS.items() if not np.isclose(s, scale) and 0.005 <= size / scale * s <= 5]
    hint = f" Try importing it with the unit set to {' or '.join(fits)}." if fits else " Check the unit in the source program."
    warnings.append(f"The imported model is {text} across, which looks {'too large' if size > 20 else 'too small'}.{hint}")


# -- helper process -----------------------------------------------------------------------------------
class _WorkerFailed(Exception):
    """The helper crashed or ran out of time."""


def _run_worker(args, tick, timeout):
    """Run _worker.py; raises ImportError_ for readable errors, _WorkerFailed for crashes and time-outs."""
    command = [sys.executable, "-I", str(Path(__file__).with_name("_worker.py")), *map(str, args)]
    end = time.monotonic() + timeout
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               start_new_session=True)
    try:
        buffer, last, error = b"", ("Working", 0.0), None
        while True:
            if time.monotonic() > end:
                raise _WorkerFailed("it took too long")
            if not select.select([process.stdout], [], [], 0.2)[0]:
                tick(*last)             # lets the caller cancel while the library is busy
                continue
            data = os.read(process.stdout.fileno(), 65536)
            if not data:
                break
            *lines, buffer = (buffer + data).split(b"\n")
            for line in lines:
                kind, _, rest = line.decode("utf-8", "replace").partition(" ")
                if kind == "P":
                    fraction, _, text = rest.partition(" ")
                    last = text, float(fraction)
                    tick(*last)
                elif kind == "E":
                    error = rest
        code = process.wait(timeout=30)
        if error:
            raise ImportError_(error)
        if code:
            raise _WorkerFailed("the geometry library crashed")
    except subprocess.TimeoutExpired as e:
        raise _WorkerFailed("it took too long") from e
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()


def _read_cad(path: Path, kind: str, tick) -> RawFile:
    if path.stat().st_size > _formats.MAX_FILE:
        raise ImportError_(f"{path.name} is larger than 2 GB, which is too big to import.")
    with open(path, "rb") as fh:
        head = fh.read(4096)
    if kind == "step" and b"ISO-10303-21" not in head:
        raise ImportError_(f"{path.name} is not a valid STEP file.")
    if kind == "brep" and b"CASCADE Topology" not in head and b"DBRep_DrawableShape" not in head:
        raise ImportError_(f"{path.name} is not a valid BREP file.")
    with tempfile.TemporaryDirectory(prefix="interacti-") as folder:
        try:
            _run_worker(["cad", path.resolve(), kind, folder], lambda t, x: tick(t, 0.5 * x), CAD_TIMEOUT)
        except _WorkerFailed as e:
            raise ImportError_(f"{path.name} could not be imported: {e}. The file may be damaged; "
                               "try exporting it again, or export a mesh format such as STL.") from e
        meta = json.loads(Path(folder, "meta.json").read_text())
        meshes, breps, room = {}, {}, MAX_BREPS
        for i in range(meta["count"]):
            with np.load(Path(folder, f"{i}.npz"), allow_pickle=False) as z:
                meshes[i] = z["v"], z["f"]
            brep = Path(folder, f"{i}.brep")
            size = brep.stat().st_size if brep.exists() else 0
            if 0 < size <= min(MAX_BREP, room):
                breps[i] = brep.read_bytes()
                room -= size
    parts = [RawPart(p["name"], p["mesh"], np.array(p["matrix"]), p["color"]) for p in meta["parts"]]
    # OpenCASCADE converts the declared unit to millimetres; BREP files have none and are mm by convention
    return RawFile(parts, meshes, unit=None if kind == "brep" else 1e-3, warnings=meta["warnings"],
                   exact=True, breps=breps)


def _local_mm(m, centroid):
    local = m[:3].copy()
    local[:, 3] -= centroid
    return (local * 1e3).tolist()


def _keep_breps(assets, exact, breps, warnings, tick):
    """Give each CAD asset its exact shape in local millimetres. Parts where that fails keep only their mesh."""
    # a merged body needs all of its shapes: a partial one would measure wrong distances
    jobs = [i for i, solids in exact.items() if all(k in breps for k, _ in solids)]
    if jobs:
        with tempfile.TemporaryDirectory(prefix="interacti-") as folder:
            for k in {k for i in jobs for k, _ in exact[i]}:
                Path(folder, f"{k}.brep").write_bytes(breps[k])
            Path(folder, "jobs.json").write_text(json.dumps([exact[i] for i in jobs]))
            try:
                _run_worker(["bake", folder], tick, BAKE_TIMEOUT)
            except (_WorkerFailed, ImportError_):
                pass            # whatever was finished before is still good
            room = MAX_BREPS
            for n, i in enumerate(jobs):
                baked = Path(folder, f"baked_{n}.brep")
                size = baked.stat().st_size if baked.exists() else 0
                if 0 < size <= min(MAX_BREP, room):
                    assets[i].brep = baked.read_bytes()     # not shared with anyone yet
                    room -= size
    lost = [assets[i].name for i in exact if not assets[i].brep]
    if lost:
        warnings.append(f"{_listing(lost)}: the exact CAD shape could not be kept, so only the mesh is available "
                        "for measuring.")


def _filled_warning(names) -> str:
    return (f"{_listing(names)}: too detailed to follow exactly, so the collision shape is approximate and some holes "
            "or hollows are closed.")


def _hulls(meshes, tick, filled: set) -> list[list]:
    """Convex pieces for each (vertices, faces); an empty list where that failed or time ran out.

    The indices of meshes whose pieces close a hole or hollow are added to ``filled``.
    """
    results = [[] for _ in meshes]
    with tempfile.TemporaryDirectory(prefix="interacti-") as folder:
        for i, (v, f) in enumerate(meshes):
            np.savez(Path(folder, f"{i}.npz"), v=v, f=f)
        start = time.monotonic()
        while True:
            left = start + HULL_TIMEOUT - time.monotonic()
            crashed = False
            if left > 0:
                try:
                    _run_worker(["hulls", folder, max(1.0, start + HULL_BUDGET - time.monotonic())], tick, left)
                except (_WorkerFailed, ImportError_):
                    crashed = True
            for i in range(len(meshes)):
                done = Path(folder, f"hulls_{i}.npz")
                if done.exists():
                    with np.load(done, allow_pickle=False) as z:
                        results[i] = [(z[f"v{k}"], z[f"f{k}"]) for k in range(sum(n[0] == "v" for n in z.files))]
                        if z["filled"]:
                            filled.add(i)
                    done.unlink()
                    Path(folder, f"{i}.npz").unlink()
            todo = sorted((p for p in Path(folder).glob("[0-9]*.npz")), key=lambda p: int(p.stem))
            if not crashed or not todo or time.monotonic() - start > HULL_BUDGET:
                return results
            todo[0].unlink()        # the one it failed on; carry on with the others
            if len(todo) == 1:
                return results


def decompose_asset(asset: MeshAsset, progress=None, warnings: list[str] | None = None) -> MeshAsset:
    """A copy of the asset (with a new id) whose `hulls` are convex pieces that leave holes, slots and hollows open.

    A convex mesh gets exactly one. Always starts from the mesh, not from earlier hulls. If the mesh is too complex the
    pieces are approximate; a message is added to `warnings` when that closes a hole or hollow.
    Takes seconds for complex shapes: call it from a worker thread.
    """
    tick = _ticker(progress)
    try:
        filled: set[int] = set()
        hulls = _hulls([(asset.vertices, asset.faces)], tick, filled)[0]
        tick("Done", 1.0)
    except _Cancelled as e:
        raise e.__cause__
    except (OSError, MemoryError) as e:
        raise ImportError_(f"{asset.name}: the collision shape could not be computed ({e}).") from e
    if not hulls:
        raise ImportError_(f"{asset.name}: no convex pieces could be computed. The mesh may be flat or too complex.")
    if filled and warnings is not None:
        warnings.append(_filled_warning([asset.name]))
    return MeshAsset(id=new_id("mesh"), name=asset.name, vertices=asset.vertices, faces=asset.faces,
                     source=asset.source, hulls=hulls, brep=asset.brep)
