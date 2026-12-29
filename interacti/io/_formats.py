"""Mesh file parsers. Each returns a `RawFile` in the file's own units and axes.

STL, OBJ, glTF and 3MF are parsed here rather than by trimesh to keep object names, instancing and
units, to work without lxml, and to control which other files an untrusted file may open.
"""
from __future__ import annotations

import base64
import io
import json
import re
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from ._meshops import areas, triangulate

MAX_FILE = 2 * 1024 ** 3
MAX_ELEMENTS = 60_000_000      # vertices or indices in one array


class ImportError_(ValueError):
    """The file cannot be imported; the message is meant for the user."""


@dataclass
class RawPart:
    name: str
    mesh: object                        # key into RawFile.meshes
    matrix: np.ndarray = field(default_factory=lambda: np.eye(4))
    color: list | None = None           # sRGB + alpha, 0..1


@dataclass
class RawFile:
    parts: list[RawPart] = field(default_factory=list)
    meshes: dict = field(default_factory=dict)      # key -> (vertices, faces)
    unit: float | None = None           # metres per file unit when the file (or its format) defines it
    y_up: bool = False
    split: bool = False                 # disconnected pieces are separate parts
    warnings: list[str] = field(default_factory=list)
    exact: bool = False                 # CAD: every mesh stands for an exact shape
    breps: dict = field(default_factory=dict)       # key into meshes -> exact CAD shape (bytes), file units


def read_bytes(path: Path) -> bytes:
    if path.stat().st_size > MAX_FILE:
        raise ImportError_(f"{path.name} is larger than 2 GB, which is too big to import.")
    return path.read_bytes()


def sibling(base: Path, uri: str) -> Path:
    """Resolve a file referenced by an untrusted file; only its own folder (and below) is allowed."""
    name = unquote(uri).replace("\\", "/")
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", name) or name.startswith("/") or "\0" in name:
        raise ImportError_(f"The file refers to '{uri[:80]}', which is outside its own folder.")
    folder = base.parent.resolve()
    target = (folder / name).resolve()
    if not target.is_relative_to(folder):
        raise ImportError_(f"The file refers to '{uri[:80]}', which is outside its own folder.")
    if not target.is_file():
        raise ImportError_(f"The companion file '{uri[:80]}' is missing. Keep it in the same folder as {base.name}.")
    return target


def dominant(colors, weights):
    """The colour covering the most area. colors: list of colour|None."""
    total = {}
    for c, w in zip(colors, weights):
        key = None if c is None else tuple(c)
        total[key] = total.get(key, 0.0) + float(w)
    best = max(total, key=total.get) if total else None
    return None if best is None else list(best)


def average_color(rgba, v, f, per_face=False):
    """Area-weighted mean of per-vertex or per-face colours (0..1)."""
    rgba = np.asarray(rgba, float)
    if rgba.ndim != 2 or rgba.shape[1] < 3 or len(rgba) != (len(f) if per_face else len(v)) or not len(f):
        return None
    if rgba.shape[1] == 3:
        rgba = np.column_stack([rgba, np.ones(len(rgba))])
    w = areas(v, f)
    c = rgba if per_face else rgba[f].mean(axis=1)
    mean = np.average(c[:, :4], axis=0, weights=w if w.sum() > 0 else None)
    return np.clip(mean, 0, 1).tolist() if np.isfinite(mean).all() else None


def to_srgb(rgb):
    c = np.clip(np.asarray(rgb, float), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def to_linear(rgb):
    c = np.clip(np.asarray(rgb, float), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# -- STL ------------------------------------------------------------------------------------------
def load_stl(path: Path) -> RawFile:
    data = read_bytes(path)
    raw = RawFile(split=True)
    count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    expected = 84 + 50 * count
    looks_ascii = data[:512].lstrip().lower().startswith(b"solid") and b"facet" in data[:4096].lower()
    if len(data) >= 84 and (expected == len(data) or (count and expected < len(data) and not looks_ascii)):
        record = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        v = np.frombuffer(data, record, count, 84)["v"].reshape(-1, 3).astype(float)
        raw.meshes[0] = v, np.arange(len(v)).reshape(-1, 3)
        raw.parts.append(RawPart("", 0))
        return raw
    if not looks_ascii:
        if len(data) >= 84 and count and not data.lstrip().lower().startswith(b"solid"):
            raise ImportError_(f"The STL file is incomplete: it announces {count:,} triangles but is cut short.")
        raise ImportError_("This is not a valid STL file, or it contains no triangles.")
    text = data.decode("utf-8", "replace")
    marks = [m for m in re.finditer(r"^[ \t]*(end)?solid\b([^\r\n]*)", text, re.I | re.M)]
    starts = [m for m in marks if not m.group(1)]
    for i, m in enumerate(starts):
        chunk = text[m.end(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        numbers = re.findall(r"vertex[ \t]+(\S+)[ \t]+(\S+)[ \t]+(\S+)", chunk, re.I)
        if not numbers:
            continue
        if len(numbers) % 3 or len(numbers) != 3 * len(re.findall(r"^[ \t]*facet\b", chunk, re.I | re.M)):
            raise ImportError_("The STL file is damaged or incomplete.")
        v = np.array(numbers, dtype=float)
        raw.meshes[i] = v, np.arange(len(v)).reshape(-1, 3)
        raw.parts.append(RawPart(m.group(2).strip(), i))
    if len(raw.parts) == 1:
        raw.parts[0].name = ""      # usually exporter boilerplate; the file name says more
    return raw


# -- PLY / OFF ---------------------------------------------------------------------------------
def load_ply(path: Path) -> RawFile:
    from trimesh.exchange.ply import load_ply as parse
    data = read_bytes(path)
    if not data.startswith(b"ply"):
        raise ImportError_("This is not a valid PLY file.")
    return _from_kwargs(parse(io.BytesIO(data), skip_materials=True))


def load_off(path: Path) -> RawFile:
    from trimesh.exchange.off import load_off as parse
    data = read_bytes(path)
    if b"OFF" not in data[:200].upper():
        raise ImportError_("This is not a valid OFF file.")
    return _from_kwargs(parse(io.BytesIO(data)))


def _from_kwargs(k) -> RawFile:
    v = k.get("vertices")
    f = k.get("faces")
    if v is None or not len(v):
        raise ImportError_("The file contains no geometry.")
    if f is None or not len(f):
        raise ImportError_("The file contains only points, no surface. Create a mesh from the point cloud first.")
    v, f = np.asarray(v, float), np.asarray(f).astype(np.int64).reshape(-1, 3)
    check_faces(v, f)
    color = None
    for key, per_face in (("face_colors", True), ("vertex_colors", False)):
        c = k.get(key)
        if c is not None and color is None:
            c = np.asarray(c)
            color = average_color(c / (255.0 if c.dtype.kind in "ui" else 1.0), v, f, per_face)
    return RawFile(parts=[RawPart("", 0, color=color)], meshes={0: (v, f)}, split=True)


def check_faces(v, f):
    if len(f) and (f.min() < 0 or f.max() >= len(v)):
        raise ImportError_("The file is damaged: a face refers to a vertex that does not exist.")


# -- OBJ ------------------------------------------------------------------------------------------
def load_obj(path: Path) -> RawFile:
    text = read_bytes(path).decode("utf-8", "replace").replace("\\\r\n", " ").replace("\\\n", " ")
    raw = RawFile(y_up=True)
    vertices, colors = [], {}
    objects = {("", 0): {}}                 # (name, serial) -> material -> polygons
    current, material, materials = objects["", 0], None, {}
    has_o = re.search(r"^\s*o\s", text, re.M) is not None
    serial = 0
    for number, line in enumerate(text.splitlines(), 1):
        t = line.split()
        if not t:
            continue
        key = t[0]
        try:
            if key == "v":
                vertices.append((float(t[1]), float(t[2]), float(t[3])))
                if len(t) >= 7:
                    colors[len(vertices) - 1] = (float(t[4]), float(t[5]), float(t[6]))
            elif key == "f":
                n = len(vertices)
                polygon = [int(x.split("/", 1)[0]) for x in t[1:] if x[0] != "#"]
                if 0 in polygon:
                    raise ValueError("vertex index 0")
                current.setdefault(material, []).append([i - 1 if i > 0 else n + i for i in polygon])
            elif key == "o" or (key == "g" and not has_o):
                name = line.strip()[1:].strip()
                serial += key == "o"        # a group may be continued later, an object may not
                current = objects.setdefault((name, serial), {})
            elif key == "usemtl":
                material = line.strip()[6:].strip()
            elif key == "mtllib":
                name = line.strip()[6:].strip()
                try:
                    materials.update(_load_mtl(read_bytes(sibling(path, name))))
                except (ImportError_, OSError) as e:
                    raw.warnings.append(f"Colours were not loaded. {e}")
        except (ValueError, IndexError) as e:
            raise ImportError_(f"The OBJ file is damaged at line {number}: '{line.strip()[:60]}'.") from e
    v = np.array(vertices, float).reshape(-1, 3)
    vc = None
    if colors and len(colors) == len(v):
        vc = np.array([colors[i] for i in range(len(v))])
        vc = vc / 255 if vc.max() > 1 else vc
    for i, ((name, _), by_material) in enumerate(objects.items()):
        fs, cs = [], []
        for m, polygons in by_material.items():
            try:
                f = triangulate(v, polygons)
            except IndexError as e:
                raise ImportError_("The OBJ file is damaged: a face refers to a vertex that does not exist.") from e
            fs.append(f)
            cs.append(materials.get(m))
        if not fs or not sum(map(len, fs)):
            continue
        color = dominant(cs, [areas(v, f).sum() for f in fs])
        f = np.concatenate(fs)
        if vc is not None:
            color = average_color(vc, v, f) or color
        raw.meshes[i] = v, f
        raw.parts.append(RawPart(name if name not in ("default", "(null)", "off") else "", i, color=color))
    raw.split = len(raw.parts) == 1 and not raw.parts[0].name
    return raw


def _load_mtl(data: bytes) -> dict:
    out, name = {}, None
    for line in data.decode("utf-8", "replace").splitlines():
        t = line.split()
        if not t:
            continue
        try:
            if t[0] == "newmtl":
                name = line.strip()[6:].strip()
            elif name is not None and t[0] == "Kd" and len(t) >= 4:
                alpha = out.get(name, [0, 0, 0, 1.0])[3]
                out[name] = [min(max(float(x), 0.0), 1.0) for x in t[1:4]] + [alpha]
            elif name is not None and t[0] in ("d", "Tr"):
                x = float(t[-1])
                out.setdefault(name, [0.8, 0.8, 0.8, 1.0])[3] = min(max(x if t[0] == "d" else 1 - x, 0.0), 1.0)
        except ValueError:
            continue
    return {k: c for k, c in out.items() if np.isfinite(c).all()}


# -- glTF -----------------------------------------------------------------------------------------
_COMPONENT = {5120: "<i1", 5121: "<u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
_EXTENSIONS_OK = {"KHR_mesh_quantization", "KHR_texture_transform", "KHR_lights_punctual", "KHR_texture_basisu",
                  "EXT_texture_webp", "EXT_texture_avif", "KHR_draco_mesh_compression"}


class _Gltf:
    def __init__(self, path: Path):
        self.path = path
        self.raw = RawFile(unit=1.0, y_up=True)
        data = read_bytes(path)
        self.binary = None
        if data[:4] == b"glTF":
            data = self.chunks(data)
        try:
            self.doc = json.loads(data.decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError, RecursionError) as e:
            raise ImportError_("This is not a valid glTF file.") from e
        if not isinstance(self.doc, dict) or not str(self.doc.get("asset", {}).get("version", "")).startswith("2"):
            raise ImportError_("Only glTF version 2 files are supported. Re-export the model as glTF 2.0.")
        for name in self.doc.get("extensionsRequired", []):
            if name == "EXT_meshopt_compression":
                raise ImportError_("This file uses meshopt compression, which is not supported. "
                                   "Re-export it without compression.")
            if name not in _EXTENSIONS_OK and not name.startswith("KHR_materials"):
                raise ImportError_(f"This file needs the glTF extension '{name}', which is not supported.")
        self.buffers = {}

    def chunks(self, data):
        if len(data) < 20:
            raise ImportError_("The GLB file is incomplete.")
        version, length = struct.unpack_from("<II", data, 4)
        if version != 2:
            raise ImportError_("Only glTF version 2 files are supported. Re-export the model as glTF 2.0.")
        if length > len(data):
            raise ImportError_("The GLB file is incomplete: it was cut short.")
        at, text = 12, None
        while at + 8 <= length:
            size, kind = struct.unpack_from("<II", data, at)
            chunk = data[at + 8: at + 8 + size]
            if len(chunk) < size:
                raise ImportError_("The GLB file is incomplete: it was cut short.")
            if kind == 0x4E4F534A and text is None:
                text = chunk
            elif kind == 0x004E4942 and self.binary is None:
                self.binary = chunk
            at += 8 + size
        if text is None:
            raise ImportError_("The GLB file is damaged: it has no scene description.")
        return text

    def buffer(self, i):
        if i not in self.buffers:
            uri = self.doc["buffers"][i].get("uri")
            if uri is None:
                if i or self.binary is None:
                    raise ImportError_("The glTF file is damaged: its geometry data is missing.")
                self.buffers[i] = self.binary
            elif uri.startswith("data:"):
                self.buffers[i] = base64.b64decode(uri.split(",", 1)[1])
            else:
                self.buffers[i] = read_bytes(sibling(self.path, uri))
        return self.buffers[i]

    def view(self, index, offset, dtype, count, width):
        view = self.doc["bufferViews"][index]
        if "EXT_meshopt_compression" in view.get("extensions", {}):
            raise ImportError_("This file uses meshopt compression, which is not supported. "
                               "Re-export it without compression.")
        start, item = int(view.get("byteOffset", 0)), dtype.itemsize * width
        stride = int(view.get("byteStride", 0)) or item
        offset, length = int(offset), int(view["byteLength"])
        data = memoryview(self.buffer(view["buffer"]))[start: start + length]
        if min(start, offset, stride, length) < 0 or len(data) < length \
                or (count and offset + stride * (count - 1) + item > length):
            raise ImportError_("The glTF file is damaged: its geometry data is incomplete.")
        if not count:
            return np.zeros((0, width), dtype)
        return np.ndarray((count, width), dtype, data, offset, (stride, dtype.itemsize))

    def accessor(self, i, normalize=False):
        if not isinstance(i, int) or i < 0:
            raise ImportError_("The glTF file is damaged.")
        a = self.doc["accessors"][i]
        count, width, dtype = int(a["count"]), _WIDTH[a["type"]], np.dtype(_COMPONENT[a["componentType"]])
        if not 0 <= count <= MAX_ELEMENTS:
            raise ImportError_("The glTF file is damaged or far too large.")
        out = np.array(self.view(a["bufferView"], a.get("byteOffset", 0), dtype, count, width)) \
            if "bufferView" in a else np.zeros((count, width), dtype)
        if "sparse" in a:
            s = a["sparse"]
            n = int(s["count"])
            where = self.view(s["indices"]["bufferView"], s["indices"].get("byteOffset", 0),
                              np.dtype(_COMPONENT[s["indices"]["componentType"]]), n, 1)[:, 0]
            out[where] = self.view(s["values"]["bufferView"], s["values"].get("byteOffset", 0), dtype, n, width)
        if dtype.kind != "f" and (normalize or a.get("normalized")):
            out = np.maximum(out / float(np.iinfo(dtype).max), -1.0)
        return out

    def material(self, i):
        """Linear RGBA factor, or None."""
        if i is None:
            return None
        m = self.doc["materials"][i]
        c = m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
        c = [float(x) for x in c]
        return np.array(c if m.get("alphaMode") == "BLEND" else [*c[:3], 1.0])

    def mesh(self, index, joints=None):
        """(vertices, faces, sRGB colour | None) of all primitives together."""
        vs, fs, colors, weights, base = [], [], [], [], 0
        for p in self.doc["meshes"][index]["primitives"]:
            attributes, mode = p.get("attributes", {}), p.get("mode", 4)
            if "POSITION" not in attributes:
                continue
            if mode not in (4, 5, 6):
                self.warn("Points and lines in the file were ignored.")
                continue
            if "KHR_draco_mesh_compression" in p.get("extensions", {}) and \
                    "bufferView" not in self.doc["accessors"][attributes["POSITION"]]:
                raise ImportError_("This file uses Draco compression, which is not supported. Re-export it with "
                                   "compression turned off (in Blender: glTF export > Data > Compression).")
            v = self.accessor(attributes["POSITION"]).astype(float)
            i = self.accessor(p["indices"])[:, 0].astype(np.int64) if "indices" in p else np.arange(len(v))
            if mode == 4:
                f = i[: len(i) // 3 * 3].reshape(-1, 3)
            elif mode == 5:
                f = np.stack([i[:-2], i[1:-1], i[2:]], 1)
                f[1::2] = f[1::2, ::-1]
            else:
                f = np.stack([np.full(max(len(i) - 2, 0), i[0] if len(i) else 0), i[1:-1], i[2:]], 1)
            check_faces(v, f)
            if joints is not None and "JOINTS_0" in attributes and "WEIGHTS_0" in attributes:
                j = self.accessor(attributes["JOINTS_0"]).astype(int)
                w = self.accessor(attributes["WEIGHTS_0"], normalize=True).astype(float)
                w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
                h = np.column_stack([v, np.ones(len(v))])
                v = sum(w[:, k, None] * np.einsum("nij,nj->ni", joints[j[:, k]][:, :3], h) for k in range(4))
            color = self.material(p.get("material"))
            if "COLOR_0" in attributes:
                mean = average_color(self.accessor(attributes["COLOR_0"], normalize=True), v, f)
                if mean is not None:
                    color = np.array(mean) * (color if color is not None else 1.0)
            colors.append(None if color is None else [*to_srgb(color[:3]).tolist(), float(np.clip(color[3], 0, 1))])
            weights.append(areas(v, f).sum())
            vs.append(v)
            fs.append(f + base)
            base += len(v)
        if not vs:
            return None
        return np.concatenate(vs), np.concatenate(fs), dominant(colors, weights)

    def warn(self, text):
        if text not in self.raw.warnings:
            self.raw.warnings.append(text)

    @staticmethod
    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        from ..mathx import matrix
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        return matrix(np.array(node.get("translation", (0, 0, 0)), float), [w, x, y, z], node.get("scale", (1, 1, 1)))

    def load(self):
        nodes = self.doc.get("nodes", [])
        scenes = self.doc.get("scenes")
        if scenes:
            roots = scenes[self.doc.get("scene", 0)].get("nodes", [])
        else:
            children = {c for n in nodes for c in n.get("children", [])}
            roots = [i for i in range(len(nodes)) if i not in children]
        world, order, stack = {}, [], [(i, np.eye(4)) for i in reversed(roots)]
        while stack:
            i, parent = stack.pop()
            if i in world:
                raise ImportError_("The glTF file is damaged: its object hierarchy contains a loop.")
            world[i] = parent @ self.local(nodes[i])
            order.append(i)
            stack += [(c, world[i]) for c in reversed(nodes[i].get("children", []))]
        colors = {}
        for i in order:
            node = nodes[i]
            if "mesh" not in node:
                continue
            m, key, matrix, joints = node["mesh"], node["mesh"], world[i], None
            if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
                self.warn("GPU-instanced copies are not supported; only one of each was imported.")
            if "skin" in node:          # posed by its skeleton, the node's own transform is ignored
                skin = self.doc["skins"][node["skin"]]
                joints = np.array([world.get(j, np.eye(4)) for j in skin["joints"]])
                if "inverseBindMatrices" in skin:
                    joints = joints @ self.accessor(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                key, matrix = (m, i), np.eye(4)
            if key not in self.raw.meshes:
                loaded = self.mesh(m, joints)
                if loaded is None:
                    continue
                self.raw.meshes[key], colors[key] = loaded[:2], loaded[2]
            name = node.get("name") or self.doc["meshes"][m].get("name") or ""
            self.raw.parts.append(RawPart(str(name), key, matrix, colors[key]))
        return self.raw


def load_gltf(path: Path) -> RawFile:
    return _Gltf(path).load()


# -- 3MF ------------------------------------------------------------------------------------------
_3MF_UNITS = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254, "foot": 0.3048, "meter": 1.0}


def _tag(e):
    return e.tag.rsplit("}", 1)[-1]


def _attr(e, name):
    """Attribute regardless of namespace."""
    for k, v in e.attrib.items():
        if k.rsplit("}", 1)[-1] == name:
            return v
    return None


class _Threemf:
    def __init__(self, path: Path):
        import xml.etree.ElementTree as ET
        self.ET = ET
        self.raw = RawFile(unit=1e-3, split=True)
        if path.stat().st_size > MAX_FILE:
            raise ImportError_(f"{path.name} is larger than 2 GB, which is too big to import.")
        self.models = {}
        try:
            with zipfile.ZipFile(path) as self.zip:
                self.names = {n.lower().lstrip("/"): n for n in self.zip.namelist()}
                if sum(i.file_size for i in self.zip.infolist() if i.filename.lower().endswith(".model")) > MAX_FILE:
                    raise ImportError_("The 3MF file unpacks to more than 2 GB, which is too big to import.")
                self.build()
        except (zipfile.BadZipFile, ET.ParseError, EOFError, NotImplementedError, RuntimeError) as e:
            raise ImportError_("The 3MF file is damaged or incomplete.") from e

    def root(self):
        rels = self.names.get("_rels/.rels")
        if rels and self.zip.getinfo(rels).file_size < 1_000_000:
            for r in self.ET.fromstring(self.zip.read(rels)):
                if str(r.get("Type", "")).endswith("/3dmodel"):
                    return str(r.get("Target", "")).lower().lstrip("/")
        return next((n for n in sorted(self.names) if n.endswith(".model")), "")

    def model(self, name):
        """{'objects': {id: ...}, 'colors': {id: [...]}, 'items': [...], 'unit': str}"""
        name = name.lower().lstrip("/")
        if name in self.models:
            return self.models[name]
        if name not in self.names:
            raise ImportError_("The 3MF file is damaged: it contains no model.")
        out = {"objects": {}, "colors": {}, "items": [], "unit": "millimeter"}
        obj = {}
        with self.zip.open(self.names[name]) as fh:
            for event, e in self.ET.iterparse(fh, ("start", "end")):
                tag = _tag(e)
                if event == "start":
                    if tag == "model":
                        out["unit"] = e.get("unit", "millimeter")
                    elif tag == "object":
                        obj = {"name": e.get("name") or "", "type": e.get("type", "model"), "pid": e.get("pid"),
                               "pindex": int(e.get("pindex", 0)), "components": []}
                    continue
                if tag == "vertices":
                    obj["v"] = np.array([(c.get("x"), c.get("y"), c.get("z")) for c in e], float).reshape(-1, 3)
                    e.clear()
                elif tag == "triangles":
                    obj["f"] = np.array([(c.get("v1"), c.get("v2"), c.get("v3")) for c in e], np.int64).reshape(-1, 3)
                    used = {}
                    for c in e:
                        if c.get("p1") is not None or c.get("pid") is not None:
                            k = c.get("pid"), int(c.get("p1", 0))
                            used[k] = used.get(k, 0) + 1
                    if used and 2 * sum(used.values()) > len(obj["f"]):
                        pid, index = max(used, key=used.get)
                        obj["paint"] = pid or obj["pid"], index
                    e.clear()
                elif tag == "component":
                    obj["components"].append((_attr(e, "path"), e.get("objectid"), self.transform(e.get("transform"))))
                elif tag == "object":
                    out["objects"][e.get("id")] = obj
                    e.clear()
                elif tag in ("basematerials", "colorgroup"):
                    out["colors"][e.get("id")] = [self.color(c.get("displaycolor") or c.get("color")) for c in e]
                elif tag == "item":
                    out["items"].append((_attr(e, "path"), e.get("objectid"), self.transform(e.get("transform"))))
        self.models[name] = out
        return out

    @staticmethod
    def color(text):
        if not re.fullmatch(r"#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?", text or ""):
            return None
        c = [x / 255 for x in bytes.fromhex(text[1:])]
        return c if len(c) == 4 else [*c, 1.0]

    @staticmethod
    def transform(text):
        m = np.eye(4)
        if text:
            m[:3] = np.array(text.split(), float).reshape(4, 3).T
        return m

    def build(self):
        root = self.root()
        model = self.model(root)
        self.raw.unit = _3MF_UNITS.get(model["unit"])
        if self.raw.unit is None:
            raise ImportError_(f"The 3MF file uses an unknown unit '{model['unit'][:20]}'.")
        items = model["items"] or [(None, i, np.eye(4)) for i in model["objects"]]
        for path, oid, matrix in items:
            self.add(path or root, oid, matrix, "", 0)

    def add(self, path, oid, matrix, name, depth):
        path = path.lower().lstrip("/")
        model = self.model(path)
        obj = model["objects"].get(oid)
        if obj is None or depth > 16 or len(self.raw.parts) > 20000:
            raise ImportError_("The 3MF file is damaged: its object list is inconsistent.")
        if obj["type"] in ("support", "solidsupport"):
            return
        if "f" in obj and len(obj["f"]):
            key = path, oid
            check_faces(obj["v"], obj["f"])
            self.raw.meshes[key] = obj["v"], obj["f"]
            color = None
            for pid, index in (obj.get("paint", (None, 0)), (obj["pid"], obj["pindex"])):
                table = model["colors"].get(pid, [])
                if color is None and 0 <= index < len(table):
                    color = table[index]
            self.raw.parts.append(RawPart(obj["name"] or name, key, matrix, color))
        for child_path, child, m in obj["components"]:
            self.add(child_path or path, child, matrix @ m, obj["name"] or name, depth + 1)


def load_3mf(path: Path) -> RawFile:
    return _Threemf(path).raw
