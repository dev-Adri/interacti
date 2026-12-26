"""Exports for other programs."""
from __future__ import annotations

import csv
import io
import json
import struct
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from ..geometry import body_mesh
from ..model import Scene
from ._formats import to_linear
from .project import atomic_write


def export_scene_glb(scene: Scene, path) -> None:
    """Visible bodies at their design poses as binary glTF 2.0 (metres, Y-up as the format requires)."""
    blob = bytearray()
    doc = {"asset": {"version": "2.0", "generator": "Interacti"}, "scene": 0, "scenes": [{"name": scene.name, "nodes": [0]}],
           "nodes": [{"name": scene.name or "Scene", "rotation": [-(0.5 ** 0.5), 0, 0, 0.5 ** 0.5], "children": []}],
           "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "buffers": []}

    def accessor(array, kind, component, target, **extra):
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes, "target": target})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": component,
                                 "count": array.size // (3 if kind == "VEC3" else 1), "type": kind, **extra})
        blob.extend(array.tobytes())
        return len(doc["accessors"]) - 1

    geometry, meshes, materials = {}, {}, {}
    for b in scene.bodies.values():
        if not b.visible:
            continue
        shape = b.asset if b.shape == "mesh" else (b.shape, *sorted(b.size.items()))
        if shape not in geometry:
            v, f = body_mesh(scene, b)
            v = np.asarray(v, "<f4")
            geometry[shape] = (
                accessor(v, "VEC3", 5126, 34962, min=v.min(axis=0).tolist(), max=v.max(axis=0).tolist()),
                accessor(np.asarray(f, "<u4").ravel(), "SCALAR", 5125, 34963))
        color = tuple(b.color)
        if color not in materials:
            materials[color] = len(doc["materials"])
            alpha = float(color[3]) if len(color) > 3 else 1.0
            doc["materials"].append({"pbrMetallicRoughness": {
                "baseColorFactor": [*to_linear(color[:3]).tolist(), alpha], "metallicFactor": 0.0, "roughnessFactor": 0.6},
                **({"alphaMode": "BLEND"} if alpha < 1 else {})})
        key = shape, color
        if key not in meshes:
            meshes[key] = len(doc["meshes"])
            position, index = geometry[shape]
            doc["meshes"].append({"name": b.name, "primitives": [
                {"attributes": {"POSITION": position}, "indices": index, "material": materials[color]}]})
        w, x, y, z = (np.array(b.rotation, float) / np.linalg.norm(b.rotation)).tolist()
        doc["nodes"][0]["children"].append(len(doc["nodes"]))
        doc["nodes"].append({"name": b.name, "mesh": meshes[key], "translation": [float(p) for p in b.position],
                             "rotation": [x, y, z, w], "scale": [float(s) for s in b.scale]})
    if not meshes:
        raise ValueError("There are no visible bodies to export.")
    doc["buffers"].append({"byteLength": len(blob)})
    text = json.dumps(doc, allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    data = b"".join([struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)),
                     struct.pack("<II", len(text), 0x4E4F534A), text, struct.pack("<II", len(blob), 0x004E4942), blob])
    atomic_write(Path(path), lambda fh: fh.write(data))


def export_motion_csv(rows, path) -> None:
    """Write rows to CSV. Rows are mappings (columns = all keys, in order of appearance) or plain sequences
    (the first one normally being the header)."""
    rows = list(rows)
    text = io.StringIO(newline="")
    if rows and isinstance(rows[0], Mapping):
        columns = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(text, columns, restval="")
        writer.writeheader()
    else:
        writer = csv.writer(text)
    writer.writerows(rows)
    data = text.getvalue().encode("utf-8")
    atomic_write(Path(path), lambda fh: fh.write(data))
