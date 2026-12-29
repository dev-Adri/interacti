"""Triangle meshes for bodies. Shared by the viewport, importers and physics."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .model import Body, Scene


@lru_cache(maxsize=256)
def _primitive(shape: str, items: tuple):
    import trimesh
    s = dict(items)
    if shape == "box":
        m = trimesh.creation.box(extents=(s["x"], s["y"], s["z"]))
    elif shape == "sphere":
        m = trimesh.creation.uv_sphere(radius=s["radius"], count=[24, 40])
    elif shape == "cylinder":
        m = trimesh.creation.cylinder(radius=s["radius"], height=s["length"], sections=48)
    elif shape == "capsule":
        m = trimesh.creation.capsule(radius=s["radius"], height=s["length"], count=[24, 32])
        m.apply_translation([0, 0, -m.bounds.mean(axis=0)[2]])
    elif shape == "cone":
        m = trimesh.creation.cone(radius=s["radius"], height=s["length"], sections=48)
        m.apply_translation([0, 0, -s["length"] / 2])
    else:
        raise ValueError(shape)
    v, f = np.array(m.vertices, float), np.array(m.faces, np.int32)
    v.setflags(write=False)
    f.setflags(write=False)
    return v, f


def body_mesh(scene: Scene, body: Body):
    """(vertices, faces) in body-local coordinates WITHOUT body.scale applied. Treat as read-only."""
    if body.shape == "mesh":
        a = scene.assets[body.asset]
        return a.vertices, a.faces
    return _primitive(body.shape, tuple(sorted(body.size.items())))


def body_bounds(scene: Scene, body: Body):
    """World-space axis-aligned (min, max) at the body's design pose."""
    from .mathx import matrix
    v, _ = body_mesh(scene, body)
    m = matrix(body.position, body.rotation, body.scale)
    w = v @ m[:3, :3].T + m[:3, 3]
    return w.min(axis=0), w.max(axis=0)
