"""Describe two bodies to the model: numbers and names only, no ids, paths or mesh data."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..geometry import body_mesh
from ..mathx import quat_to_mat, vec
from ..model import Scene
from .features import Feature, body_features, coaxial_pairs, nearest_region, world_mesh

_PATH = re.compile(r"(^|[\s\"'(=])(~?/|[A-Za-z]:/|file:)|\.\w{1,6}$|//")


@dataclass
class PickedPoint:
    body_id: str | None
    point: object                   # world, metres
    normal: object = None


@dataclass
class GeometryContext:
    data: dict                      # JSON-ready
    features: dict[str, Feature] = field(default_factory=dict)


def safe_name(name: str) -> str:
    """Body names often come from imported files; never let a path or file extension through."""
    name = "".join(ch if ch.isprintable() else " " for ch in str(name)).replace("\\", "/").strip()
    if "/" in name and _PATH.search(name):
        name = name.rstrip("/").rsplit("/", 1)[-1]
    name = re.sub(r"\.(step|stp|iges|igs|brep|stl|obj|ply|3mf|glb|gltf|off|dae|fcstd|interacti)$", "", name, flags=re.I)
    return name[:80] or "Body"


def _mm(v):
    return [round(float(x) * 1000, 4) + 0.0 for x in v]


def _unit(v):
    return [round(float(x), 6) + 0.0 for x in v]


def _feature(f: Feature) -> dict:
    d = {"id": f.id, "kind": f.kind, "point_mm": _mm(f.point)}
    if f.axis is not None:
        d["axis"] = _unit(f.axis)
    for key in ("radius", "length"):
        if getattr(f, key) is not None:
            d[f"{key}_mm"] = round(getattr(f, key) * 1000, 4)
    if f.area is not None:
        d["area_mm2"] = round(f.area * 1e6, 2)
    if f.note:
        d["note"] = f.note
    return d


def build_context(scene: Scene, body_a: str, body_b: str, picks=()) -> GeometryContext:
    meshes, lists, notes = {}, {}, []
    data = {"units": "mm, kg, degrees; world is right-handed with Z up", "bodies": {}}
    labels = {body_a: "A", body_b: "B"}
    for bid, label in labels.items():
        b = scene.bodies[bid]
        meshes[label] = m = world_mesh(scene, b)
        lists[label], n = body_features(scene, b, label, m)
        notes += n
        local = np.ptp(body_mesh(scene, b)[0], axis=0) * vec(b.scale)
        r = quat_to_mat(b.rotation)
        data["bodies"][label] = {
            "name": safe_name(b.name), "shape": b.shape, "motion": b.motion, "mass_kg": round(b.mass, 6),
            "origin_mm": _mm(b.position), "local_size_mm": _mm(local),
            "local_axes_in_world": {k: _unit(r[:, i]) for i, k in enumerate("xyz")},
            "world_bounds_mm": {"min": _mm(m.bounds[0]), "max": _mm(m.bounds[1])},
            "features": [_feature(f) for f in lists[label]],
        }
    shared = []
    near = nearest_region(meshes["A"], meshes["B"])
    if near:
        shared.append(near[0])
        data["approximate_gap_mm"] = round(near[1] * 1000, 3)
    pairs = coaxial_pairs(lists["A"], lists["B"])
    if pairs:
        data["coaxial"] = [{"a": a.id, "b": b.id, "axis_offset_mm": round(off * 1000, 4),
                            "radius_difference_mm": round(abs(a.radius - b.radius) * 1000, 4)} for a, b, off in pairs[:12]]
    for p in picks:
        if p.body_id is None or p.body_id in labels:
            on = labels.get(p.body_id, "ground")
            axis = None if p.normal is None or np.linalg.norm(p.normal) < 1e-9 else vec(p.normal) / np.linalg.norm(p.normal)
            i = sum(f.kind == "picked" for f in shared) + 1
            shared.append(Feature(f"pick{i}", "picked", vec(p.point), axis, note=f"clicked by the user on {on}"))
    data["shared_features"] = [_feature(f) for f in shared]
    data["existing_joints_between_them"] = [
        {"type": c.type, "name": safe_name(c.name)} for c in scene.constraints_of(body_a) if body_b in (c.body_a, c.body_b)]
    w = scene.world
    data["gravity_m_s2"] = _unit(vec(w.gravity_direction) * w.gravity) if w.gravity_enabled else [0.0, 0.0, 0.0]
    if notes:
        data["notes"] = notes
    return GeometryContext(data, {f.id: f for f in [*lists["A"], *lists["B"], *shared]})
