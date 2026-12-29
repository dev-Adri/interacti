"""Shared helpers for the templates. They only produce ordinary scene objects."""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import numpy as np

from ..mathx import compose, mat_to_quat, quat_axis_angle, quat_mul, relative
from ..model import Body, Constraint, MeshAsset, Scene, new_id

# One restrained palette for every template (linear-looking sRGB, RGBA).
GREY = [0.56, 0.58, 0.61, 1.0]
DARK = [0.27, 0.30, 0.34, 1.0]
PALE = [0.80, 0.82, 0.84, 1.0]
SKIN = [0.87, 0.77, 0.68, 1.0]
BLUE = [0.24, 0.49, 0.75, 1.0]
TEAL = [0.18, 0.62, 0.60, 1.0]
AMBER = [0.93, 0.66, 0.24, 1.0]
CORAL = [0.87, 0.41, 0.33, 1.0]
SAGE = [0.52, 0.68, 0.46, 1.0]
PLUM = [0.52, 0.42, 0.66, 1.0]


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def frame(z, y) -> np.ndarray:
    """Rotation matrix whose third column is `z` and whose second is `y` made perpendicular to it."""
    z = unit(z)
    y = np.asarray(y, float)
    y = unit(y - z * (y @ z))
    return np.column_stack([np.cross(y, z), y, z])


def axis_quat(axis) -> np.ndarray:
    """A repeatable frame with +Z along `axis`."""
    axis = unit(axis)
    return mat_to_quat(frame(axis, [0, 0, 1] if abs(axis[2]) < 0.9 else [0, 1, 0]))


def pose_joints(scene: Scene, values: dict[str, tuple[float, float]]) -> None:
    """Move the design pose so each listed joint reads (value, value2); unlisted ones read zero.

    Walks fixed/hinge/slider/universal joints outward from static bodies, always from body_a to body_b.
    """
    placed = {b.id for b in scene.bodies.values() if b.motion == "static"}
    todo = [c for c in scene.constraints.values() if c.type in ("fixed", "hinge", "slider", "universal")]
    while True:
        ready = [c for c in todo if (c.body_a is None or c.body_a in placed) and c.body_b not in placed]
        if not ready:
            return
        for c in ready:
            if c.body_b in placed:
                continue
            v, v2 = values.get(c.id, (0.0, 0.0))
            slide = [0, 0, v] if c.type == "slider" else [0, 0, 0]
            turn = quat_axis_angle([0, 0, 1], v if c.type in ("hinge", "universal") else 0.0)
            if c.type == "universal":
                turn = quat_mul(turn, quat_axis_angle([0, 1, 0], v2))
            p, q = compose(*scene.world_frame(c, "a"), slide, turn)
            p, q = compose(p, q, *relative(c.pos_b, c.rot_b, [0, 0, 0], [1, 0, 0, 0]))
            body = scene.bodies[c.body_b]
            body.position, body.rotation = p.tolist(), q.tolist()
            placed.add(c.body_b)


def drive_values(scene: Scene) -> dict[str, tuple[float, float]]:
    """The joint values the current drive targets ask for, followed through the couplings."""
    values = {c.id: (c.target, c.target2) for c in scene.constraints.values() if c.drive == "position"}
    for k in scene.couplings.values():
        out = list(values.get(k.follower, (0.0, 0.0)))
        out[k.follower_axis] = k.ratio * values.get(k.leader, (0.0, 0.0))[k.leader_axis] + k.offset
        values[k.follower] = tuple(out)
    return values


def apply_preset(scene: Scene, name: str, move: bool = False) -> None:
    """Write a preset's drive targets; with `move`, also place the design pose there."""
    for control, value in scene.presets[name].items():
        scene.apply_control(control, value)
    if move:
        pose_joints(scene, drive_values(scene))


def named(items: dict, name: str):
    """First body / constraint / control with this name."""
    return next(o for o in items.values() if o.name == name)


# -- smooth organic shapes ------------------------------------------------------------------------
# Signed distance functions, combined smoothly and sampled along rays from an interior point.

def round_cone(p, a, b, ra, rb, flat=1.0):
    """Distance to a segment a-b with a linearly varying radius; `flat` < 1 squashes local Z."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    d = p - (a + t[:, None] * ab)
    return np.linalg.norm(d / [1, 1, flat], axis=1) - (ra + t * (rb - ra))


def ellipsoid(p, centre, radii):
    r = np.asarray(radii, float)
    return (np.linalg.norm((p - centre) / r, axis=1) - 1) * r.min()


def blend(k, *distances):
    """Smooth union with a blend radius of about `k`."""
    out = distances[0]
    for d in distances[1:]:
        h = np.clip(0.5 + 0.5 * (d - out) / k, 0, 1)
        out = d * (1 - h) + out * h - k * h * (1 - h)
    return out


@lru_cache(maxsize=8)
def _directions(level: int):
    import trimesh
    s = trimesh.creation.icosphere(subdivisions=level)
    return np.array(s.vertices, float), np.array(s.faces, np.int32)


def star_mesh(sdf: Callable, centre, stretch, level: int):
    """Closed mesh of the surface sdf = 0 seen from `centre`; `stretch` evens out the sampling."""
    d, faces = _directions(level)
    d = d * np.asarray(stretch, float)
    d = d / np.linalg.norm(d, axis=1)[:, None]
    lo, hi = np.zeros(len(d)), np.full(len(d), 4.0 * max(stretch))
    for _ in range(36):
        mid = (lo + hi) / 2
        inside = sdf(centre + d * mid[:, None]) < 0
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return np.asarray(centre, float) + d * lo[:, None], faces.copy()


def convex(points):
    import trimesh
    h = trimesh.convex.convex_hull(np.asarray(points, float))
    return np.array(h.vertices, float), np.array(h.faces, np.int32)


def mesh_body(scene: Scene, name: str, vertices, faces, hulls=(), **kw) -> Body:
    asset = MeshAsset(new_id("mesh"), name, np.asarray(vertices, float), np.asarray(faces, np.int32), "", list(hulls))
    scene.assets[asset.id] = asset
    return scene.add_body(Body(name=name, shape="mesh", size={}, asset=asset.id, **kw))


def prism(outline, thickness):
    """Extrude a convex 2-D outline (metres, local XY) symmetrically along Z."""
    o = np.asarray(outline, float)
    h = thickness / 2
    return convex(np.vstack([np.column_stack([o, np.full(len(o), s)]) for s in (-h, h)]))


def link_mesh(length, width, thickness, sides=20):
    """A flat bar with round ends; the pivots are at x = +-length/2."""
    a = np.linspace(-np.pi / 2, np.pi / 2, sides)
    r = width / 2
    end = np.column_stack([length / 2 + r * np.cos(a), r * np.sin(a)])
    return prism(np.vstack([end, -end]), thickness)


def add_link(scene, name, p, q, width=0.03, thickness=0.012, normal=(0, 1, 0), **kw) -> Body:
    """A bar whose round ends are centred on the world points p and q, lying perpendicular to `normal`."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    x, z = unit(q - p), unit(normal)
    v, f = link_mesh(np.linalg.norm(q - p), width, thickness)
    rot = mat_to_quat(np.column_stack([x, np.cross(z, x), z]))
    return mesh_body(scene, name, v, f, position=((p + q) / 2).tolist(), rotation=rot.tolist(), **kw)


__all__ = [n for n in globals() if not n.startswith("_")] + ["Constraint"]
