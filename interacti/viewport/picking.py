"""Ray casting against the posed bodies."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Hit:
    body: str | None = None
    constraint: str | None = None
    point: np.ndarray | None = None     # world
    normal: np.ndarray | None = None    # world, unit, facing the viewer
    distance: float = np.inf
    ground: bool = False


def cast_bodies(origin, direction, bodies) -> Hit | None:
    """`bodies` is a BodySet (see widget): spheres prefilter, then exact triangles."""
    if not len(bodies.ids):
        return None
    rel = bodies.centers - origin
    along = rel @ direction
    miss2 = np.einsum("ij,ij->i", rel, rel) - along ** 2
    near = along - bodies.radii
    todo = np.flatnonzero((miss2 <= bodies.radii ** 2 * 1.0001) & (along + bodies.radii > 0) & bodies.visible)
    best = None
    for i in todo[np.argsort(near[todo])]:
        if best and near[i] > best.distance:
            break
        m = bodies.matrices[i]
        inv = np.linalg.inv(m[:3, :3])
        r = bodies.meshes[i].rays.cast(inv @ (origin - m[:3, 3]), inv @ direction)
        if r and (best is None or r[0] < best.distance):
            n = inv.T @ r[1]
            n = n / np.linalg.norm(n)
            if n @ direction > 0:
                n = -n
            best = Hit(bodies.ids[i], None, origin + direction * r[0], n, r[0])
    return best


def segment_distance(p, a, b):
    """Pixel distance from p to each 2D segment."""
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    return np.linalg.norm(a + ab * t[:, None] - p, axis=1)
