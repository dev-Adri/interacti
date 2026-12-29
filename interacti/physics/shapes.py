"""Collision geometry and inertia of bodies, independent of MuJoCo."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from ..geometry import body_mesh
from ..model import Body, MeshAsset, Scene

log = logging.getLogger(__name__)
MIN_THICKNESS = 2e-5        # metres; thinner geometry is thickened so that it has a volume
MAX_HULL_VERTICES = 128


@dataclass
class Shape:
    geoms: list                 # [("box"|"sphere"|"ellipsoid"|"cylinder"|"capsule", size) | ("mesh", vertices)]
    com: np.ndarray             # centre of mass, body-local metres
    covariance: np.ndarray      # second moments about the centre of mass per unit mass, m^2
    warnings: list = field(default_factory=list)

    def inertia(self, mass: float) -> np.ndarray:
        return mass * (np.trace(self.covariance) * np.eye(3) - self.covariance)


def _hull(points: np.ndarray) -> np.ndarray:
    """Hull vertices of a point set, thickened along directions in which it has no extent."""
    from scipy.spatial import ConvexHull, QhullError
    points = np.asarray(points, float)
    points = points[np.all(np.isfinite(points), axis=1)]
    if not len(points):
        points = np.zeros((1, 3))
    centre = points.mean(axis=0)
    axes = np.linalg.svd(points - centre, full_matrices=True)[2] if len(points) < 4 else \
        np.linalg.eigh(np.cov((points - centre).T))[1].T
    extent = np.ptp((points - centre) @ axes.T, axis=0)
    floor = max(MIN_THICKNESS, 1e-4 * extent.max())
    for axis, e in zip(axes, extent):
        if e < floor:
            points = np.vstack([points + axis * floor / 2, points - axis * floor / 2])
    try:
        return points[ConvexHull(points).vertices]
    except QhullError as e:
        log.warning("Convex hull failed, colliding as a bounding box instead: %s", e)
        lo, hi = points.min(axis=0), points.max(axis=0)
        mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, floor / 2)
        return mid + half * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def _is_flat(points: np.ndarray) -> bool:
    points = np.asarray(points, float)
    if len(points) < 4:
        return True
    p = points - points.mean(axis=0)
    e = np.ptp(p @ np.linalg.eigh(np.cov(p.T))[1], axis=0)
    return e.min() < max(MIN_THICKNESS, 1e-4 * e.max())


def _solid(vertices, faces=None):
    """(volume, centre, covariance per unit mass) or None when the surface encloses no sensible volume."""
    import trimesh
    from scipy.spatial import ConvexHull
    if faces is None:
        hull = ConvexHull(vertices, qhull_options="QJ")
        mesh = trimesh.Trimesh(vertices, hull.simplices).convex_hull
    else:
        mesh = trimesh.Trimesh(vertices, faces, process=True)
        if not mesh.is_watertight:
            return None
    volume = float(mesh.volume)
    centre = np.array(mesh.center_mass, float)
    if not np.isfinite(volume) or volume <= 0 or not np.all(np.isfinite(centre)):
        return None
    i = np.array(mesh.moment_inertia, float) / volume
    cov = np.trace(i) / 2 * np.eye(3) - i
    extent = np.ptp(np.asarray(vertices), axis=0)
    low, high = np.min(vertices, axis=0), np.max(vertices, axis=0)
    if np.linalg.eigvalsh(cov).min() <= 0 or np.any(centre < low - 1e-6 * extent) or np.any(centre > high + 1e-6 * extent):
        return None
    return volume, centre, cov


def _box_solid(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    size = np.maximum(hi - lo, MIN_THICKNESS)
    return float(np.prod(size)), (lo + hi) / 2, np.diag(size ** 2 / 12)


class ShapeCache:
    """Unscaled mesh data; assets are immutable, so identity is a safe key."""

    def __init__(self):
        self._data: dict[str, tuple[MeshAsset, tuple]] = {}

    def keep(self, ids) -> None:
        self._data = {k: v for k, v in self._data.items() if k in ids}

    def _asset(self, a: MeshAsset):
        hit = self._data.get(a.id)
        if hit and hit[0] is a:
            return hit[1]
        flat = _is_flat(a.vertices)
        pieces = [_hull(v) for v, _ in a.hulls if len(v)] or [_hull(a.vertices)]
        solid, failed = None, False
        try:
            solid = None if flat else _solid(a.vertices, a.faces)
            if solid is None:
                parts = [_solid(p) or _box_solid(p) for p in pieces]
                volume = sum(p[0] for p in parts)
                centre = sum(p[0] * p[1] for p in parts) / volume
                cov = sum(p[0] * (p[2] + np.outer(p[1] - centre, p[1] - centre)) for p in parts) / volume
                solid = volume, centre, cov
        except Exception as e:      # degenerate input in qhull/trimesh: fall back to the bounding box
            log.warning("Mass properties of mesh %r failed, using its bounding box: %s", a.name, e)
            failed = True
            solid = _box_solid(np.vstack(pieces))
        data = pieces, solid[1], solid[2], flat, failed
        self._data[a.id] = (a, data)
        return data

    def shape(self, scene: Scene, body: Body) -> Shape:
        s = np.array(body.scale, float)
        z = body.size
        com = np.zeros(3)
        uniform_xy = abs(s[0] - s[1]) < 1e-6 * s[0]
        uniform = uniform_xy and abs(s[0] - s[2]) < 1e-6 * s[0]
        geom, warnings = None, []
        if body.shape == "box":
            size = np.array([z["x"], z["y"], z["z"]])
            cov = np.diag(size ** 2 / 12)
            geom = ("box", np.maximum(size * s, MIN_THICKNESS) / 2)
        elif body.shape == "sphere":
            r = z["radius"]
            cov = np.eye(3) * r * r / 5
            geom = ("sphere", [r * s[0]]) if uniform else ("ellipsoid", r * s)
        elif body.shape == "cylinder":
            r, l = z["radius"], z["length"]
            cov = np.diag([r * r / 4, r * r / 4, l * l / 12])
            if uniform_xy:
                geom = ("cylinder", [r * s[0], l * s[2] / 2])
        elif body.shape == "capsule":
            r, l = z["radius"], z["length"]
            caps = (4 * r / 3) / (l + 4 * r / 3)
            xx = (1 - caps) * r * r / 4 + caps * r * r / 5
            cov = np.diag([xx, xx, (1 - caps) * l * l / 12 + caps * (r * r / 5 + l * l / 4 + 3 * l * r / 8)])
            if uniform:
                geom = ("capsule", [r * s[0], l * s[0] / 2])
        elif body.shape == "cone":
            r, l = z["radius"], z["length"]
            cov = np.diag([3 * r * r / 20, 3 * r * r / 20, 3 * l * l / 80])
            com = np.array([0, 0, -l / 4])
        else:
            pieces, com, cov, flat, failed = self._asset(scene.assets[body.asset])
            if flat:
                warnings.append(f"{body.name}: the mesh is flat, so it collides as a very thin solid plate")
            if failed:
                warnings.append(f"{body.name}: the mesh is damaged, so its balance and inertia are those of its bounding box")
            geoms = [("mesh", _hull(p * s)) for p in pieces]
        if body.shape != "mesh":
            geoms = [geom or ("mesh", _hull(body_mesh(scene, body)[0] * s))]
        cov = cov * np.outer(s, s) + np.eye(3) * MIN_THICKNESS ** 2 / 12
        return Shape(geoms, com * s, cov, warnings)
