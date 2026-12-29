"""Overlay of the shapes the physics engine collides with.

Shapes come from the same `ShapeCache` code the engine compiles from, never from the visual mesh. Every
primitive or convex piece is one `Batch` part, so following live poses only touches part matrices.
"""
from __future__ import annotations

import numpy as np

from ..physics.shapes import MAX_HULL_VERTICES, ShapeCache
from .glyphs import Batch, arc

# Pieces of one body cycle through these, so gaps and seams between them can be told apart.
COLORS = ((1.00, 0.30, 0.62), (0.20, 0.80, 0.95), (1.00, 0.72, 0.20), (0.45, 0.90, 0.40), (0.72, 0.52, 1.00), (1.00, 0.48, 0.32))
FILL, LINE, WIDTH, HIDDEN = 0.30, 0.95, 1.3, 0.25
CREASE = np.cos(np.radians(20.0))       # outline only clear edges; shading shows the facets of dense hulls
SEGMENTS = 32
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def _convex(points):
    """(triangles (N,3,3), outward normals (N,3), crease segments (M,2,3)) of a convex hull."""
    from scipy.spatial import ConvexHull
    points = np.asarray(points, float)
    hull = ConvexHull(points, qhull_options=f"Qt TA{MAX_HULL_VERTICES - 4}")     # the engine's vertex limit
    normals = hull.equations[:, :3]
    a, k = np.nonzero(np.arange(len(normals))[:, None] < hull.neighbors)
    crease = np.einsum("ij,ij->i", normals[a], normals[hull.neighbors[a, k]]) < CREASE
    a, k = a[crease], k[crease]
    # Neighbour k of a triangle lies opposite its corner k.
    ends = np.stack([hull.simplices[a, (k + 1) % 3], hull.simplices[a, (k + 2) % 3]], axis=1)
    return points[hull.simplices], normals, points[ends]


def _round(kind, data):
    """Like `_convex` for shapes that are round about Z, with a few guide lines instead of every facet edge."""
    if kind == "cylinder":
        profile, rings = np.array([[data[0], -data[1]], [data[0], data[1]]]), (0, 1)
    else:                               # (distance from Z, z) from pole to pole, with the equator twice
        radius, half = data if kind == "capsule" else (1.0, 0.0)
        t = np.linspace(-np.pi / 2, np.pi / 2, SEGMENTS // 2 + 1)
        ball, middle = np.column_stack([np.cos(t), np.sin(t)]) * radius, SEGMENTS // 4
        profile = np.vstack([ball[:middle + 1] - [0, half], ball[middle:] + [0, half]])
        rings = (middle, middle + 1)
    grid = arc(1.0, 0, 2 * np.pi, steps=SEGMENTS + 1)[None] * profile[:, None, :1] + profile[:, None, 1:] * [0, 0, 1]
    if kind in ("sphere", "ellipsoid"):
        grid = grid * data
    lines = [np.stack([grid[r, :-1], grid[r, 1:]], axis=1) for r in rings]
    lines += [np.stack([grid[:-1, s], grid[1:, s]], axis=1) for s in range(0, SEGMENTS, SEGMENTS // 4)]
    from scipy.spatial import ConvexHull
    points = grid[:, :-1].reshape(-1, 3)
    hull = ConvexHull(points)
    return points[hull.simplices], hull.equations[:, :3], np.concatenate(lines)


def _vertex_rows(kind, data, color):
    """(sheer, line) vertex rows of one geom for a `Batch`; the caller fills in the part column."""
    if kind == "box":
        kind, data = "mesh", CUBE * data
    triangles, normals, segments = _convex(data) if kind == "mesh" else _round(kind, data)
    sheer = np.zeros((3 * len(triangles), 11), np.float32)
    sheer[:, :3], sheer[:, 3:6], sheer[:, 6:10] = triangles.reshape(-1, 3), np.repeat(normals, 3, axis=0), (*color, FILL)
    lines = np.zeros((len(segments), 14), np.float32)
    lines[:, :3], lines[:, 3:6], lines[:, 6] = segments[:, 0], segments[:, 1], WIDTH
    lines[:, 8], lines[:, 9:13] = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1), (*color, LINE)
    return sheer, lines


class CollisionLayer:
    def __init__(self):
        self.batch = Batch()
        self.items: list = []           # (body id, geom kind) of each part
        self._shapes = ShapeCache()
        self._geoms: dict = {}          # shape key -> [(kind, sheer rows, line rows)]
        self._built: list = []

    def _build(self, scene) -> None:
        """Rebuild the geometry if the shape, size or scale of a colliding body changed."""
        bodies = [b for b in scene.bodies.values() if b.collides] if scene else []
        # The shape cache keeps assets alive, so the id in a key cannot be reused by another asset.
        keys = [(b.id, (b.shape, tuple(b.size.items()), tuple(b.scale), id(scene.assets[b.asset]) if b.shape == "mesh" else None))
                for b in bodies]
        if keys == self._built:
            return
        old, self._geoms, self.items, sheer, lines = self._geoms, {}, [], [], []
        for body, (_, key) in zip(bodies, keys):
            if key not in self._geoms:
                self._geoms[key] = old.get(key) or [
                    (kind, *_vertex_rows(kind, data, COLORS[i % len(COLORS)]))
                    for i, (kind, data) in enumerate(self._shapes.shape(scene, body).geoms)]
            for kind, s, l in self._geoms[key]:
                s, l = s.copy(), l.copy()
                s[:, -1] = l[:, -1] = len(self.items)
                self.items.append((body.id, kind))
                sheer.append(s)
                lines.append(l)
        self._shapes.keep({b.asset for b in bodies})
        self.batch = Batch(None, np.concatenate(sheer), np.concatenate(lines), len(self.items)) if sheer else Batch()
        self._built = keys

    def place(self, scene, bodies) -> Batch:
        """The overlay at the current poses of a `BodySet`. Bodies the user hid stay hidden."""
        self._build(scene)
        for part, (body, _) in enumerate(self.items):
            i = bodies.index[body]
            self.batch.place(part, bodies.rotations[i], bodies.positions[i], alpha=float(bodies.visible[i]), hidden=HIDDEN)
        return self.batch
