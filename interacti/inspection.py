"""Gap and contact between two bodies, measured on the meshes the user sees (never the collision shapes).

No Qt here and `fcl` is only imported by the first check, so importing this module stays cheap. Calls are
synchronous and may take a moment for big meshes: run them off the UI thread. A `MeshInspector` can be shared
between threads.

Meshes only approximate curved surfaces, so crossing triangles alone do not prove that two parts overlap: a
shaft drawn in a hole of the same size crosses it too. "overlap" is reported only for a point that lies inside
a closed mesh by more than its facets can be off; everything else that meets is "contact".
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from .geometry import body_mesh
from .mathx import quat_to_mat

MM = 1000.0                 # FCL has absolute tolerances that suit millimetres, not metres
TOUCH = 1e-4                # mm; closer than this is touching (the model treats poses this close as equal)
MARGIN = 1e-3               # mm; overlap has to be at least this deep on top of the facet error
SMOOTH = np.radians(35)     # facets meeting at a smaller angle approximate a curved surface (as in the viewport)
MAX_PAIRS = 4096            # triangle pairs collected per check
MAX_TRIANGLES = 400         # triangles returned per body
MAX_WINDINGS = 2_000_000    # triangles visited per set of points while proving an overlap
MAX_PARTS = 64              # separate pieces per body tested for lying inside the other body
CACHED = 16                 # meshes kept


@dataclass
class Inspection:
    status: str                     # "clear" | "contact" (touching, or overlap not certain) | "overlap" (proven)
    distance: float                 # metres, 0 unless clear
    point_a: tuple | None = None    # world, metres
    point_b: tuple | None = None
    triangles_a: tuple = ()         # world triangles to highlight, three (x, y, z) points each
    triangles_b: tuple = ()
    note: str = ""


def _fcl():
    try:
        import fcl
    except ImportError as e:
        raise ValueError("Measuring between parts needs the python-fcl package, which is not installed.") from e
    return fcl


def _sample(items, limit):
    """At most `limit` items, evenly spread."""
    if len(items) <= limit:
        return items
    return items[np.linspace(0, len(items) - 1, limit).astype(int)]


class _Mesh:
    """One scaled mesh in millimetres with its BVH and what is needed to tell inside from outside."""

    def __init__(self, vertices, faces, scale, name):
        fcl = _fcl()
        v = np.array(vertices, float).reshape(-1, 3) * scale * MM
        f = np.array(faces, np.int64).reshape(-1, 3)
        if not len(v) or not len(f):
            raise ValueError(f"'{name}' has no surface to measure.")
        if not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
            raise ValueError(f"The mesh of '{name}' is damaged and cannot be measured.")
        self.vertices = v
        self._topology(f, name)
        self.bvh = fcl.BVHModel()
        self.bvh.beginModel(len(self.faces), len(v))
        self.bvh.addSubModel(v, self.faces)
        self.bvh.endModel()

    def _topology(self, f, name):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        v = self.vertices
        # Weld first: STL files store three separate corners per triangle.
        grid = max(float(np.ptp(v, axis=0).max()), 1e-9) * 1e-7
        _, first, weld = np.unique(np.round((v - v.min(axis=0)) / grid).astype(np.int64), axis=0,
                                   return_index=True, return_inverse=True)
        w = weld.reshape(-1)[f]
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        area = np.linalg.norm(n, axis=1)
        keep = area > 0
        if not keep.any():
            raise ValueError(f"'{name}' has no surface to measure.")

        start, end = w.ravel(), np.roll(w, -1, axis=1).ravel()
        edge = np.minimum(start, end) * len(first) + np.maximum(start, end)
        unique, inverse = np.unique(edge, return_inverse=True)
        # Closed when every edge is walked as often in one direction as in the other.
        self.closed = not np.bincount(inverse.reshape(-1), np.sign(end - start), len(unique)).any()

        # How far the facets can be from the curved surface they stand for: the sagitta across a smooth edge.
        order = np.argsort(edge, kind="stable")
        same = np.flatnonzero(np.diff(edge[order]) == 0)
        e1, e2 = order[same], order[same + 1]
        ok = keep[e1 // 3] & keep[e2 // 3] & (start[e1] != end[e1])
        e1, e2 = e1[ok], e2[ok]
        t1, t2 = e1 // 3, e2 // 3
        turn = np.arccos(np.clip(np.einsum("ij,ij->i", n[t1], n[t2]) / (area[t1] * area[t2]), -1, 1))
        length = np.linalg.norm(v[first[start[e1]]] - v[first[end[e1]]], axis=1)
        height = np.minimum(area[t1], area[t2]) / np.maximum(length, 1e-12)
        self.facet = float(np.where(turn < SMOOTH, height / 2 * np.tan(turn / 4), 0).max(initial=0))

        self.faces = f[keep]
        self.triangles = v[self.faces]
        w = w[keep]
        links = np.ones(2 * len(w), np.int8), (w[:, :2].ravel(), w[:, 1:].ravel())
        label = connected_components(coo_matrix(links, shape=(len(first),) * 2), directed=False)[1][w[:, 0]]
        order = np.argsort(label, kind="stable")
        cuts = np.flatnonzero(np.diff(label[order])) + 1
        self.parts = sorted(np.split(order, cuts), key=len, reverse=True)     # face indices of each piece

    def winding(self, point) -> float:
        """How many times the surface encloses the point: 0 outside and 1 inside a closed, sound mesh."""
        a, b, c = np.moveaxis(self.triangles - point, 1, 0)
        la, lb, lc = (np.sqrt(np.einsum("ij,ij->i", x, x)) for x in (a, b, c))
        top = np.einsum("ij,ij->i", a, np.cross(b, c))
        bottom = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la
                  + np.einsum("ij,ij->i", c, a) * lb)
        return float(abs(np.arctan2(top, bottom).sum()) / (2 * np.pi))


class _Placed:
    """A mesh at its pose in the working frame (body A's frame, millimetres)."""

    def __init__(self, mesh, name, rotation, position):
        fcl = _fcl()
        self.mesh, self.name, self.r, self.p = mesh, name, rotation, position
        self.object = fcl.CollisionObject(mesh.bvh, fcl.Transform(rotation, position))
        corners = self.out(mesh.triangles.reshape(-1, 3))
        self.lo, self.hi = corners.min(axis=0), corners.max(axis=0)
        # Depth below this surface from which a point is certainly inside the real part.
        self.need = 1.5 * mesh.facet + MARGIN

    def out(self, x):
        return x @ self.r.T + self.p

    def local(self, x):
        return (x - self.p) @ self.r

    def depth(self, points):
        """Distance of each point to the surface, regardless of the side it is on."""
        fcl = _fcl()
        dot = fcl.BVHModel()        # FCL has no point against mesh query; a tiny triangle serves as one
        dot.beginModel(1, 3)
        dot.addSubModel(np.array([[0, 0, 0], [1e-5, 0, 0], [0, 1e-5, 0]], float), np.array([[0, 1, 2]], np.int64))
        dot.endModel()
        o, request = fcl.CollisionObject(dot), fcl.DistanceRequest()
        out = []
        for p in points:
            o.setTranslation(p)
            out.append(max(0.0, fcl.distance(o, self.object, request, fcl.DistanceResult())))
        return np.array(out)


def _crossings(ta, tb):
    """(points, rows) where an edge of one triangle passes through the other, for rows of triangle pairs."""
    found, rows = [], []
    for s, t in ((ta, tb), (tb, ta)):
        o, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        for k in range(3):
            p, d = s[:, k], s[:, (k + 1) % 3] - s[:, k]
            h = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, h)
            size = np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
            ok = np.abs(det) > 1e-9 * size          # not parallel
            det = np.where(ok, det, 1)
            x = p - o
            u = np.einsum("ij,ij->i", x, h) / det
            q = np.cross(x, e1)
            v = np.einsum("ij,ij->i", d, q) / det
            at = np.einsum("ij,ij->i", e2, q) / det
            ok &= (u > -1e-9) & (v > -1e-9) & (u + v < 1 + 1e-9) & (at > -1e-9) & (at < 1 + 1e-9)
            found.append(p[ok] + at[ok, None] * d[ok])
            rows.append(np.flatnonzero(ok))
    return np.concatenate(found), np.concatenate(rows)


def _below(points, ta, tb, da, db):
    """Move points shared by two triangles to depth `da` under the one and `db` under the other."""
    na, nb = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) for t in (ta, tb))
    na, nb = (n / np.linalg.norm(n, axis=1)[:, None] for n in (na, nb))
    g = np.einsum("ij,ij->i", na, nb)
    ok = np.abs(g) < 0.99
    points, na, nb, g = points[ok], na[ok], nb[ok], g[ok, None]
    return points - ((da - g * db) * na + (db - g * da) * nb) / (1 - g * g)


def _proof(a, b, pairs, ta, tb, crossings, rows):
    """A point that is certainly inside both parts, whose surfaces meet, or None."""
    lo, hi = np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi)
    steps = (np.arange(5) + 0.5) / 5
    middle = lo + (hi - lo) * np.stack(np.meshgrid(steps, steps, steps), axis=-1).reshape(-1, 3)
    if len(crossings) > 1:
        i, j = np.random.default_rng(0).integers(len(crossings), size=(2, 96))
        few = _sample(np.arange(len(crossings)), 64)
        nudged = [_below(crossings[few], ta[rows[few]], tb[rows[few]], k * a.need, k * b.need) for k in (1.1, 3)]
        middle = np.concatenate([(crossings[i] + crossings[j]) / 2, middle, *nudged])

    def shared(points):
        return points[((points >= lo) & (points <= hi)).all(axis=1)]
    # Mesh corners lie on the real surface, so depth below the other surface is enough. Any other point has to
    # be deep inside both.
    trials = []
    for x, y, column in ((a, b, 0), (b, a, 1)):
        if y.mesh.closed:
            corners = x.mesh.triangles[_sample(np.unique(pairs[:, column]), 40)].reshape(-1, 3)
            pieces = np.array([x.mesh.triangles[part[0], 0] for part in x.mesh.parts[:MAX_PARTS]])
            points = shared(x.out(np.unique(np.concatenate([corners, pieces]), axis=0)))
            trials.append((points, y.depth(points) - y.need, (y,)))
    if a.mesh.closed and b.mesh.closed:
        middle = shared(middle)
        trials.append((middle, np.minimum(a.depth(middle) - a.need, b.depth(middle) - b.need), (a, b)))
    for points, spare, solids in trials:
        limit = max(24, MAX_WINDINGS // sum(len(s.mesh.faces) for s in solids))
        for i in np.argsort(-spare)[:limit]:
            # Enclosed exactly once: more often means pieces that overlap or a cavity facing the wrong way.
            if spare[i] > 0 and all(abs(s.mesh.winding(s.local(points[i])) - 1) < 0.01 for s in solids):
                return points[i]
    return None


def _enclosed(x, y):
    """(status, point, face indices of x, note) if a piece of `x` lies within `y`. The surfaces do not cross."""
    note, unsure = "", None
    corners = y.mesh.triangles.reshape(-1, 3)
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    for part in x.mesh.parts[:MAX_PARTS]:
        corners = y.local(x.out(x.mesh.triangles[part].reshape(-1, 3)))
        if (corners.min(axis=0) < lo).any() or (corners.max(axis=0) > hi).any():
            continue
        points = y.out(_sample(corners, 24))
        depth = y.depth(points)
        best = int(np.argmax(depth))
        # The surfaces do not cross, so one corner decides for the whole piece.
        turns = y.mesh.winding(y.local(points[best]))
        if not y.mesh.closed:
            if turns > 0.95:        # all but closed, e.g. hairline cracks between CAD faces
                unsure = unsure or (points[best], part, f"'{x.name}' seems to be inside '{y.name}', whose mesh is not closed.")
            else:
                note = f"'{y.name}' is an open mesh, so this is the distance between the surfaces."
        elif abs(turns - 1) < 0.01 and depth[best] > y.need:
            return "overlap", points[best], part, f"'{x.name}' is inside '{y.name}'."
        elif turns > 0.5:
            unsure = unsure or (points[best], part, f"'{x.name}' may be inside '{y.name}'; the meshes do not settle it.")
    if unsure:
        return "contact", *unsure
    return None, None, None, note


class MeshInspector:
    """Measures between bodies; keeps the search trees of recently used meshes."""

    def __init__(self):
        self._meshes: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def check(self, scene, a, b) -> Inspection:
        """Compare two bodies at the poses they carry. Raises ValueError with a message for the user."""
        if a.id == b.id:
            raise ValueError("Pick two different parts to measure between.")
        with self._lock:
            try:
                return self._check(scene, a, b)
            except ValueError:
                raise
            except MemoryError as e:
                raise ValueError("There is not enough memory to measure these parts.") from e
            except Exception as e:
                raise ValueError(f"'{a.name}' and '{b.name}' could not be measured: {e}") from e

    def _mesh(self, scene, body) -> _Mesh:
        scale = np.array(body.scale, float)
        if scale.shape != (3,) or not np.isfinite(scale).all() or not scale.all():
            raise ValueError(f"'{body.name}' has an invalid scale and cannot be measured.")
        v = f = None
        if body.shape == "mesh":
            if body.asset not in scene.assets:
                raise ValueError(f"The mesh of '{body.name}' is missing.")
            v, f = body_mesh(scene, body)
            key = (id(v), id(f), *scale)
        else:
            key = (body.shape, *sorted(body.size.items()), *scale)
        if key not in self._meshes:
            if v is None:
                # The same triangles, made in millimetres: at metre scale trimesh drops the facets of tiny parts.
                big = replace(body, size={k: x * MM for k, x in body.size.items()})
                mesh = _Mesh(*body_mesh(scene, big), scale / MM, body.name)
            else:
                mesh = _Mesh(v, f, scale, body.name)
            self._meshes[key] = mesh, v, f      # holding the arrays keeps their ids from being reused
            while len(self._meshes) > CACHED:
                self._meshes.popitem(last=False)
        self._meshes.move_to_end(key)
        return self._meshes[key][0]

    def _check(self, scene, body_a, body_b) -> Inspection:
        fcl = _fcl()
        for body in (body_a, body_b):
            if not np.isfinite([*body.position, *body.rotation]).all():
                raise ValueError(f"'{body.name}' has an invalid position and cannot be measured.")
        ra, rb = quat_to_mat(body_a.rotation), quat_to_mat(body_b.rotation)
        pa, pb = np.array(body_a.position, float), np.array(body_b.position, float)
        # Work in A's frame, which keeps full precision far from the world origin.
        a = _Placed(self._mesh(scene, body_a), body_a.name, np.eye(3), np.zeros(3))
        b = _Placed(self._mesh(scene, body_b), body_b.name, ra.T @ rb, ra.T @ (pb - pa) * MM)

        def world(x):
            return np.asarray(x, float) / MM @ ra.T + pa

        def point(x):
            return tuple(world(x).tolist())

        def triangles(placed, faces):
            corners = world(placed.out(placed.mesh.triangles[_sample(faces, MAX_TRIANGLES)]))
            return tuple(tuple(tuple(p) for p in t) for t in corners.tolist())

        result = fcl.CollisionResult()
        fcl.collide(a.object, b.object, fcl.CollisionRequest(num_max_contacts=MAX_PAIRS, enable_contact=True), result)
        if result.contacts:
            pairs = np.unique([(c.b1, c.b2) for c in result.contacts], axis=0)
            ta, tb = a.mesh.triangles[pairs[:, 0]], b.out(b.mesh.triangles[pairs[:, 1]])
            crossings, rows = _crossings(ta, tb)
            at, status, note = _proof(a, b, pairs, ta, tb, crossings, rows), "overlap", ""
            if at is None:
                status = "contact"
                if len(crossings):          # a real meeting point near the middle of the contact
                    at = crossings[np.argmin(np.linalg.norm(crossings - crossings.mean(axis=0), axis=1))]
                else:                       # flush faces: the middle of where the first two triangles coincide
                    at = (np.maximum(ta[0].min(axis=0), tb[0].min(axis=0))
                          + np.minimum(ta[0].max(axis=0), tb[0].max(axis=0))) / 2
                opened = " and ".join(f"'{x.name}'" for x in (a, b) if not x.mesh.closed)
                note = "The surfaces meet. " + (
                    f"Overlap cannot be ruled out: the mesh of {opened} is not closed." if opened
                    else "Overlap could not be told from touching with these meshes.")
            return Inspection(status, 0.0, point(at), point(at), triangles(a, np.unique(pairs[:, 0])),
                              triangles(b, np.unique(pairs[:, 1])), note)

        near = fcl.DistanceResult()
        gap = fcl.distance(a.object, b.object, fcl.DistanceRequest(enable_nearest_points=True), near)
        if not np.isfinite(gap) or gap < 0 or near.b1 < 0 or near.b2 < 0:
            raise ValueError(f"The distance between '{body_a.name}' and '{body_b.name}' could not be measured.")
        notes = []
        for x, y in ((a, b), (b, a)):
            status, at, part, note = _enclosed(x, y)
            if status:
                shown = triangles(x, part)
                return Inspection(status, 0.0, point(at), point(at), shown if x is a else (), shown if x is b else (), note)
            if note:
                notes.append(note)
        near_a, near_b = (point(p) for p in near.nearest_points)
        if gap <= TOUCH:
            return Inspection("contact", 0.0, near_a, near_b, triangles(a, np.array([near.b1])),
                              triangles(b, np.array([near.b2])), "The surfaces touch.")
        facet = a.mesh.facet + b.mesh.facet
        if gap < facet:
            notes.append(f"Curved surfaces are drawn with flat facets that can be {facet:.2g} mm off, more than this gap.")
        return Inspection("clear", gap / MM, near_a, near_b, note=" ".join(notes))
