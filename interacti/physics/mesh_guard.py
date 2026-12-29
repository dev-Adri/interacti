"""Keeps the triangles that the user sees from passing through each other, whatever the collision shapes miss.

MuJoCo collides convex stand-ins. They may leave out a part of a mesh, or fill a slot that is really open. After every
step the guard therefore compares the real triangles of nearby bodies with FCL and acts in two stages:

* Surfaces that cross by a few micrometres become additional contacts of the next solve (`inject`), so weight, friction,
  rebound, joints and dragging are handled by MuJoCo like for any other contact.
* Surfaces that would cross deeper are stopped on the way (`advance`): the motion of the step is followed up to the first
  impact, and only the part of the rest that leads into the obstacle is taken away, weighted by mass. Sliding along a
  surface, moving away from it and bodies that are not involved keep their motion.

Only pairs with at least one mesh are looked at; two primitives have exact collision shapes already, and meshes
with hulls made for them (`MeshAsset.trust_hulls`) count as such. Bodies that overlap to begin with are left to MuJoCo
until they have come apart.
"""
from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import dataclass, replace

import mujoco as mj
import numpy as np

from ..geometry import body_mesh

log = logging.getLogger(__name__)
MM = 1000.0                 # FCL has absolute tolerances that suit millimetres
TOLERANCE = 0.01, 0.1       # mm, smallest and largest depth that is allowed on top of the error of the facets
SMOOTH = np.radians(35)     # facets that meet at a smaller angle stand for a curved surface
EROSION = 0.1              # of the depth that is looked for, how far faces are moved inward for the quick check at most
MAX_PAIRS = 4096            # triangle pairs asked from FCL
MAX_TRIALS = 400            # of these, how many are measured
MAX_CLOSE = 96              # and how many are looked at closely
MAX_POINTS = 8              # contacts per pair of bodies
MAX_SAMPLES = 48            # positions tried along the motion of one step
MAX_CLIMB = 64
FLAT = 1 - 1e-6              # cosine between a direction and the normal of a face that is level in it
BLOCKED = 1e-4              # mobility along a normal, relative to that of the free bodies, that joints leave at least
GUARD_IMPEDANCE = 0.98      # of added contacts
CACHED = 128                # meshes kept


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _cross(a, b):
    """np.cross for plain 3-vectors in the last axis, several times faster on small arrays."""
    ax, ay, az = a[..., 0], a[..., 1], a[..., 2]
    bx, by, bz = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], axis=-1)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


class Surface:
    """A scaled mesh in millimetres: search tree, outward normals and which corners are neighbours."""

    def __init__(self, vertices, faces, scale):
        v = np.array(vertices, float).reshape(-1, 3) * scale
        f = np.array(faces, np.int64).reshape(-1, 3)
        if not len(f) or not np.isfinite(v).all() or f.min() < 0 or f.max() >= len(v):
            raise ValueError("the mesh is empty or damaged")
        size = float(np.ptp(v, axis=0).max())
        # STL files store three separate corners per triangle.
        _, first, weld = np.unique(np.round((v - v.min(axis=0)) / max(size * 1e-7, 1e-9)).astype(np.int64), axis=0,
                                   return_index=True, return_inverse=True)
        v, f = v[first], weld.reshape(-1)[f]
        n = _cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        area = np.linalg.norm(n, axis=1)
        keep = area > 1e-12 * size * size
        if not keep.any():
            raise ValueError("the mesh has no surface")
        f, n, area = f[keep], n[keep], area[keep]
        self.vertices, self.triangles = v, v[f]
        self.normals = n / area[:, None]
        used = v[f.ravel()]
        self.low, self.high = used.min(axis=0), used.max(axis=0)
        self.thickness = float((self.high - self.low).min())

        start, end = f.ravel(), np.roll(f, -1, axis=1).ravel()
        edge = np.minimum(start, end) * len(v) + np.maximum(start, end)
        order = np.argsort(edge, kind="stable")
        same = np.flatnonzero(np.diff(edge[order]) == 0)
        e1, e2 = order[same], order[same + 1]
        t1, t2 = e1 // 3, e2 // 3
        turn = np.arccos(np.clip(_dot(self.normals[t1], self.normals[t2]), -1, 1))
        height = np.minimum(area[t1], area[t2]) / np.maximum(np.linalg.norm(v[start[e1]] - v[end[e1]], axis=1), 1e-12)
        # How far the facets are from the curved surface they stand for, but for a few odd edges such as shallow chamfers
        off = np.where(turn < SMOOTH, height / 2 * np.tan(turn / 4), 0)
        self.facet = min(float(np.percentile(off, 99.5)) if len(off) else 0.0, 0.01 * self.thickness)
        _, inverse = np.unique(edge, return_inverse=True)
        closed = not np.bincount(inverse.reshape(-1), np.sign(end - start)).any()
        volume = float(np.einsum("ij,ij->", self.triangles[:, 0], _cross(self.triangles[:, 1], self.triangles[:, 2])))
        self.closed = closed and abs(volume) > 1e-9 * size ** 3
        if self.closed and volume < 0:
            self.normals = -self.normals

        link = np.unique(np.concatenate([start * len(v) + end, end * len(v) + start]))
        self.neighbour = link % len(v)
        self.count = np.bincount(link // len(v), minlength=len(v))
        self.first = np.cumsum(self.count) - self.count
        around = np.argsort(f.ravel(), kind="stable")
        self.fan = around // 3          # faces around each corner
        self.fan_count = np.bincount(f.ravel(), minlength=len(v))
        self.fan_first = np.cumsum(self.fan_count) - self.fan_count
        self.faces = f
        self.tree = _tree(v, f)
        self._hull = None
        self._eroded = {}

    @property
    def hull(self):
        if self._hull is None:
            from scipy.spatial import ConvexHull, QhullError
            try:
                self._hull = self.vertices[ConvexHull(self.vertices).vertices]
            except QhullError:          # flat
                self._hull = self.vertices[np.unique(self.faces)]
        return self._hull

    def eroded(self, inward: float):
        """(search tree with the faces moved `inward`, furthest that any point of the surface moved for that)."""
        if inward not in self._eroded:
            f, n = self.faces.ravel(), np.repeat(self.normals, 3, axis=0)

            def around(x):
                return np.bincount(f, x, minlength=len(self.vertices))
            # Least squares for corners where more than three faces meet; the small term keeps flat ones solvable.
            lhs = np.stack([around(n[:, i] * n[:, j]) for i in range(3) for j in range(3)], axis=-1).reshape(-1, 3, 3)
            rhs = np.stack([around(-inward * n[:, i]) for i in range(3)], axis=-1)
            move = np.linalg.solve(lhs + 1e-2 * np.eye(3), rhs[..., None])[..., 0]
            size = np.linalg.norm(move, axis=1)
            move *= np.minimum(1, 3 * inward / np.maximum(size, 1e-300))[:, None]       # sharp corners
            self._eroded[inward] = _tree(self.vertices + move, self.faces), float(min(size.max(), 3 * inward))
        return self._eroded[inward]

    def climb(self, corner, direction, enough):
        """Height of the local summit in `direction` that is reached from each corner by walking along edges.

        A face that points in the direction is a summit, whatever lies beyond its rim. A walk ends above `enough`.
        """
        at = corner.copy()
        height = _dot(self.vertices[at], direction)
        active = np.flatnonzero(height <= enough)
        for _ in range(MAX_CLIMB):
            if not len(active):
                break
            starts, owner, faces = _lists(self.fan_first, self.fan_count, at[active])
            level = np.maximum.reduceat(_dot(self.normals[self.fan[faces]], direction[active][owner]), starts) > FLAT
            active = active[~level]
            if not len(active):
                break
            starts, owner, near = _lists(self.first, self.count, at[active])
            near = self.neighbour[near]
            h = _dot(self.vertices[near], direction[active][owner])
            best = np.maximum.reduceat(h, starts)
            hit = np.flatnonzero(h == best[owner])
            hit = hit[np.concatenate([[True], np.diff(owner[hit]) > 0])]
            better = best > height[active] + 1e-6
            active = active[better]
            at[active], height[active] = near[hit[better]], best[better]
            active = active[height[active] <= enough[active]]
        return height

    def encloses(self, point) -> bool:
        a, b, c = np.moveaxis(self.triangles - point, 1, 0)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        top = _dot(a, _cross(b, c))
        bottom = la * lb * lc + _dot(a, b) * lc + _dot(b, c) * la + _dot(c, a) * lb
        return bool(abs(np.arctan2(top, bottom).sum()) > np.pi)


def _tree(vertices, faces):
    import fcl
    tree = fcl.BVHModel()
    tree.beginModel(len(faces), len(vertices))
    tree.addSubModel(vertices, faces)
    tree.endModel()
    return tree


def _lists(first, count, which):
    """Concatenated index ranges of some rows of a ragged table: (start of each, owner of each entry, entries)."""
    n = count[which]
    starts = np.cumsum(n) - n
    owner = np.repeat(np.arange(len(which)), n)
    return starts, owner, np.arange(len(owner)) - starts[owner] + first[which][owner]


def _pierce(s, t):
    """(rows, edges of s, points) where an edge of one triangle of a pair goes through the other triangle."""
    o, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    rows, edges, points = [], [], []
    for k in range(3):
        p, d = s[:, k], s[:, (k + 1) % 3] - s[:, k]
        h = _cross(d, e2)
        det = _dot(e1, h)
        ok = np.abs(det) > 1e-9 * np.linalg.norm(d, axis=1) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
        det = np.where(ok, det, 1)
        x = p - o
        q = _cross(x, e1)
        u, v, at = _dot(x, h) / det, _dot(d, q) / det, _dot(e2, q) / det
        r = np.flatnonzero(ok & (u > -1e-9) & (v > -1e-9) & (u + v < 1 + 1e-9) & (at > -1e-9) & (at < 1 + 1e-9))
        rows.append(r)
        edges.append(d[r])
        points.append(p[r] + at[r, None] * d[r])
    return np.concatenate(rows), np.concatenate(edges), np.concatenate(points)


def _spread(points, normals, depth, size):
    """Indices of a few points that are far apart or have different normals, the deepest one first."""
    where = np.hstack([points / max(size, 1e-9), normals])
    chosen = [int(np.argmax(depth))]
    far = np.linalg.norm(where - where[chosen[0]], axis=1)
    while len(chosen) < min(MAX_POINTS, len(points)):
        i = int(np.argmax(far))
        if far[i] < 1e-3:
            break
        chosen.append(i)
        far = np.minimum(far, np.linalg.norm(where - where[i], axis=1))
    return np.array(chosen)


NOTHING = 0.0, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))


def _touch(a, b, r, t) -> bool:
    """Whether any triangles of two search trees meet; stops at the first."""
    import fcl
    return bool(fcl.collide(fcl.CollisionObject(a), fcl.CollisionObject(b, fcl.Transform(r, t)),
                            fcl.CollisionRequest(), fcl.CollisionResult()))


def _gap(a, b, r, t) -> float:
    import fcl
    return float(fcl.distance(fcl.CollisionObject(a), fcl.CollisionObject(b, fcl.Transform(r, t)),
                              fcl.DistanceRequest(), fcl.DistanceResult()))


def measure(a: Surface, b: Surface, r, t, level: float, enough: float):
    """How deep surface `b`, placed at (r, t) in the frame of `a`, crosses `a`: (depth, depths, normals, points).

    A normal is the direction in which `a` has to move to get free, a depth how far. Contacts are listed only where that
    is more than `level`; depths beyond `enough` are only known to be beyond it. For every pair of crossing triangles the
    depth is taken from the whole feature that pokes through (`climb`), not from the triangle: triangles can be much
    smaller than the depth, and the seams within a flat face must not stop anything that slides over them.
    """
    import fcl
    result = fcl.CollisionResult()
    fcl.collide(fcl.CollisionObject(a.tree), fcl.CollisionObject(b.tree, fcl.Transform(r, t)),
                fcl.CollisionRequest(num_max_contacts=MAX_PAIRS, enable_contact=True), result)
    if not result.contacts:
        return NOTHING
    codes = np.unique(np.array([c.b1 * len(b.faces) + c.b2 for c in result.contacts], np.int64))
    ia, ib = codes // len(b.faces), codes % len(b.faces)
    ta, tb = a.triangles[ia], b.triangles[ib] @ r.T + t
    na, nb = a.normals[ia], b.normals[ib] @ r.T
    if len(ia) > MAX_TRIALS:
        rough = np.minimum((np.einsum("nj,nj->n", nb, tb[:, 0])[:, None] - np.einsum("nkj,nj->nk", ta, nb)).max(axis=1),
                           (np.einsum("nj,nj->n", na, ta[:, 0])[:, None] - np.einsum("nkj,nj->nk", tb, na)).max(axis=1))
        few = np.argsort(-rough)[:MAX_TRIALS]
        ia, ib, ta, tb, na, nb = (x[few] for x in (ia, ib, ta, tb, na, nb))

    def top(x, i, tri, rows, d, local, offset):
        """Summit of `x` next to these triangles in direction `d`, plus the offset."""
        start = x.faces[i[rows], np.einsum("nkj,nj->nk", tri[rows], d).argmax(axis=1)]
        # Many triangles share corners and directions
        code = np.column_stack([start, np.round(local * 1e7).astype(np.int64), np.round(offset * 1e7).astype(np.int64)])
        order = np.lexsort(code.T)
        new = np.concatenate([[True], (np.diff(code[order], axis=0) != 0).any(axis=1)])
        one = order[new]
        back = np.empty(len(order), int)
        back[order] = np.cumsum(new) - 1
        return x.climb(start[one], local[one], enough - offset[one])[back] + offset

    def top_a(rows, d, offset):
        return top(a, ia, ta, rows, d, d, offset)

    def top_b(rows, d, offset):
        return top(b, ib, tb, rows, d, d @ r, offset + d @ t)

    # The surface of one triangle against the corner that pokes through it
    every = np.arange(len(ia))
    depth, normal = np.full(len(ia), np.inf), np.zeros((len(ia), 3))

    def offer(rows, d, x):
        better = x < depth[rows]
        depth[rows[better]], normal[rows[better]] = x[better], d[better]
    for sign in (1,) if b.closed else (1, -1):
        d = sign * nb
        offer(every, d, top_a(every, -d, _dot(d, tb[:, 0])))
    for sign in (1,) if a.closed else (1, -1):
        d = -sign * na
        offer(every, d, top_b(every, d, -_dot(d, ta[:, 0])))
    rows = np.flatnonzero(depth > level)
    if not len(rows):
        return max(float(depth.max()), 0.0), *NOTHING[1:]
    if len(rows) > MAX_CLOSE:
        rows = rows[np.linspace(0, len(rows) - 1, MAX_CLOSE).astype(int)]

    # Edges that cross each other, and faces nearby that already keep the parts apart
    ra, ea, pa = _pierce(ta[rows], tb[rows])
    rb, eb, pb = _pierce(tb[rows], ta[rows])
    i, j = np.nonzero(ra[:, None] == rb[None])
    axes = _cross(_unit(ea[i]), _unit(eb[j]))
    axes = _unit(axes[np.linalg.norm(axes, axis=1) > 1e-3])
    apart = normal[depth <= level]
    if len(apart):
        apart = apart[np.unique(np.round(apart, 2), axis=0, return_index=True)[1]]
        axes = np.vstack([axes, apart[np.linspace(0, len(apart) - 1, min(len(apart), 8)).astype(int)]])
    if len(axes):
        axes = axes * np.where(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)] < 0, -1, 1)[:, None]
        axes = axes[np.unique(np.round(axes, 2), axis=0, return_index=True)[1]]
        if len(axes) > 12:
            axes = axes[np.linspace(0, len(axes) - 1, 12).astype(int)]
        axes = np.vstack([axes, -axes])
        many, d = np.repeat(rows, len(axes)), np.tile(axes, (len(rows), 1))
        x = top_a(many, -d, np.zeros(len(many)))
        x = np.where(np.isfinite(x), top_b(many, d, x), x).reshape(len(rows), -1)
        best = x.argmin(axis=1)
        offer(rows, axes[best], x[np.arange(len(rows)), best])

    at, points = rows[np.concatenate([ra, rb])], np.concatenate([pa, pb])
    ok = depth[at] > level
    at, points = at[ok], points[ok]
    if not len(at):         # flush triangles have no point in common; their neighbours tell the depth
        return min(max(float(depth.min()), 0.0), level), *NOTHING[1:]
    few = _spread(points, normal[at], depth[at], a.thickness + b.thickness)
    # The deepest is judged over all contacts, not only over those that are passed on
    return float(depth[at].max()), depth[at][few], normal[at][few], points[few]


@dataclass(eq=False)
class _Pair:
    k: int                  # its own number
    a: int                  # index in the guard's lists
    b: int                  # the same, -1 = ground
    tolerance: float        # mm
    allowed: float | None = None    # mm; None = not measured yet, inf = overlapping from the start
    base: float | None = None       # what `allowed` returns to; the solver pushes the parts apart to a bit less than this
    seen: tuple | None = None       # relative pose of the last measurement and the level it was made for
    wait: int = 0                   # measurements before the gap is worth knowing again
    found: tuple = NOTHING
    streak: int = 0                 # steps in a row in which it had to be stopped
    filled: bool = False            # the collision shapes overlap where the meshes are apart
    judged: int = 0


class MeshGuard:
    def __init__(self, previous: MeshGuard | None = None):
        self.enabled = False
        self.corrections = 0            # steps in which a motion was cut short, for tests and diagnosis
        self.measured = 0               # triangle queries, likewise
        self._surfaces: OrderedDict = previous._surfaces if previous else OrderedDict()
        self._pairs: list[_Pair] = []
        self._active: list[_Pair] = []
        self._failed = False
        self.problem = ""              # for the user, once it gave up

    # ------------------------------------------------------------------ setting up
    def load(self, scene, m, index: dict) -> None:
        """Choose the pairs to watch. Search trees are built when two bodies first come near each other."""
        self.m, self.scene_bodies = m, []
        self._probe = mj.MjData(m)
        self._of_pair, self._pairs = {}, []
        self._mesh_of = []
        mesh = []

        def checked(body):
            return body.shape == "mesh" and body.collides and not scene.assets[body.asset].trust_hulls
        for bid, i in index.items() if any(checked(scene.bodies[k]) for k in index) else ():
            body = scene.bodies[bid]
            if not body.collides or not m.body_geomnum[i]:
                continue
            v, f = body_mesh(scene, body)
            if not len(v) or not len(f):
                continue
            self.scene_bodies.append(replace(body, size=dict(body.size), scale=list(body.scale)))
            self._mesh_of.append((v, f))
            mesh.append((i, checked(body), v.min(axis=0) * body.scale, v.max(axis=0) * body.scale))
        used = {id(v) for v, _ in self._mesh_of}
        for key in [k for k, (_, v, _) in self._surfaces.items() if isinstance(k[0], int) and id(v) not in used]:
            del self._surfaces[key]
        self._body = np.array([x[0] for x in mesh], int)
        is_mesh = np.array([x[1] for x in mesh], bool)
        low, high = (np.array([x[k] for x in mesh], float).reshape(-1, 3) for k in (2, 3))
        self._centre, self._half = (low + high) / 2, (high - low) / 2
        self._radius = np.linalg.norm(self._half, axis=1)
        self._thin = 2 * self._half.min(axis=1, initial=np.inf) * MM
        if not is_mesh.any():
            self._ia = self._ib = self._ground = np.zeros(0, int)
            return
        a, b = np.triu_indices(len(mesh), 1)
        weld = m.body_weldid[self._body]
        ok = (is_mesh[a] | is_mesh[b]) & (weld[a] != weld[b])
        apart = {int(s) for s in m.exclude_signature}

        def excluded(i, j):
            return (min(i, j) << 16) + max(i, j) in apart
        both = [(int(i), int(j)) for i, j in zip(a[ok], b[ok]) if not excluded(int(self._body[i]), int(self._body[j]))]
        self._ia, self._ib = np.array(both, int).reshape(-1, 2).T
        plane = m.body_geomnum[0] > 0
        self._ground = np.array([i for i in np.flatnonzero(is_mesh & (weld > 0)) if plane
                                 and not excluded(0, int(self._body[i]))], int)
        self.reset()

    def set_enabled(self, on: bool) -> None:
        if on != self.enabled:
            self.enabled = on
            self.reset()

    def reset(self) -> None:
        """Forget what was measured, e.g. because the bodies were moved by hand."""
        both = [(int(a), int(b)) for a, b in zip(self._ia, self._ib)] + [(int(a), -1) for a in self._ground]
        self._pairs = [_Pair(k, a, b, 0.0) for k, (a, b) in enumerate(both)]
        # Relative poses of the last measurements, and how far the parts may move before the next one is due (mm)
        self._seen_r, self._seen_c = np.zeros((len(self._ia), 3, 3)), np.zeros((len(self._ia), 3))
        self._spare = np.full(len(self._ia), -np.inf)
        self._of_pair = {tuple(sorted((int(self._body[p.a]), int(self._body[p.b])))): p for p in self._pairs if p.b >= 0}
        self._active: list[_Pair] = []
        self._last = None

    @property
    def watching(self) -> bool:
        return self.enabled and not self._failed and bool(self._pairs)

    def _surface(self, i: int) -> Surface:
        body, (v, f) = self.scene_bodies[i], self._mesh_of[i]
        scale = np.array(body.scale, float)
        if body.shape == "mesh":
            key = id(v), id(f), *scale
        else:
            key = body.shape, *sorted(body.size.items()), *scale
        if key not in self._surfaces:
            if body.shape == "mesh":
                made = Surface(v, f, scale * MM)
            else:       # made in millimetres: at metre scale trimesh drops the facets of tiny parts
                made = Surface(*body_mesh(None, replace(body, size={k: x * MM for k, x in body.size.items()})), scale)
            self._surfaces[key] = made, v, f        # holding the arrays keeps their ids from being reused
            while len(self._surfaces) > CACHED:
                self._surfaces.popitem(last=False)
        self._surfaces.move_to_end(key)
        return self._surfaces[key][0]

    # ------------------------------------------------------------------ measuring
    def _measure(self, p: _Pair, pose):
        """(depth, depths, normals, points) of a pair, lengths in mm, directions and points in the frame of `a`."""
        x, r = pose
        i = self._body[p.a]
        ra = r[i]
        a = self._surface(p.a)
        if p.b < 0:
            if not p.tolerance:
                p.tolerance = float(np.clip(5e-3 * self._thin[p.a], *TOLERANCE))
            z = a.hull @ ra[2] + x[i, 2] * MM
            depth = float(-z.min())
            level = self._level(p)
            low = np.flatnonzero(-z > level)
            if not len(low):
                return max(depth, 0.0), *NOTHING[1:]
            up = np.repeat(ra[2][None], len(low), axis=0)
            few = _spread(a.hull[low], up, -z[low], a.thickness)
            return depth, -z[low][few], up[few], a.hull[low][few]
        j = self._body[p.b]
        rel, t = ra.T @ r[j], ra.T @ (x[j] - x[i]) * MM
        level = self._level(p)
        if p.seen is not None and p.seen[2] == level:
            # No point of b has moved further than this since the last measurement, so nothing can be deeper by more.
            old = p.seen
            way = np.linalg.norm(t - old[1] + (rel - old[0]) @ self._centre[p.b] * MM) \
                + np.linalg.norm(rel - old[0]) / np.sqrt(2) * self._radius[p.b] * MM
            if way < 1e-7:
                return p.found
            if not len(p.found[1]) and p.found[0] + way <= level:
                return p.found[0] + way, *p.found[1:]
        b = self._surface(p.b)
        if not p.tolerance:
            p.tolerance = float(np.clip(5e-3 * min(self._thin[p.a], self._thin[p.b]), *TOLERANCE)) + a.facet + b.facet
            level = self._level(p)
        self.measured += 1
        p.seen = rel, t, level
        # Faces that slide on each other meet in many triangles, which is slow to measure and nearly always harmless. If
        # they come apart when one body is made slightly smaller, the depth is at most `shift`, which is below the level.
        # Only few different sizes are used, so that pairs share them.
        tree, shift = b.eroded(float(2.0 ** np.floor(np.log2(EROSION * level))))
        if not _touch(a.tree, tree, rel, t):
            gap = 0.0
            if p.wait > 0:
                p.wait -= 1
            else:       # how far the parts can move before they have to be looked at again
                gap = max(_gap(a.tree, tree, rel, t), 0.0)
                p.wait = 0 if gap > 4 * level else 10
            p.found = shift - gap, *NOTHING[1:]
        else:
            limit = p.allowed if p.allowed and np.isfinite(p.allowed) else 0
            p.found = measure(a, b, rel, t, level, max(8 * p.tolerance, 1.5 * limit))
        self._seen_r[p.k], self._seen_c[p.k] = rel, rel @ self._centre[p.b] + t / MM
        if p.allowed == np.inf:         # it has to get out by that much first
            self._spare[p.k] = p.found[0] - p.tolerance
        else:
            self._spare[p.k] = -np.inf if len(p.found[1]) else level - p.found[0]
        return p.found

    def _settle(self, p: _Pair, depth: float) -> None:
        """Set the depth that is allowed for good, inf = any."""
        level = self._level(p)
        p.allowed, p.base = depth, depth if np.isfinite(depth) else None
        if self._level(p) != level and p.b >= 0:
            self._spare[p.k] = -np.inf

    @staticmethod
    def _level(p: _Pair) -> float:
        """Depth at which the surfaces come to rest on each other."""
        return (p.base or p.tolerance) - 0.5 * p.tolerance

    def _baseline(self, p: _Pair, pose) -> None:
        depth = self._measure(p, pose)[0]
        self._settle(p, p.tolerance if depth <= p.tolerance else depth + 0.5 * p.tolerance if depth <= 4 * p.tolerance
                     else np.inf)

    def prepare(self, d) -> None:
        """Measure what is close together now, so that the first steps do not have to wait for the search trees."""
        if not self.watching:
            return
        try:
            pose = d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy()
            for p, _ in self._near(pose, pose):
                if p.allowed is None:
                    self._baseline(p, pose)
        except Exception as e:
            self._give_up(e)

    def _pose_at(self, q, dq=None, t: float = 0.0):
        d = self._probe
        d.qpos[:] = q
        if dq is not None and t:
            mj.mj_integratePos(self.m, d.qpos, dq, t)
        mj.mj_kinematics(self.m, d)
        return d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy()

    def _near(self, start, end):
        """Pairs whose bounding boxes meet anywhere along the motion, with the number of positions to try."""
        n = self._body
        centres, halves = [], []
        for x, r in (start, end):
            centres.append(x[n] + np.einsum("nij,nj->ni", r[n], self._centre))
            halves.append(np.einsum("nij,nj->ni", np.abs(r[n]), self._half))
        turn = 2 * np.arcsin(np.clip(np.linalg.norm(end[1][n] - start[1][n], axis=(1, 2)) / np.sqrt(8), 0, 1))
        way = np.linalg.norm(centres[1] - centres[0], axis=1)
        bulge = (way / 2 * np.tan(turn / 4) + self._radius * (1 - np.cos(turn / 2)) + 1e-6)[:, None]
        low = np.minimum(centres[0] - halves[0], centres[1] - halves[1]) - bulge
        high = np.maximum(centres[0] + halves[0], centres[1] + halves[1]) + bulge
        meet = np.flatnonzero(((low[self._ia] <= high[self._ib]) & (low[self._ib] <= high[self._ia])).all(axis=1))
        out = []
        if len(meet):
            a, b = self._ia[meet], self._ib[meet]

            def seen_from(one, other):
                """How far any point of the other body moves in the frame of one, and where it ends up."""
                back = [np.swapaxes(r[n[one]], 1, 2) for _, r in (start, end)]
                turned = [f @ r[n[other]] for f, (_, r) in zip(back, (start, end))]
                at = [np.einsum("nij,nj->ni", f, c[other] - x[n[one]]) for f, c, (x, _) in zip(back, centres, (start, end))]
                swing = np.linalg.norm(turned[1] - turned[0], axis=(1, 2)) / np.sqrt(2)
                return np.linalg.norm(at[1] - at[0], axis=1) + swing * self._radius[other], turned[1], at[1]
            ways, turned, at = seen_from(a, b)
            step = 0.4 * np.maximum(np.minimum(self._thin[a], self._thin[b]), 0.2) / MM
            tries = np.clip(np.ceil(np.minimum(ways, seen_from(b, a)[0]) / step), 1, MAX_SAMPLES).astype(int)
            since = np.linalg.norm(at - self._seen_c[meet], axis=1) \
                + np.linalg.norm(turned - self._seen_r[meet], axis=(1, 2)) / np.sqrt(2) * self._radius[b]
            due = (since * MM > self._spare[meet]) | (tries > 1)
            out = [(self._pairs[k], int(c)) for k, c in zip(meet[due], tries[due])]
        ground = np.flatnonzero(low[self._ground, 2] <= 0) if len(self._ground) else ()
        return out + [(self._pairs[len(self._ia) + k], 1) for k in ground]

    # ------------------------------------------------------------------ stage 1: contacts for the solver
    def inject(self, d) -> None:
        """Add the crossings found by the last `advance` to MuJoCo's contacts. Call after mj_fwdPosition."""
        if not self.watching:
            return
        try:
            changed = self._open_filled(d)
            pose = d.xpos, d.xmat.reshape(-1, 3, 3)
            for p in self._active:
                changed |= self._add(d, p, pose)
        except Exception as e:
            self._give_up(e)
            return
        if changed:
            mj.mj_makeConstraint(self.m, d)
            mj.mj_projectConstraint(self.m, d)

    def _add(self, d, p: _Pair, pose) -> bool:
        m, (x, r) = self.m, pose
        _, depths, normals, points = self._measure(p, pose)
        i, j = int(self._body[p.a]), int(self._body[p.b]) if p.b >= 0 else 0
        g2, g1 = int(m.body_geomadr[i]), int(m.body_geomadr[j])
        margin = float(m.geom_margin[g1] + m.geom_margin[g2])
        added = False
        for depth, normal, point in zip(depths, normals, points):
            c = mj.MjContact()
            c.dist = (self._level(p) - depth) / MM
            c.pos[:] = x[i] + r[i] @ point / MM
            along = r[i] @ normal
            side = _unit(_cross(along, np.eye(3)[np.abs(along).argmin()]))
            c.frame[:] = np.concatenate([along, side, _cross(along, side)])
            c.includemargin = margin
            c.friction[:] = np.sqrt(m.geom_friction[g1] * m.geom_friction[g2])[[0, 0, 1, 2, 2]]
            c.solref[:] = m.geom_solref[g2]
            c.solreffriction[:] = 0
            c.solimp[:] = GUARD_IMPEDANCE, 0.999, 0.0005, 0.5, 2
            c.dim, c.exclude = 4, 0
            c.geom[:] = g1, g2
            c.geom1, c.geom2 = g1, g2
            c.flex[:], c.elem[:], c.vert[:] = -1, -1, -1
            added |= mj.mj_addContact(m, d, c) == 0
        return added

    def _open_filled(self, d) -> bool:
        """Leave out the contacts of collision shapes that overlap although the meshes are apart (a filled slot).

        From then on the pair collides by its triangles alone.
        """
        if not d.ncon:
            return False
        body = self.m.geom_bodyid[d.contact.geom]
        deep = np.flatnonzero(d.contact.dist < -4 * TOLERANCE[0] / MM)
        for k in deep:
            p = self._of_pair.get((int(body[k].min()), int(body[k].max())))
            if p is None or p.filled:
                continue
            if p.judged > 0:
                p.judged -= 1
                continue
            pose = d.xpos, d.xmat.reshape(-1, 3, 3)
            depth = self._measure(p, pose)[0]
            if -d.contact.dist[k] * MM < max(4 * p.tolerance, 0.1 * min(self._thin[p.a], self._thin[p.b])):
                continue
            p.judged = 50
            p.filled = depth <= p.tolerance and not self._nested(p, pose)
        closed = [key for key, p in self._of_pair.items() if p.filled]
        if not closed:
            return False
        code = body.min(axis=1).astype(np.int64) << 32 | body.max(axis=1)
        out = np.isin(code, [a << 32 | b for a, b in closed])
        d.contact.exclude[out] = 1
        d.contact.efc_address[out] = -1
        return bool(out.any())

    def _nested(self, p: _Pair, pose) -> bool:
        x, r = pose
        i, j = self._body[p.a], self._body[p.b]
        a, b = self._surface(p.a), self._surface(p.b)
        return b.encloses(r[j].T @ (r[i] @ a.triangles[0, 0] + (x[i] - x[j]) * MM)) \
            or a.encloses(r[i].T @ (r[j] @ b.triangles[0, 0] + (x[j] - x[i]) * MM))

    # ------------------------------------------------------------------ stage 2: stopping what goes too deep
    def advance(self, d, before, rigid) -> bool:
        """Correct the motion from coordinates `before` to those in `d`. Returns whether anything has to be recomputed.

        `rigid()` returns the Jacobian of the equality constraints that hold bodies together.
        """
        if not self.watching:
            return False
        try:
            return self._advance(d, before, rigid)
        except Exception as e:
            self._give_up(e)
            return True

    def _give_up(self, e) -> None:
        log.warning("The mesh collision check failed and is off until the simulation is rebuilt: %s", e, exc_info=True)
        self._failed, self._active = True, []
        self.problem = "The check of the visible meshes against each other failed, so only the collision shapes stop parts."

    def _advance(self, d, before, rigid) -> bool:
        m = self.m
        q, dq = before.copy(), np.zeros(m.nv)
        mj.mj_differentiatePos(m, dq, 1.0, before, d.qpos)
        if self._last is not None and np.array_equal(self._last[0], before):
            start = self._last[1]
        else:
            start = self._pose_at(q)
        end = d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy()
        rows, hits, stopped, tries = [], {}, np.zeros(m.nv, bool), 0
        had = {id(p) for p in self._active}
        while True:
            near = self._near(start, end)
            first, struck = 1.0, []
            for p, n in near:
                if p.allowed is None:
                    self._baseline(p, start)
                for k in range(1, n + 1):
                    if (k - 1) / n > first or not np.isfinite(p.allowed):
                        break
                    pose = end if k == n else self._pose_at(q, dq, k / n)
                    if self._measure(p, pose)[0] > p.allowed:
                        struck.append((p, (k - 1) / n, k / n))
                        first = min(first, k / n)
                        break
            if not struck:
                break
            tries += 1
            if tries > 12 + len(near):      # hopeless: everything that is still in trouble waits for the next step
                dq, end = np.zeros(m.nv), start
                stopped[:] = True
                break
            impacts = [(*self._impact(p, q, dq, lo, hi), p) for p, lo, hi in struck if lo <= first]
            when = min(x[0] for x in impacts)
            here = self._pose_at(q, dq, when)
            mj.mj_comPos(m, self._probe)
            rest = (1 - when) * dq
            freeze = np.zeros(m.nv, bool)
            for t, found, p in impacts:
                if t > when + 0.02:
                    continue
                hits[id(p)] = hits.get(id(p), 0) + 1
                j, moves = self._rows(d, p, found, here)
                useful = moves & (j @ rest < 0)
                if not useful.any():
                    # The parts come apart here, or the joints alone carry this direction. The depth only seems to grow,
                    # because another edge or face has become the nearest way out. The solver still pushes back to `base`.
                    p.allowed = max(p.allowed, found[0]) + 0.1 * p.tolerance
                elif hits[id(p)] <= 4:
                    rows += [(row, p) for row in j[useful]]
                    if t == 0:              # where the step starts is always acceptable
                        p.allowed = max(p.allowed, self._measure(p, start)[0] + 0.1 * p.tolerance)
                else:
                    freeze |= (self._mobility(d, j, rigid)[0] != 0).any(axis=0)
            q = self._probe.qpos.copy()
            if rows:
                rest = self._deflect(d, rigid, q, rest, np.array([row for row, _ in rows]),
                                     np.array([0.1 * p.tolerance / MM for _, p in rows]))
            stopped |= freeze
            rest[stopped] = 0
            start, dq = here, rest
            end = self._pose_at(q, dq, 1.0)

        self._active = []
        for p, _ in near:
            if not np.isfinite(p.allowed):
                if self._measure(p, end)[0] <= p.tolerance:
                    self._settle(p, p.tolerance)
                continue
            depth, depths, _, _ = self._measure(p, end)
            if len(depths):
                self._active.append(p)
            elif p.base > p.tolerance:
                self._settle(p, max(p.tolerance, min(p.base, max(depth, 0.0) + 0.5 * p.tolerance)))
            p.allowed = max(p.base, min(p.allowed, depth + 0.1 * p.tolerance))
        for p in self._pairs:
            p.streak = p.streak + 1 if id(p) in hits else 0
        if tries:
            self.corrections += 1
            mj.mj_integratePos(m, q, dq, 1.0)
            d.qpos[:] = q
            # The next solve turns the speed of an impact into friction and rebound. If it does not get rid of it, end it.
            stuck = [row for row, p in rows if p.streak > 2]
            if stuck:
                j = np.array(stuck)
                push, a = self._mobility(d, j, rigid)
                d.qvel[:] += push.T @ _solve(a, -(j @ d.qvel))
            d.qvel[stopped] = 0
        self._last = d.qpos.copy(), end
        return bool(tries) or had != {id(p) for p in self._active}

    def _impact(self, p: _Pair, q, dq, low: float, high: float):
        """(last moment at which the pair is still free, contacts just after it)."""
        found = self._measure(p, self._pose_at(q, dq, high))
        way = abs(found[0] - p.allowed)
        for _ in range(14):
            if way < 0.25 * p.tolerance:
                break
            middle = (low + high) / 2
            pose = self._pose_at(q, dq, middle)
            now = self._measure(p, pose)
            if now[0] > p.allowed:
                high, found = middle, now
            else:
                low = middle
            way = abs(found[0] - p.allowed)
        return low, found

    def _rows(self, d, p: _Pair, found, pose):
        """Jacobian of the distance at each contact, and which contacts the joints let open or close at all."""
        m, (x, r) = self.m, pose
        _, _, normals, points = found
        i, j = int(self._body[p.a]), int(self._body[p.b]) if p.b >= 0 else 0
        rows, bound = np.zeros((len(points), m.nv)), np.zeros(len(points))
        for k, (normal, point) in enumerate(zip(normals, points)):
            at, along = x[i] + r[i] @ point / MM, r[i] @ normal
            for body, sign in ((i, 1), (j, -1)):
                if m.body_weldid[body]:
                    jac = np.zeros((3, m.nv))
                    mj.mj_jac(m, self._probe, jac, None, at, body)
                    rows[k] += sign * along @ jac
                    arm = at - self._probe.xipos[body]
                    bound[k] += 1 / max(m.body_mass[body], 1e-15) + arm @ arm / max(m.body_inertia[body].min(), 1e-15)
        y = np.zeros_like(rows)
        if len(rows):
            mj.mj_solveM(m, d, y, rows)
        return rows, _dot(rows, y) > BLOCKED * bound

    def _deflect(self, d, rigid, q, move, j, out):
        """The motion closest to `move`, by mass, that takes every contact row `j` out by `out` and keeps to joint stops."""
        m = self.m
        scalar = np.flatnonzero((m.jnt_limited > 0) & (m.jnt_type >= int(mj.mjtJoint.mjJNT_SLIDE)))
        dof, at = m.jnt_dofadr[scalar], q[m.jnt_qposadr[scalar]]
        # What is outside already only has to get no worse
        low, high = np.minimum(m.jnt_range[scalar, 0] - at, 0), np.minimum(at - m.jnt_range[scalar, 1], 0)
        found = move
        for _ in range(4):
            push, a = self._mobility(d, j, rigid)
            found = move + push.T @ _solve(a, out - j @ move)
            over = [(k, 1, low[i]) for i, k in enumerate(dof) if found[k] < low[i] - 1e-7] \
                + [(k, -1, high[i]) for i, k in enumerate(dof) if -found[k] < high[i] - 1e-7]
            if not over:
                break
            stops = np.zeros((len(over), m.nv))
            for row, (k, sign, _) in zip(stops, over):
                row[k] = sign
            j, out = np.vstack([j, stops]), np.append(out, [x for _, _, x in over])
        return found

    def _mobility(self, d, j, rigid):
        """Motion that a unit impulse along each row causes, and its effect on all rows."""
        y = np.zeros_like(j)
        if len(j):
            mj.mj_solveM(self.m, d, y, j)
            e = rigid()
            if len(e):
                w = np.zeros_like(e)
                mj.mj_solveM(self.m, d, w, e)
                y = y - (j @ w.T) @ np.linalg.pinv(e @ w.T, rcond=1e-9, hermitian=True) @ w
        return y, j @ y.T


def _solve(a, b):
    """x >= 0 with a x >= b, and x = 0 wherever that is not tight."""
    x = np.zeros(len(b))
    size = np.maximum(np.diag(a), 1e-300)
    scale = max(float(np.abs(b).max(initial=0)), 1e-300)
    for _ in range(60):
        change = 0.0
        for i in range(len(b)):
            new = max(0.0, x[i] + (b[i] - a[i] @ x) / size[i])
            change = max(change, abs(new - x[i]) * size[i])
            x[i] = new
        if change < 1e-4 * scale:
            break
    return x
