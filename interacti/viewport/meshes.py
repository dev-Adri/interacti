"""Render/pick data derived from triangle meshes: crease-split normals, feature edges, ray casting."""
from __future__ import annotations

import numpy as np

CREASE = np.cos(np.radians(35))
CHUNK = 64


def _merge(v, f):
    """Weld coincident vertices (STL files store three per triangle)."""
    size = float(np.ptp(v, axis=0).max()) if len(v) else 1.0
    q = np.round((v - v.min(axis=0)) / (max(size, 1e-12) * 1e-6)).astype(np.int64)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return v[first], inverse[f]


SCIPY_COMPONENTS_FROM = 4096


def _components(a, b, n):
    """Connected components of an undirected graph with n nodes.

    Small primitives use the lightweight pure-Python implementation so normal startup never imports
    scipy; large CAD meshes use scipy's C implementation to stay fast.
    """
    if n >= SCIPY_COMPONENTS_FROM:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        return connected_components(
            coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)

    parent = list(range(n))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for x, y in zip(a.tolist(), b.tolist(), strict=False):
        rx, ry = root(x), root(y)
        if rx != ry:
            parent[rx] = ry
    labels = {}
    out = np.empty(n, np.int32)
    next_label = 0
    for x in range(n):
        rx = root(x)
        label = labels.get(rx)
        if label is None:
            label = labels[rx] = next_label
            next_label += 1
        out[x] = label
    return next_label, out


def split_normals(vertices, faces):
    """Returns (positions, normals, indices, edges). Normals are smooth except across edges sharper
    than ~35 degrees; `edges` are the endpoints (E,2,3) of those sharp or open edges."""
    v, f = _merge(np.asarray(vertices, float), np.asarray(faces))
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    ok = area > 0
    f, n, a, b, c = f[ok], n[ok] / area[ok, None], a[ok], b[ok], c[ok]
    m = len(f)
    if not m:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros(0, np.uint32), np.zeros((0, 2, 3))

    # Half edges i = face*3 + k, going from corner k to corner k+1
    start, end = f.ravel(), np.roll(f, -1, axis=1).ravel()
    corner = np.arange(3 * m)
    following = (corner // 3) * 3 + (corner + 1) % 3
    lo, hi = np.minimum(start, end), np.maximum(start, end)
    key = lo.astype(np.int64) * len(v) + hi
    order = np.argsort(key, kind="stable")
    k = key[order]
    same = np.flatnonzero(k[1:] == k[:-1])
    e1, e2 = order[same], order[same + 1]
    smooth = np.einsum("ij,ij->i", n[e1 // 3], n[e2 // 3]) > CREASE
    # Join the face corners that meet at each end of a smooth edge
    s1, s2 = e1[smooth], e2[smooth]
    flipped = start[s1] == start[s2]        # inconsistent winding
    p2 = np.where(flipped, s2, following[s2])
    q2 = np.where(flipped, following[s2], s2)
    i, j = np.concatenate([s1, following[s1]]), np.concatenate([p2, q2])
    count, label = _components(i, j, 3 * m)

    def angle(p, q, r):
        x, y = q - p, r - p
        d = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        return np.arccos(np.clip(np.einsum("ij,ij->i", x, y) / np.maximum(d, 1e-30), -1, 1))
    w = np.column_stack([angle(a, b, c), angle(b, c, a), angle(c, a, b)]).ravel()
    fn = np.repeat(n, 3, axis=0)
    total = np.column_stack([np.bincount(label, w * fn[:, x], count) for x in range(3)])
    total /= np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None]
    # Sharp tips (cone apex) have no meaningful average: give those corners their own face normal
    bad = np.flatnonzero(np.einsum("ij,ij->i", total[label], fn) < 0.64)
    label[bad] = count + np.arange(len(bad))
    normals = np.vstack([total, fn[bad]])
    positions = np.zeros_like(normals)
    positions[label] = v[start]

    paired = np.zeros(3 * m, bool)
    paired[e1] = paired[e2] = True
    hard = np.concatenate([e1[~smooth], np.flatnonzero(~paired)])
    if len(hard) > max(600, m * 0.4):       # noisy scan: edges would only be clutter
        hard = hard[:0]
    edges = np.stack([v[start[hard]], v[end[hard]]], axis=1)
    return positions.astype(np.float32), normals.astype(np.float32), label.astype(np.uint32), edges.astype(np.float32)


class RayMesh:
    """Triangles grouped in spatially coherent chunks with boxes, for quick single-ray queries."""

    def __init__(self, vertices, faces):
        tri = np.asarray(vertices, float)[np.asarray(faces)]
        if len(tri) > CHUNK:
            c = tri.mean(axis=1)
            lo = c.min(axis=0)
            q = ((c - lo) / max(float(np.ptp(c, axis=0).max()), 1e-12) * 1023).astype(np.int64)
            code = np.zeros(len(q), np.int64)
            for bit in range(10):
                for ax in range(3):
                    code |= ((q[:, ax] >> bit) & 1) << (3 * bit + ax)
            tri = tri[np.argsort(code)]
        self.a, self.e1, self.e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        starts = np.arange(0, len(tri), CHUNK)
        if len(tri):
            self.lo = np.minimum.reduceat(tri.min(axis=1), starts)
            self.hi = np.maximum.reduceat(tri.max(axis=1), starts)

    def cast(self, o, d):
        """Nearest hit (t, unnormalised normal) for o + t*d with t > 0, or None. `d` may have any length."""
        if not len(self.a):
            return None
        safe = np.where(np.abs(d) < 1e-15, 1e-15, d)
        t0, t1 = (self.lo - o) / safe, (self.hi - o) / safe
        enter, leave = np.minimum(t0, t1).max(axis=1), np.maximum(t0, t1).min(axis=1)
        chunks = np.flatnonzero((leave >= np.maximum(enter, 0) - 1e-9))
        if not len(chunks):
            return None
        i = (chunks[:, None] * CHUNK + np.arange(CHUNK)).ravel()
        i = i[i < len(self.a)]
        a, e1, e2 = self.a[i], self.e1[i], self.e2[i]
        p = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, p)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1 / det
            s = o - a
            u = np.einsum("ij,ij->i", s, p) * inv
            q = np.cross(s, e1)
            v = q @ d * inv
            t = np.einsum("ij,ij->i", e2, q) * inv
            hit = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
        if not hit.any():
            return None
        k = np.flatnonzero(hit)[np.argmin(t[hit])]
        return float(t[k]), np.cross(e1[k], e2[k])


class MeshData:
    """CPU side of one mesh; the renderer keeps the matching GPU buffers."""

    def __init__(self, vertices, faces):
        self.source = vertices              # keeps the array alive so its id() stays unique
        self.positions, self.normals, self.indices, self.edges = split_normals(vertices, faces)
        lo, hi = (vertices.min(axis=0), vertices.max(axis=0)) if len(vertices) else (np.zeros(3), np.zeros(3))
        self.center, self.half = (lo + hi) / 2, (hi - lo) / 2
        self._faces = faces
        self._ray = None

    @property
    def rays(self) -> RayMesh:
        if self._ray is None:
            self._ray = RayMesh(self.source, self._faces)
        return self._ray


class MeshCache:
    """MeshData by shape parameters or asset."""

    def __init__(self):
        self.items: dict = {}

    def get(self, scene, body):
        from ..geometry import body_mesh
        if body.shape == "mesh":
            asset = scene.assets[body.asset]
            key = ("mesh", asset.id, id(asset.vertices), id(asset.faces))
        else:
            key = (body.shape, *sorted(body.size.items()))
        if key not in self.items:
            self.items[key] = MeshData(*body_mesh(scene, body))
        return key, self.items[key]

    def prune(self, used, keep=48) -> None:
        """Forget unused meshes once there are many (e.g. after dragging a size field)."""
        spare = [k for k in self.items if k not in used]
        for k in spare[:max(0, len(spare) - keep)]:
            del self.items[k]
