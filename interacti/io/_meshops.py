"""Triangle soup clean-up: welding, consistent outward winding, splitting, mass properties. numpy only."""
from __future__ import annotations

import numpy as np


def triangle_dets(v, f):
    """Six times the signed volume of the tetrahedra (origin, a, b, c)."""
    return np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))


def areas(v, f):
    a = v[f[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - a, v[f[:, 2]] - a), axis=1)


def compact(v, f):
    """Drop unreferenced vertices."""
    used = np.zeros(len(v), bool)
    used[f] = True
    if used.all():
        return v, f
    index = np.cumsum(used) - 1
    return v[used], index[f]


def _unique_rows(rows):
    """(first index of each distinct row, inverse)"""
    order = np.lexsort(rows.T)
    s = rows[order]
    new = np.ones(len(s), bool)
    new[1:] = (s[1:] != s[:-1]).any(axis=1)
    inverse = np.empty(len(s), np.int64)
    inverse[order] = np.cumsum(new) - 1
    return order[new], inverse


def weld(v, f, relative=1e-6):
    """Merge duplicate vertices (within ``relative`` x overall size) and drop collapsed / repeated faces."""
    v, f = compact(v, f)
    if not len(f):
        return v, f
    lo, size = v.min(axis=0), float(np.ptp(v, axis=0).max())
    if size > 0:
        # Several shifted grids, so that points straddling a cell border in one of them meet in another
        for shift in (None, 0.317, 0.781, 0.113):
            keys = v + 0.0 if shift is None else np.floor((v - lo) / (size * relative) + shift).astype(np.int64)
            first, inverse = _unique_rows(keys)
            v, f = v[first], inverse[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    if len(f):  # the same triangle twice, starting at whichever corner
        start = f.argmin(axis=1)
        rolled = np.stack([f[np.arange(len(f)), (start + k) % 3] for k in range(3)], axis=1)
        f = f[np.sort(_unique_rows(rolled)[0])]
        thin = areas(v, f) <= 1e-14 * size * size
        if thin.any() and not is_closed(f):  # in a closed mesh they are harmless and keep it closed
            f = f[~thin]
    return compact(v, f)


def _directed_edges(f):
    return np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])


def is_closed(f) -> bool:
    """Every edge is used equally often in both directions, i.e. the enclosed volume is well defined."""
    if not len(f):
        return False
    e = _directed_edges(np.asarray(f, np.int64))
    n = int(e.max()) + 1
    return bool(np.array_equal(np.sort(e[:, 0] * n + e[:, 1]), np.sort(e[:, 1] * n + e[:, 0])))


def _neighbours(f, manifold_only=True):
    """Pairs of faces that share an edge, and whether they traverse it in the same direction (= inconsistent)."""
    e = _directed_edges(f)
    face = np.tile(np.arange(len(f)), 3)
    forward = e[:, 0] < e[:, 1]
    key = e.min(axis=1) * (int(f.max()) + 1) + e.max(axis=1)
    order = np.argsort(key, kind="stable")
    key, face, forward = key[order], face[order], forward[order]
    same = key[1:] == key[:-1]
    if manifold_only:
        before = np.r_[False, same[:-1]]
        after = np.r_[same[1:], False]
        same &= ~before & ~after
    i = np.flatnonzero(same)
    return face[i], face[i + 1], forward[i] == forward[i + 1]


def _label(n, a, b):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n)), directed=False)[1]


def _winding_number(point, v, f):
    a, b, c = v[f[:, 0]] - point, v[f[:, 1]] - point, v[f[:, 2]] - point
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    div = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", b, c) * la \
        + np.einsum("ij,ij->i", c, a) * lb
    return float(np.arctan2(det, div).sum() / (2 * np.pi))


def orient(v, f):
    """Make winding consistent and outward.

    Returns (faces, labels): labels number the separate solids; an internal cavity belongs to the solid around it.
    """
    f = np.array(f, np.int64)
    n = len(f)
    # 1. consistent within each surface: connected components of the "double cover" graph
    a, b, clash = _neighbours(f)
    labels = _label(n, a, b)
    if clash.any():
        cover = _label(2 * n, np.r_[a, a + n], np.r_[np.where(clash, b + n, b), np.where(clash, b, b + n)])
        first = np.full(labels.max() + 1, n)
        np.minimum.at(first, labels, np.arange(n))
        flip = cover[:n] != cover[first[labels]]
        flip &= cover[:n] != cover[n:]          # one-sided surfaces (Moebius) have no answer
        f[flip] = f[flip][:, ::-1]
    count = int(labels.max()) + 1
    if count > 1 and is_closed(f) and not _components_closed(f, labels, count):
        a, b, _ = _neighbours(f, manifold_only=False)
        labels = _label(n, a, b)
        count = int(labels.max()) + 1

    # 2. outward, by the sign of each surface's volume about its own middle
    center = np.zeros((count, 3))
    middle = v[f].mean(axis=1)
    size = np.bincount(labels, minlength=count)
    for k in range(3):
        center[:, k] = np.bincount(labels, middle[:, k], count) / size
    corners = v[f] - center[labels][:, None]
    dets = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2]))
    volume = np.bincount(labels, dets, count) / 6
    lo, hi = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    np.minimum.at(lo, labels, v[f].min(axis=1))
    np.maximum.at(hi, labels, v[f].max(axis=1))
    box = np.prod(hi - lo, axis=1)
    sign = np.where(volume < -1e-3 * box, -1, 1)    # nearly flat open sheets keep the file's winding

    # 3. a surface inside another one is judged relative to it, so cavities stay cavities
    owner = np.arange(count)
    if 1 < count <= 2000:
        order = np.argsort(-np.abs(volume))
        by_label = np.split(np.argsort(labels, kind="stable"), np.cumsum(size)[:-1])
        flipped = sign.copy()
        hollow = np.zeros(count, bool)
        budget = 5e7
        for rank, k in enumerate(order):
            bigger = order[:rank]
            inside = bigger[((lo[bigger] <= lo[k]) & (hi[bigger] >= hi[k])).all(axis=1)] if rank else bigger
            for j in inside[::-1]:                  # the tightest enclosure first
                budget -= size[j]
                if budget < 0:
                    break
                if abs(_winding_number(v[f[by_label[k][0]]].mean(axis=0), v, f[by_label[j]])) > 0.5:
                    outer = flipped[owner[j]]
                    if sign[k] * outer < 0 and not hollow[j]:
                        hollow[k], owner[k] = True, owner[j]
                        flipped[k] = outer
                    break
        sign = flipped
    flip = sign[labels] < 0
    f[flip] = f[flip][:, ::-1]
    return f, np.unique(owner[labels], return_inverse=True)[1]


def _components_closed(f, labels, count):
    e = _directed_edges(f)
    lab = np.tile(labels, 3).astype(np.int64)
    n = int(f.max()) + 1
    p, q = _unique_rows(np.stack([lab, e[:, 0], e[:, 1]], 1)), _unique_rows(np.stack([lab, e[:, 1], e[:, 0]], 1))
    x, y = np.stack([lab, e[:, 0] * n + e[:, 1]], 1)[p[0]], np.stack([lab, e[:, 1] * n + e[:, 0]], 1)[q[0]]
    return len(x) == len(y) and np.array_equal(x[np.lexsort(x.T)], y[np.lexsort(y.T)])


def hull_properties(v):
    """(volume, centroid) of the convex hull, or None if the points are flat."""
    from scipy.spatial import ConvexHull, QhullError
    size = float(np.ptp(v, axis=0).max()) if len(v) else 0.0
    if size <= 0:
        return None
    origin = v.mean(axis=0)
    p = (v - origin) / size
    try:
        hull = ConvexHull(p)
    except (QhullError, ValueError):
        return None
    t = p[hull.simplices]
    parts = np.abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])))
    if parts.sum() < 1e-9:
        return None
    centroid = (parts[:, None] * t.sum(axis=1) / 4).sum(axis=0) / parts.sum()
    return float(hull.volume) * size ** 3, centroid * size + origin


def volume_properties(v, f):
    """(volume, centroid, exact). Uses the convex hull when the surface is not closed; volume 0 when flat."""
    if is_closed(f):
        origin = v.mean(axis=0)
        p = v - origin
        d = triangle_dets(p, f)
        total = d.sum()
        size = float(np.ptp(v, axis=0).max())
        if total > 1e-9 * size ** 3:
            return float(total / 6), (d[:, None] * p[f].sum(axis=1) / 4).sum(axis=0) / total + origin, True
    hull = hull_properties(v)
    if hull:
        return hull[0], hull[1], False
    w = areas(v, f)
    if w.sum() > 0:
        return 0.0, (w[:, None] * v[f].mean(axis=1)).sum(axis=0) / w.sum(), False
    return 0.0, v.mean(axis=0), False


def simplify(v, f, target):
    """Quadric edge collapse to about ``target`` triangles."""
    import fast_simplification
    lo, size = v.min(axis=0), float(np.ptp(v, axis=0).max())
    p, t = fast_simplification.simplify(((v - lo) / size).astype(np.float32), f.astype(np.int64),
                                        target_count=int(target))[:2]
    p, t = np.asarray(p, float), np.asarray(t, np.int64)
    if not len(t) or not np.isfinite(p).all():
        return v, f
    return p * size + lo, t


def triangulate(points, polygons):
    """Triangles from polygons [(k,) index lists]; concave ones are ear-clipped. ``points`` is (N,3)."""
    groups: dict[int, list] = {}
    for p in polygons:
        if len(p) >= 3:
            groups.setdefault(len(p), []).append(p)
    out = []
    for k, polys in groups.items():
        polys = np.array(polys, np.int64)
        if polys.min() < 0 or polys.max() >= len(points):
            raise IndexError("a face refers to a vertex that does not exist")
        fan = np.stack([np.stack([polys[:, 0], polys[:, i], polys[:, i + 1]], 1) for i in range(1, k - 1)], 1)
        if k > 3:
            q = points[polys]
            edge = np.roll(q, -1, axis=1) - q
            turn = np.cross(edge, np.roll(edge, -1, axis=1))
            normal = np.cross(q - q[:, :1], np.roll(q, -1, axis=1) - q[:, :1]).sum(axis=1)
            concave = (np.einsum("ijk,ik->ij", turn, normal) < -1e-9 * (normal ** 2).sum(1)[:, None]).any(axis=1)
            if k <= 1000:
                for i in np.flatnonzero(concave):
                    clipped = _ear_clip(q[i], normal[i])
                    if clipped is not None:
                        fan[i] = polys[i][clipped]
        out.append(fan.reshape(-1, 3))
    return np.concatenate(out) if out else np.zeros((0, 3), np.int64)


def _ear_clip(q, normal):
    axis = int(np.abs(normal).argmax())
    p = np.delete(q, axis, axis=1)
    # orientation of the projected polygon
    x, y = p[:, 0], p[:, 1]
    sign = np.sign((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
    if sign == 0:
        return None
    left, triangles = list(range(len(p))), []

    def cross(o, a, b):
        return sign * ((a[0] - o[0]) * (b[..., 1] - o[1]) - (a[1] - o[1]) * (b[..., 0] - o[0]))

    while len(left) > 3:
        for i in range(len(left)):
            ia, ib, ic = left[i - 1], left[i], left[(i + 1) % len(left)]
            a, b, c = p[ia], p[ib], p[ic]
            if cross(a, b, c) <= 0:
                continue
            others = p[[j for j in left if j not in (ia, ib, ic)]]
            if ((cross(a, b, others) >= 0) & (cross(b, c, others) >= 0) & (cross(c, a, others) >= 0)).any():
                continue
            triangles.append((ia, ib, ic))
            left.pop(i)
            break
        else:
            return None
    triangles.append(tuple(left))
    return np.array(triangles)
