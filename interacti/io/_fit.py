"""Convex pieces that keep the holes, slots and hollows of a solid open. Used by _worker.py; no package imports.

CoACD samples its cutting planes and limits the *average* error, so it closes small holes. Here space is cut along
the walls of the mesh itself, and a piece is accepted only when its hull contains none of the "guards": points in the
empty space just in front of the surface. How far in front depends on the width of the gap there, so the accuracy
follows the size of each hole. Pieces that can be joined without covering a guard are merged again at the end.
"""
import time

import numpy as np
from scipy.spatial import ConvexHull, QhullError

MAX_PIECES = 128
#         gap share, size share: how far a piece may reach into a gap of known width / into open surroundings
LEVELS = ((0.02, 0.01), (0.04, 0.02), (0.08, 0.03))
CLOSED = 0.15               # a gap that loses more than this share of its width on one side counts as filled
MAX_GUARDS = 40_000
CANDIDATES = 14
EPS = 2e-5                  # of the size of the part: above the noise in the walls of exported meshes
RATED = 3000                # guards looked at when comparing cuts


class TooComplex(Exception):
    pass


class Solid:
    """The mesh (unit size), rays against it and samples of its surface with the width of the gap in front."""

    def __init__(self, v, f):
        from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonCore import mutable, vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
        t = v[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(n, axis=1)
        keep = area > 1e-14
        self.triangles, self.normals = t[keep], n[keep] / area[keep, None]
        points, cells, data = vtkPoints(), vtkCellArray(), vtkPolyData()
        points.SetData(numpy_to_vtk(self.triangles.reshape(-1, 3).copy(), deep=True))
        index = np.arange(3 * len(self.triangles), dtype=np.int64).reshape(-1, 3)
        cells.SetCells(len(index), numpy_to_vtkIdTypeArray(
            np.column_stack([np.full(len(index), 3), index]).astype(np.int64).ravel(), deep=True))
        data.SetPoints(points)
        data.SetPolys(cells)
        self.locator = vtkStaticCellLocator()
        self.locator.SetDataSet(data)
        self.locator.BuildLocator()
        self._data, self._mutable = data, mutable
        self._sample()

    def ray(self, start, direction, length=4.0):
        """(distance, triangle) of the first hit, or (inf, -1)."""
        s, cell = self._mutable(0.0), self._mutable(0)
        hit = self.locator.IntersectWithLine(start, start + direction * length, 0.0, s, [0.0] * 3, [0.0] * 3,
                                             self._mutable(0), cell)
        return (float(s) * length, int(cell)) if hit else (np.inf, -1)

    def inside(self, points):
        """Majority of three rays, so that one that grazes an edge does no harm."""
        directions = np.array([[0.5377, 0.6143, 0.5775], [-0.7071, 0.2391, 0.6654], [0.1931, -0.8412, -0.5051]])
        result = []
        for p in points:
            votes = 0
            for d in directions:
                _, k = self.ray(p, d)
                votes += k >= 0 and self.normals[k] @ d > 0
            result.append(votes >= 2)
        return np.array(result, bool)

    def _split(self, t, owner, limit):
        """Halve the longest edges until none is longer than limit (one per triangle)."""
        done_t, done_o = [], []
        for _ in range(24):
            edge = np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2)
            k = edge.argmax(axis=1)
            long = edge.max(axis=1) > limit[owner]
            done_t.append(t[~long])
            done_o.append(owner[~long])
            t, owner, k = t[long], owner[long], k[long]
            if not len(t):
                break
            if len(t) + sum(map(len, done_t)) > MAX_GUARDS:
                done_t.append(t)
                done_o.append(owner)
                break
            r = np.arange(len(t))
            a, b, c = t[r, k], t[r, (k + 1) % 3], t[r, (k + 2) % 3]
            m = (a + b) / 2
            t = np.concatenate([np.stack([a, m, c], 1), np.stack([m, b, c], 1)])
            owner = np.concatenate([owner, owner])
        return np.concatenate(done_t), np.concatenate(done_o)

    def _gaps(self, points, owner):
        normals = self.normals[owner]
        return np.array([self.ray(p + n * EPS, n)[0] for p, n in zip(points, normals)])

    def _sample(self):
        every = np.arange(len(self.triangles))
        coarse = np.full(len(every), 0.05)
        t, owner = self._split(self.triangles, every, coarse)
        gap = self._gaps(t.mean(axis=1), owner)
        narrow = np.full(len(every), np.inf)
        np.minimum.at(narrow, owner, gap)
        # small gaps need closer samples, or a hull could slip between them
        limit = np.clip(narrow / 3, 0.004, 0.05)
        if (limit < coarse).any():
            t, owner = self._split(self.triangles, every, limit)
            gap = self._gaps(t.mean(axis=1), owner)
        self.points, self.owner, self.gap = t.mean(axis=1), owner, gap

    def guards(self, gap_share, size_share):
        """(points in empty space, the triangles they stand on)"""
        reach = np.minimum(self.gap * gap_share, size_share)
        ok = reach > 3 * EPS                   # touching walls leave no space to protect
        return (self.points + self.normals[self.owner] * reach[:, None])[ok], self.owner[ok]


def hull_of(points):
    """Hull equations, or None for a point set without volume."""
    if len(points) < 4:
        return None
    try:
        h = ConvexHull(points)
    except (QhullError, ValueError):
        return None
    return h if h.volume > 1e-10 else None


def covered(points, equations, margin=2e-6):
    """Mask of the points inside a hull."""
    result = np.zeros(len(points), bool)
    lo = np.arange(len(points))
    for start in range(0, len(equations), 32):      # most points drop out early
        e = equations[start:start + 32]
        lo = lo[(points[lo] @ e[:, :3].T + e[:, 3] < -margin).all(axis=1)]
        if not len(lo):
            return result
    result[lo] = True
    return result


def clip(t, n, normal, offset):
    """Triangles on the side normal.x <= offset. Faces in the plane stay only if their solid is on that side."""
    d = t @ normal - offset
    d[np.abs(d) < EPS] = 0
    flat = (d == 0).all(axis=1)
    whole = (d <= 0).all(axis=1) & (~flat | (n @ normal > 0))
    cut = (d < 0).any(axis=1) & (d > 0).any(axis=1)
    out_t, out_n = [t[whole]], [n[whole]]
    if cut.any():
        t, n, d = t[cut], n[cut], d[cut]
        # rotate so that the first corner is alone on its side (a corner in the plane counts as outside)
        inner = d < 0
        single = np.where(inner.sum(axis=1) == 1, inner.argmax(axis=1), (~inner).argmax(axis=1))
        r = np.arange(len(t))[:, None]
        order = (single[:, None] + np.arange(3)) % 3
        t, d, inner = t[r, order], d[r, order], inner[r, order]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab = a + (b - a) * (d[:, 0] / (d[:, 0] - d[:, 1]))[:, None]
        ac = a + (c - a) * (d[:, 0] / (d[:, 0] - d[:, 2]))[:, None]
        one = inner[:, 0]
        out_t += [np.stack([a, ab, ac], 1)[one], np.stack([ab, b, c], 1)[~one], np.stack([ab, c, ac], 1)[~one]]
        out_n += [n[one], n[~one], n[~one]]
    return np.concatenate(out_t), np.concatenate(out_n)


class Piece:
    """The part of the solid inside a convex cell: its surface, plus the corners of the cell within the solid."""

    def __init__(self, solid, t, n, cell, guards):
        self.t, self.n, self.cell = t, n, cell
        points = t.reshape(-1, 3)
        if len(points):
            toward = cell.mean(axis=0) - cell
            # just inside the cell, where a corner on a wall is clearly on one side of it
            corners = cell[solid.inside(cell + toward * 1e-4)]
            points = np.unique(np.round(np.vstack([points, corners]), 9), axis=0)
        self.hull = hull_of(points)
        self.points = None if self.hull is None else points[self.hull.vertices]
        self.guards = guards            # indices of guards within the cell
        self.bad = guards[:0]

    def check(self, positions):
        if self.hull is not None:
            self.bad = self.guards[covered(positions[self.guards], self.hull.equations)]
        return self


def cut_cell(cell, normal, offset):
    d = cell @ normal - offset
    try:
        s = ConvexHull(cell).simplices
    except QhullError:
        return None
    e = np.unique(np.sort(np.concatenate([s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]]), axis=1), axis=0)
    a, b = d[e[:, 0]], d[e[:, 1]]
    x = a * b < 0
    crossing = cell[e[x, 0]] + (cell[e[x, 1]] - cell[e[x, 0]]) * (a[x] / (a[x] - b[x]))[:, None]
    sides = []
    for side in (d <= EPS, d >= -EPS):
        points = np.vstack([cell[side], crossing])
        h = hull_of(points)
        if h is None:
            return None
        sides.append(points[h.vertices])
    return sides


def candidates(solid, piece, positions, owners):
    """Planes that may part a piece: the walls whose guards are covered, which gives exact cuts; planes halfway across
    their gaps, to separate what faces each other (the ends of a slot); planes through the middle of the covered
    region, which divide a round end and always make progress."""
    owner = owners[piece.bad]
    n = solid.normals[owner]
    offset = np.einsum("ij,ij->i", n, solid.triangles[owner, 0])
    key = np.round(np.column_stack([n * 50, offset * 500]))
    _, first, count = np.unique(key, axis=0, return_index=True, return_counts=True)
    order = np.argsort(-count, kind="stable")
    if len(order) > CANDIDATES:         # the largest walls and an even choice of the others
        half = CANDIDATES // 2
        order = np.concatenate([order[:half], order[half:][np.linspace(0, len(order) - half - 1, half).astype(int)]])
    first = first[order]
    across = [i for i in first if np.isfinite(solid.gap[piece.bad[i]])][:CANDIDATES // 2]
    bad = positions[piece.bad]
    middle = bad.mean(axis=0)
    axes = [*np.eye(3), *np.linalg.svd((bad - middle).T @ (bad - middle))[2]]
    return [(n[i], offset[i]) for i in first] + [(n[i], offset[i] + solid.gap[piece.bad[i]] / 2) for i in across] \
        + [(a, a @ middle) for a in axes]


def rate(piece, normal, offset, positions):
    """(covered guards left after a cut, unevenness of the cut); ignores the corners of the cell, to be cheap."""
    left = 0
    bad = positions[piece.bad[::max(1, len(piece.bad) // RATED)]]
    share = len(piece.bad) / len(bad)
    where = bad @ normal - offset
    for sign in (1, -1):
        part, _ = clip(piece.t, piece.n, normal * sign, offset * sign)
        if len(part):
            h = hull_of(part.reshape(-1, 3))
            if h is not None:
                left += covered(bad[where * sign <= 0], h.equations).sum()
    return left * share, abs(np.sign(where).sum())


def divide(solid, positions, owners, deadline, tick):
    corner = solid.triangles.reshape(-1, 3)
    lo, hi = corner.min(axis=0) - 1e-3, corner.max(axis=0) + 1e-3
    cell = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    whole = Piece(solid, solid.triangles, solid.normals, cell, np.arange(len(positions))).check(positions)
    if whole.hull is None:
        return []
    todo, done, start = [whole], [], max(1, len(whole.bad))
    begun = time.monotonic()
    checkpoint = begun + (deadline - begun) / 3
    while todo:
        if time.monotonic() > deadline or len(todo) + len(done) > 4 * MAX_PIECES:
            raise TooComplex
        todo.sort(key=lambda p: len(p.bad))
        piece = todo.pop()
        if not len(piece.bad):
            done.append(piece)
            continue
        left = (len(piece.bad) + sum(len(p.bad) for p in todo)) / start
        if left > 0.5 and time.monotonic() > checkpoint:
            raise TooComplex            # an organic shape: it would not finish in time
        tick(1 - left)
        options = candidates(solid, piece, positions, owners)
        options = sorted(options, key=lambda o: rate(piece, *o, positions))
        for normal, offset in options:
            cells = cut_cell(piece.cell, normal, offset)
            if cells is None:
                continue
            where = positions[piece.guards] @ normal - offset
            for sign, cell in zip((1, -1), cells):
                t, n = clip(piece.t, piece.n, normal * sign, offset * sign)
                part = Piece(solid, t, n, cell, piece.guards[where * sign <= 0]).check(positions)
                if part.hull is not None:
                    todo.append(part)
            break
        else:
            raise TooComplex        # no wall left that divides it
    return [p.points for p in done]


def merge(pieces, positions, deadline):
    """Join pieces, smallest result first, while no guard gets covered and little empty space is added."""
    pieces = dict(enumerate(pieces))
    hulls = {k: ConvexHull(p) for k, p in pieces.items()}
    box = {k: (p.min(axis=0) - 1e-5, p.max(axis=0) + 1e-5) for k, p in pieces.items()}

    def join(a, b):
        if (box[a][0] > box[b][1]).any() or (box[b][0] > box[a][1]).any():
            return None
        points = np.vstack([pieces[a], pieces[b]])
        h = hull_of(points)
        if h is None or covered(positions, h.equations).any():
            return None
        return h.volume - hulls[a].volume - hulls[b].volume, h.volume, a, b, points[h.vertices], h
    keys = list(pieces)
    options = [o for i, a in enumerate(keys) for b in keys[i + 1:] if (o := join(a, b))]
    fresh = len(keys)
    while options and time.monotonic() < deadline:
        _, _, a, b, points, h = min(options, key=lambda o: o[:2])
        for k in (a, b):
            del pieces[k], hulls[k], box[k]
        options = [o for o in options if not {o[2], o[3]} & {a, b}]
        pieces[fresh], hulls[fresh], box[fresh] = points, h, (points.min(axis=0) - 1e-5, points.max(axis=0) + 1e-5)
        options += [o for k in pieces if k != fresh and (o := join(k, fresh))]
        fresh += 1
    return list(pieces.values())


def fit(v, f, seconds, tick=lambda x: None):
    """(point sets of the convex pieces or None when too complex, the Solid). v must have unit size."""
    solid = Solid(v, f)
    end = time.monotonic() + seconds
    for level, shares in enumerate(LEVELS):
        now = time.monotonic()
        deadline = now + (end - now) / (1 if level == len(LEVELS) - 1 else 2)       # the most to the best
        positions, owners = solid.guards(*shares)
        try:
            pieces = divide(solid, positions, owners, deadline, tick)
        except TooComplex:
            continue
        pieces = merge(pieces, positions, deadline)
        if len(pieces) <= MAX_PIECES:
            return pieces, solid
    return None, solid


def fills_gaps(solid, pieces):
    """Whether any hull reaches so far into a gap that a hole or hollow counts as closed."""
    positions, _ = solid.guards(CLOSED, 0.05)
    return any(covered(positions, ConvexHull(p).equations).any() for p in pieces)
