"""Constraint glyphs and other annotation geometry.

A `Batch` is static geometry (solid triangles, translucent triangles, thick lines) in which every vertex
names a *part*. Parts are matrices plus a style, recomputed each frame. Moving or tinting a glyph therefore
never touches its geometry.
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np

from .picking import segment_distance
from .theme import DISABLED, HIGHLIGHT, LIMIT

_revisions = itertools.count(1)
PI = np.pi


class Batch:
    def __init__(self, solid=None, sheer=None, lines=None, parts=0):
        self.solid = np.zeros((0, 11), np.float32) if solid is None else solid
        self.sheer = np.zeros((0, 11), np.float32) if sheer is None else sheer
        self.lines = np.zeros((0, 14), np.float32) if lines is None else lines
        self.parts = np.zeros((parts, 6, 4), np.float32)
        self.revision = next(_revisions)

    @property
    def empty(self) -> bool:
        return not (len(self.solid) or len(self.sheer) or len(self.lines))

    def place(self, i, matrix3, origin, *, alpha=1.0, tint=(0, 0, 0), mix=0.0, dash=0.0, scale_px=1.0, hidden=0.4):
        """Set one part: columns of matrix3 are the images of the local axes."""
        p = self.parts[i]
        p[:3, :3] = np.asarray(matrix3).T
        p[3] = (*origin, 1)
        p[4] = (*tint, mix)
        p[5] = (alpha, dash, scale_px, hidden)

    def repeated(self, n: int) -> "Batch":
        """The same geometry n times, each copy with its own parts."""
        k = max(len(self.parts), 1)

        def copy(a):
            out = np.tile(a, (n, 1))
            out[:, -1] += np.repeat(np.arange(n) * k, len(a))
            return out
        return Batch(copy(self.solid), copy(self.sheer), copy(self.lines), n * k)


def _soup(vertices, faces):
    """Flat triangle lists and per-corner normals for a small primitive."""
    v = np.asarray(vertices, float)
    f = np.asarray(faces, int)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    length = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(length, 1e-30)[:, None]
    return v[f].reshape(-1, 3), np.repeat(fn, 3, axis=0)


def _icosphere(levels=2):
    phi = (1 + np.sqrt(5)) / 2
    v = np.array([[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
                  [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
                  [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
                  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
                  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], int)
    for _ in range(levels):
        mid = {}
        out = []
        for a, b, c in f:
            for i, j in ((a, b), (b, c), (c, a)):
                key = (min(i, j), max(i, j))
                if key not in mid:
                    m = (v[i] + v[j]) / 2
                    mid[key] = len(v)
                    v = np.vstack([v, m / np.linalg.norm(m)])
            ab, bc, ca = mid[(min(a, b), max(a, b))], mid[(min(b, c), max(b, c))], mid[(min(c, a), max(c, a))]
            out += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = np.array(out, int)
    return v, f


def _cylinder(sections=24, cone=False):
    t = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    ring = np.column_stack([np.cos(t), np.sin(t), np.zeros(sections)])
    if cone:
        v = np.vstack([[0, 0, 0], ring, [0, 0, 1]])
        positions, normals = [], []
        for i in range(sections):
            j = (i + 1) % sections
            a, b, tip = v[1 + i], v[1 + j], v[sections + 1]
            fn = np.cross(b - a, tip - a)
            fn /= max(np.linalg.norm(fn), 1e-30)
            na, nb = np.array([a[0], a[1], fn[2]]), np.array([b[0], b[1], fn[2]])
            na[:2] /= max(np.linalg.norm(na[:2]), 1e-30)
            nb[:2] /= max(np.linalg.norm(nb[:2]), 1e-30)
            positions += [a, b, tip]
            normals += [na, nb, fn]
        for i in range(sections):
            j = (i + 1) % sections
            positions += [v[0], v[1 + j], v[1 + i]]
            normals += [[0, 0, -1]] * 3
        return np.asarray(positions, float), np.asarray(normals, float)
    v = np.vstack([ring - [0, 0, 1], ring + [0, 0, 1], [[0, 0, -1], [0, 0, 1]]])
    bottom_c, top_c = 2 * sections, 2 * sections + 1
    positions, normals = [], []
    for i in range(sections):
        j = (i + 1) % sections
        a, b = v[i], v[j]
        c, d = v[sections + j], v[sections + i]
        na, nb = np.array([a[0], a[1], 0.0]), np.array([b[0], b[1], 0.0])
        na /= np.linalg.norm(na)
        nb /= np.linalg.norm(nb)
        positions += [a, b, c, a, c, d]
        normals += [na, nb, nb, na, nb, na]
        positions += [v[bottom_c], v[j], v[i]]
        normals += [[0, 0, -1]] * 3
        positions += [v[top_c], v[sections + i], v[sections + j]]
        normals += [[0, 0, 1]] * 3
    return np.asarray(positions, float), np.asarray(normals, float)


@lru_cache(maxsize=None)
def _unit(kind: str):
    """Flat (positions, normals) triangle lists, generated without heavy mesh imports."""
    if kind == "box":
        v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                      [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
        f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                      [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3],
                      [3, 7, 6], [3, 6, 2], [0, 1, 5], [0, 5, 4]], int)
        return _soup(v, f)
    if kind == "sphere":
        v, f = _icosphere(2)
        return v[f].reshape(-1, 3), v[f].reshape(-1, 3)
    return _cylinder(24, cone=kind != "cylinder")


def arc(radius, a0, a1, plane="xy", steps=None):
    """Points of an arc. plane xy turns about +Z from X; xz about +Y from X (so towards -Z)."""
    n = steps or max(2, int(np.ceil(abs(a1 - a0) / 0.13)) + 1)
    t = np.linspace(a0, a1, n)
    c, s, o = np.cos(t) * radius, np.sin(t) * radius, np.zeros(n)
    return np.column_stack([c, s, o] if plane == "xy" else [c, o, -s])


class Builder:
    def __init__(self):
        self._solid, self._sheer, self._lines = [], [], []
        self.count = 0
        self.discs: list = []       # pick targets: (part, centre, radius) in part coordinates

    def part(self) -> int:
        self.count += 1
        return self.count - 1

    def triangles(self, v, n, color, part, alpha=1.0, sheer=False):
        v = np.asarray(v, float).reshape(-1, 3)
        rows = np.empty((len(v), 11), np.float32)
        rows[:, :3], rows[:, 3:6] = v, (0 if n is None else n)
        rows[:, 6:10], rows[:, 10] = (*color, alpha), part
        (self._sheer if sheer else self._solid).append(rows)

    def shape(self, kind, center, size, color, part, axis="z", alpha=1.0, sheer=False):
        v, n = _unit(kind)
        v = v * size
        n = n / np.asarray(size, float)
        n = n / np.linalg.norm(n, axis=1)[:, None]
        roll = {"z": [0, 1, 2], "x": [2, 0, 1], "y": [1, 2, 0]}[axis]
        self.triangles(v[:, roll] + center, n[:, roll], color, part, alpha, sheer)

    def line(self, points, width, color, part, alpha=1.0, closed=False):
        p = np.asarray(points, float)
        if closed:
            p = np.vstack([p, p[:1]])
        u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        rows = np.empty((len(p) - 1, 14), np.float32)
        rows[:, :3], rows[:, 3:6], rows[:, 6] = p[:-1], p[1:], width
        rows[:, 7], rows[:, 8] = u[:-1], u[1:]
        rows[:, 9:13], rows[:, 13] = (*color, alpha), part
        self._lines.append(rows)

    def fan(self, r0, r1, a0, a1, color, part, alpha, plane="xy"):
        inner, outer = arc(r0, a0, a1, plane), arc(r1, a0, a1, plane)
        quads = np.stack([inner[:-1], outer[:-1], outer[1:], inner[:-1], outer[1:], inner[1:]], axis=1)
        self.triangles(quads, None, color, part, alpha, sheer=True)

    def polygon(self, points, color, part, alpha=1.0, sheer=False):
        """Convex, counter-clockwise, unlit."""
        p = np.asarray(points, float)
        k = np.arange(1, len(p) - 1)
        self.triangles(np.stack([np.repeat(p[:1], len(k), 0), p[k], p[k + 1]], axis=1), None, color, part, alpha, sheer)

    def build(self) -> Batch:
        join = [np.concatenate(x) if x else None for x in (self._solid, self._sheer, self._lines)]
        return Batch(*join, parts=self.count)


# -- constraint glyphs -------------------------------------------------------
# Part roles, resolved each frame by ConstraintLayer.place:
#   A, B   the two joint frames at glyph scale          TURN  A rotated by the first angle about Z
#   LOW, HIGH  A shifted to the slider limits           RAIL  A, with z spanning lower..upper
#   LINK   z spans anchor A to anchor B, xy at glyph scale; GAP the same but only shown when anchors separate
#   FACE   at A, facing the camera
def _limit_arc(b, part, color, lo, hi, limited, show, detail, radius=1.0, plane="xy"):
    if limited and show:
        lo, hi = max(lo, -PI * 1.999), min(hi, PI * 1.999)
        b.line(arc(radius, 0, 2 * PI, plane), 1.0, color, part, 0.28)
        b.fan(0.0, radius, lo, hi, color, part, 0.26 if detail else 0.20, plane)
        b.line(arc(radius, lo, hi, plane), 2.6 if detail else 2.0, color, part)
        for a in (lo, hi):
            ends = arc(1, a, a, plane, 1)[0]
            b.line([ends * 0.12, ends * radius * 1.12], 2.0 if detail else 1.4, color, part)
        if detail and hi - lo < 2 * PI:
            for a in np.arange(np.ceil(lo / (PI / 12)), np.floor(hi / (PI / 12)) + 1) * PI / 12:
                e = arc(1, a, a, plane, 1)[0]
                b.line([e * radius * 0.92, e * radius], 1.0, color, part, 0.8)
    else:
        b.line(arc(radius, 0, 2 * PI, plane), 2.2 if detail else 1.8, color, part, 0.95)


def _needle(b, part, radius, detail):
    white = (1.0, 1.0, 1.0)
    b.line([[0, 0, 0], [radius * 0.92, 0, 0]], 2.6 if detail else 1.8, white, part)
    if detail:
        b.shape("cone", [radius * 0.80, 0, 0], [0.075, 0.075, 0.22], white, part, axis="x")


def constraint_glyph(c, color, detail: bool, show_limits: bool):
    """Returns (Builder, [role per part], [(part, local point, text)] limit captions)."""
    b, roles, captions = Builder(), [], []

    def part(role):
        roles.append(role)
        return b.part()

    def deg(a):
        return f"{np.degrees(a):.0f}°"

    dark = tuple(np.array(color) * 0.72)
    if c.type == "hinge":
        a, n = part("A"), part("B*")
        b.line([[0, 0, -1.35], [0, 0, 1.35]], 2.2 if detail else 1.6, color, a)
        b.shape("cylinder", [0, 0, 0], [0.15, 0.15, 0.42], color, a)
        for z in (-1.35, 1.35):
            b.shape("sphere", [0, 0, z], [0.09] * 3, color, a)
        _limit_arc(b, a, color, c.lower, c.upper, c.limited, show_limits, detail)
        _needle(b, n, 1.0, detail)
        b.discs.append((a, (0, 0, 0), 0.35))
        if detail and c.limited and show_limits:
            captions += [(a, arc(1.3, x, x, steps=1)[0], deg(x)) for x in (c.lower, c.upper)]
    elif c.type == "slider":
        a, car = part("A"), part("B")
        if c.limited and show_limits:
            rail, lo, hi = part("RAIL"), part("LOW"), part("HIGH")
            b.line([[0, 0, 0], [0, 0, 1]], 4.5 if detail else 3.0, dark, rail, 0.95)
            for p in (lo, hi):
                b.shape("box", [0, 0, 0], [0.30, 0.30, 0.045] if detail else [0.40, 0.40, 0.07], color, p)
                b.discs.append((p, (0, 0, 0), 0.3))
        b.line([[0, 0, -1.6], [0, 0, 1.6]], 1.6, color, a, 0.9)
        for z in (-1, 1):
            v, n = _unit("cone")
            flip = np.array([1, z, z])          # rotate about X so winding stays outward
            b.triangles(v * [0.13, 0.13, 0.36] * flip + [0, 0, 1.45 * z], n * flip, color, a)
        b.shape("box", [0, 0, 0], [0.17, 0.17, 0.24] if detail else [0.26, 0.26, 0.34], (1, 1, 1) if detail else color, car)
        b.discs.append((car, (0, 0, 0), 0.4))
    elif c.type == "ball":
        a, n = part("A"), part("B*")
        b.shape("sphere", [0, 0, 0], [0.34] * 3, color, a)
        if c.limited and show_limits:
            h = min(max(c.upper, 0.01), PI)
            t = np.linspace(0, 2 * PI, 49)
            rim = np.column_stack([np.sin(h) * np.cos(t), np.sin(h) * np.sin(t), np.full(49, np.cos(h))]) * 1.35
            fan = np.stack([np.zeros((48, 3)), rim[:-1], rim[1:]], axis=1)
            b.triangles(fan, None, color, a, 0.20 if detail else 0.13, sheer=True)
            b.line(rim, 2.4 if detail else 1.7, color, a)
            for k in range(0, 48, 12 if detail else 24):
                b.line([rim[k] * 0.25, rim[k]], 1.2, color, a, 0.7)
            if detail:
                captions.append((a, rim[0] * 1.15, deg(c.upper)))
        else:
            for ring in (arc(0.72, 0, 2 * PI), arc(0.72, 0, 2 * PI, "xz"), arc(0.72, 0, 2 * PI)[:, [2, 0, 1]]):
                b.line(ring, 1.8 if detail else 1.3, color, a, 0.85)
        b.line([[0, 0, 0.3], [0, 0, 1.2]], 2.6 if detail else 1.8, (1, 1, 1), n)
        if detail:
            b.shape("sphere", [0, 0, 1.2], [0.09] * 3, (1, 1, 1), n)
        b.discs.append((a, (0, 0, 0), 0.5))
    elif c.type == "universal":
        a, turn, n = part("A"), part("TURN"), part("B*")
        _limit_arc(b, a, color, c.lower, c.upper, c.limited, show_limits, detail)
        second = tuple(np.array(color) * 0.55 + 0.45)
        _limit_arc(b, turn, second, c.lower2, c.upper2, c.limited2, show_limits, detail, 0.78, "xz")
        b.shape("cylinder", [0, 0, 0], [0.10, 0.10, 0.62], color, a)
        b.shape("cylinder", [0, 0, 0], [0.10, 0.10, 0.62], second, turn, axis="y")
        b.shape("sphere", [0, 0, 0], [0.17] * 3, color, a)
        _needle(b, n, 1.0, detail)
        b.discs.append((a, (0, 0, 0), 0.4))
        if detail and show_limits:
            if c.limited:
                captions += [(a, arc(1.3, x, x, steps=1)[0], deg(x)) for x in (c.lower, c.upper)]
            if c.limited2:
                captions += [(turn, arc(1.08, x, x, "xz", 1)[0], deg(x)) for x in (c.lower2, c.upper2)]
    elif c.type == "fixed":         # padlock badge facing the viewer
        f = part("FACE")
        t = np.linspace(0, 2 * PI, 33)[:-1]
        b.polygon(np.column_stack([np.cos(t), np.sin(t), 0 * t]) * 0.62, (0.09, 0.11, 0.14), f, 0.9)
        b.line(np.column_stack([np.cos(t), np.sin(t), 0 * t]) * 0.62, 2.2 if detail else 1.6, color, f, closed=True)
        b.polygon([[-0.27, -0.30, 0.02], [0.27, -0.30, 0.02], [0.27, 0.06, 0.02], [-0.27, 0.06, 0.02]], color, f)
        t = np.linspace(0, PI, 13)
        shackle = np.column_stack([np.cos(t) * 0.17, np.sin(t) * 0.17 + 0.17, 0 * t + 0.02])
        b.line(np.vstack([[0.17, 0.05, 0.02], shackle, [-0.17, 0.05, 0.02]]), 2.6 if detail else 1.5, color, f)
        b.discs.append((f, (0, 0, 0), 0.62))
    elif c.type == "spring":
        link, a, e = part("LINK"), part("A"), part("B")
        turns, r = 9, 0.30
        t = np.linspace(0, 1, turns * 18 + 1)
        coil = np.column_stack([np.cos(t * turns * 2 * PI) * r, np.sin(t * turns * 2 * PI) * r, 0.12 + 0.76 * t])
        coil = np.vstack([[0, 0, 0], [0, 0, 0.10], coil, [0, 0, 0.90], [0, 0, 1]])
        b.line(coil, 2.8 if detail else 2.2, color, link)
        for p in (a, e):
            b.shape("sphere", [0, 0, 0], [0.10 if detail else 0.15] * 3, color, p)
            b.discs.append((p, (0, 0, 0), 0.25))
    else:                           # distance
        link, a, e = part("LINK"), part("A"), part("B")
        rod = abs(c.upper - c.lower) < 1e-9
        if rod:
            b.line([[0, 0, 0], [0, 0, 1]], 4.4 if detail else 3.4, color, link)
        else:
            roles[link] = "ROPE"
            b.line([[0, 0, 0], [0, 0, 1]], 2.6 if detail else 2.0, color, link)
        for p in (a, e):
            b.shape("sphere", [0, 0, 0], [0.10 if detail else 0.17] * 3, color, p)
            b.discs.append((p, (0, 0, 0), 0.25))
    if c.type in ("hinge", "ball", "universal", "fixed"):
        g = part("GAP")
        b.line([[0, 0, 0], [0, 0, 1]], 2.0, LIMIT, g)
    return b, roles, captions


def quats_to_mats(q) -> np.ndarray:
    q = np.asarray(q, float).reshape(-1, 4)
    w, x, y, z = (q / np.maximum(np.linalg.norm(q, axis=1), 1e-12)[:, None]).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


def perpendicular(d) -> np.ndarray:
    """3x3 with columns (u, v, d) where u, v are unit and perpendicular to d."""
    n = np.linalg.norm(d)
    z = d / n if n > 1e-12 else np.array([0.0, 0, 1])
    u = np.cross([0, 0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0, 0], z)
    u /= np.linalg.norm(u)
    return np.column_stack([u, np.cross(z, u), d])


ANGULAR = ("hinge", "universal", "ball")
FLIP = np.diag([1.0, -1.0, -1.0])       # half a turn about X, as used when swapping joint sides
DRAFT = "__draft__"


class ConstraintLayer:
    """All visible constraint glyphs in one batch, with values, picking and label anchors."""

    def __init__(self):
        self.batch = Batch()
        self.items: list = []           # constraints, in batch order
        self.captions: list = []        # (item index, part, local point, text)
        self.selected = np.zeros(0, bool)
        self.handles: list = []         # direct-editing handles for selected limited constraints
        self.show_limits = False
        self._memo: dict = {}

    def build(self, constraints, bodies, selected, theme, show_limits, draft_ids=()) -> None:
        self.items = items = list(constraints)
        self.show_limits = bool(show_limits)
        self.handles = []
        n = len(items)
        self.index = {c.id: i for i, c in enumerate(items)}
        self.selected = np.array([c.id in selected or c.id in draft_ids for c in items], bool)
        solid, sheer, lines, self.captions = [], [], [], []
        self.roles, owner, self.discs, base = [], [], [], 0
        memo = {}
        for i, c in enumerate(items):
            detail = bool(self.selected[i])
            key = (c.type, c.limited, c.lower, c.upper, c.limited2, c.lower2, c.upper2, detail, show_limits, theme.name)
            built = self._memo.get(key)
            if built is None:
                b, roles, captions = constraint_glyph(c, theme.types[c.type], detail, show_limits)
                built = (b.build(), roles, captions, b.discs)
            memo[key] = built
            batch, roles, captions, discs = built
            for out, a in ((solid, batch.solid), (sheer, batch.sheer), (lines, batch.lines)):
                if len(a):
                    a = a.copy()
                    a[:, -1] += base
                    out.append(a)
            self.roles += roles
            owner += [i] * len(roles)
            self.captions += [(i, base + p, np.asarray(q, float), text) for p, q, text in captions]
            self.discs += [(i, base + p, q, r) for p, q, r in discs]
            base += len(roles)
        self._memo = memo
        self.batch = Batch(*(np.concatenate(x) if x else None for x in (solid, sheer, lines)), parts=base)
        self.owner = np.array(owner, int)
        self.line_part = self.batch.lines[:, 13].astype(int)
        # A translucent selected fan must not swallow clicks, so only lines and discs are pickable
        self.disc_part = np.array([d[1] for d in self.discs], int)
        self.disc_owner = np.array([d[0] for d in self.discs], int)
        self.disc_at = np.array([d[2] for d in self.discs], float).reshape(-1, 3)
        self.disc_r = np.array([d[3] for d in self.discs], float)
        if not n:
            return
        self.ia = np.array([bodies.row(c.body_a) for c in items])
        self.ib = np.array([bodies.row(c.body_b) for c in items])
        self.pa, self.pb = np.array([c.pos_a for c in items], float), np.array([c.pos_b for c in items], float)
        self.ra, self.rb = quats_to_mats([c.rot_a for c in items]), quats_to_mats([c.rot_b for c in items])
        self.enabled = np.array([c.enabled for c in items], bool)
        # Proportional to the smaller connected body
        size = np.append(np.median(bodies.halves * 2, axis=1) if len(bodies.ids) else [], np.inf)
        world = np.minimum(size[self.ia], size[self.ib])
        self.world_size = np.where(np.isfinite(world), world, 0.1) * 0.62
        self.values, self.values2 = np.zeros(n), np.zeros(n)

    def place(self, camera, bodies, given, hovered, dpr=1.0) -> None:
        """Recompute values and part matrices for the current poses and camera."""
        n = len(self.items)
        if not n:
            return
        rot = np.concatenate([bodies.rotations, np.eye(3)[None]])
        pos = np.concatenate([bodies.positions, np.zeros((1, 3))])
        RA, RB = rot[self.ia] @ self.ra, rot[self.ib] @ self.rb
        PA = pos[self.ia] + np.einsum("nij,nj->ni", rot[self.ia], self.pa)
        PB = pos[self.ib] + np.einsum("nij,nj->ni", rot[self.ib], self.pb)
        # A slider with a movable A and a static (or world) B is drawn from B's fixed side, using the
        # same reversed frames as swapping the sides: the coordinate, limits and signs stay unchanged.
        dynamic = np.append(bodies.dynamic, False)
        seen = np.array([c.type == "slider" and dynamic[self.ia[i]] and not dynamic[self.ib[i]]
                         for i, c in enumerate(self.items)], bool)
        if seen.any():
            RA, RB, PA, PB = RA.copy(), RB.copy(), PA.copy(), PB.copy()
            a_mat, b_mat, a_pos, b_pos = RA[seen].copy(), RB[seen].copy(), PA[seen].copy(), PB[seen].copy()
            RA[seen], RB[seen] = b_mat @ FLIP, a_mat @ FLIP
            PA[seen], PB[seen] = b_pos, a_pos
        gap = PB - PA
        length = np.linalg.norm(gap, axis=1)
        rel = np.einsum("nji,njk->nik", RA, RB)
        crowd = n > 8
        wpp = camera.world_per_pixel(PA)
        small = np.clip(self.world_size, 12 * wpp, (24 if crowd else 42) * wpp)
        large = np.clip(self.world_size * 1.7, 48 * wpp, 92 * wpp)
        large[[c.type == "fixed" for c in self.items]] *= 0.55
        S = np.where(self.selected, large, small)
        self.origin, self.scale, self.end = PA, S, PB
        self.at_limit = np.zeros(n, bool)
        self.violated = np.zeros(n, bool)
        for i, c in enumerate(self.items):
            r, v2 = rel[i], 0.0
            if c.type == "hinge":
                v = np.arctan2(r[1, 0], r[0, 0])
            elif c.type == "slider":
                v = float(RA[i, :, 2] @ gap[i])
            elif c.type == "ball":
                v = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
            elif c.type == "universal":
                v, v2 = np.arctan2(-r[0, 1], r[1, 1]), np.arctan2(-r[2, 0], r[2, 2])
            else:
                v = length[i]
            if c.id in given:
                g = given[c.id]
                v, v2 = g[0], (g[1] if len(g) > 1 and g[1] is not None else v2)
            self.values[i], self.values2[i] = v, v2
            checks = []
            if c.type == "distance":
                checks.append((v, c.lower, c.upper))
            elif c.limited and c.type == "ball":
                checks.append((v, -np.inf, c.upper))
            elif c.limited and c.type in ("hinge", "slider", "universal"):
                checks.append((v, c.lower, c.upper))
            if c.type == "universal" and c.limited2:
                checks.append((v2, c.lower2, c.upper2))
            for x, lo, hi in checks:
                eps = 0.009 if c.type in ANGULAR else max(1e-5, 0.01 * (hi - lo))
                slack = 0.05 if c.type in ANGULAR else max(2e-4, 0.03 * (abs(hi) if c.type == "distance" else hi - lo))
                self.at_limit[i] |= hi > lo and (x <= lo + eps or x >= hi - eps) and not (c.type == "distance" and x < hi / 2)
                self.violated[i] |= x < lo - slack or x > hi + slack

        self.handles = []
        if self.show_limits:
            for i, c in enumerate(self.items):
                if not (self.selected[i] and self.enabled[i]):
                    continue
                o, rmat, size = PA[i], RA[i], float(S[i])
                if c.type == "hinge" and c.limited:
                    self._add_angular_handles(c, 0, o, rmat[:, 0], rmat[:, 1], rmat[:, 2],
                                              1.0, c.lower, c.upper, size)
                elif c.type == "universal":
                    if c.limited:
                        self._add_angular_handles(c, 0, o, rmat[:, 0], rmat[:, 1], rmat[:, 2],
                                                  1.0, c.lower, c.upper, size)
                    if c.limited2:
                        cv, sv = np.cos(self.values[i]), np.sin(self.values[i])
                        rz = np.array([[cv, -sv, 0], [sv, cv, 0], [0, 0, 1]])
                        turn = rmat @ rz
                        self._add_angular_handles(c, 1, o, turn[:, 0], -turn[:, 2], turn[:, 1],
                                                  0.78, c.lower2, c.upper2, size)
                elif c.type == "slider" and c.limited:
                    ax = rmat[:, 2]
                    lo_w = o + ax * c.lower
                    hi_w = o + ax * c.upper
                    for which, value, world in (("lo", c.lower, lo_w), ("hi", c.upper, hi_w)):
                        self.handles.append(dict(cid=c.id, axis=0, kind="slider_end", which=which,
                                                 world=np.asarray(world, float), origin=o, axis_vec=ax,
                                                 lo=c.lower, hi=c.upper, value=value))
                    self.handles.append(dict(cid=c.id, axis=0, kind="rail", which=None, origin=o, axis_vec=ax,
                                             world=(lo_w + hi_w) / 2, points=np.array([lo_w, hi_w]),
                                             lo=c.lower, hi=c.upper))
                elif c.type == "ball" and c.limited:
                    ax = rmat[:, 2]
                    h = float(np.clip(c.upper, 0.0, PI))
                    t = np.linspace(0, 2 * PI, 49)
                    rim = np.column_stack([np.sin(h) * np.cos(t), np.sin(h) * np.sin(t),
                                           np.full_like(t, np.cos(h))])
                    rim_w = o + (rim @ rmat.T) * (1.35 * size)
                    knob = o + rmat @ np.array([np.sin(h), 0.0, np.cos(h)]) * (1.35 * size)
                    self.handles.append(dict(cid=c.id, axis=0, kind="ball", which=None, world=knob,
                                             points=rim_w, origin=o, axis_vec=ax, radial=rmat[:, 0],
                                             value=c.upper, scale=1.35 * size))

        parts = self.batch.parts
        for k, role in enumerate(self.roles):
            i = self.owner[k]
            c, s, selected = self.items[i], S[i], self.selected[i]
            needle = role == "B*"
            m, o, px, dash, alpha = RA[i] * s, PA[i], s / wpp[i], not self.enabled[i], 1.0
            if needle:
                m = RB[i] * s           # drawn at anchor A so it always sweeps over the fan
            elif role == "B":
                m, o = RB[i] * s, PB[i]
                if c.type == "slider":
                    o = PA[i] + RA[i, :, 2] * (RA[i, :, 2] @ gap[i])
            elif role == "TURN":
                cv, sv = np.cos(self.values[i]), np.sin(self.values[i])
                m = RA[i] @ np.array([[cv, -sv, 0], [sv, cv, 0], [0, 0, 1]]) * s
            elif role in ("LOW", "HIGH"):
                o = PA[i] + RA[i, :, 2] * (c.lower if role == "LOW" else c.upper)
            elif role == "RAIL":
                m = m.copy()
                m[:, 2] = RA[i, :, 2] * (c.upper - c.lower)
                o = PA[i] + RA[i, :, 2] * c.lower
                px = (c.upper - c.lower) / wpp[i]
            elif role in ("LINK", "ROPE", "GAP"):
                m = perpendicular(gap[i])
                m[:, :2] *= s
                px = length[i] / wpp[i]
                dash = dash or role != "LINK"
                if role == "GAP" and length[i] < max(4 * wpp[i], 1e-5):
                    alpha = 0.0
            elif role == "FACE":
                m = camera.basis * s
            tint, mix = (0, 0, 0), 0.0
            if c.id == hovered:
                tint, mix = HIGHLIGHT, 0.75
            elif not self.enabled[i]:
                tint, mix = DISABLED, 0.9
            elif role != "GAP" and (self.violated[i] or (self.at_limit[i] and role in ("B*", "ROPE", "B"))):
                tint, mix = LIMIT, 0.9
            if not self.enabled[i]:
                alpha *= 0.75
            p = parts[k]
            p[:3, :3], p[3, :3], p[3, 3] = m.T, o, 1
            p[4, :3], p[4, 3] = tint, mix
            p[5] = alpha, dash, px, 0.72 if selected or c.id == hovered else 0.52

    def _add_angular_handles(self, c, axis, o, u, v, n, radius, lo, hi, size):
        q = radius * size

        def at(a):
            return o + (u * np.cos(a) + v * np.sin(a)) * q
        span = abs(hi - lo)
        steps = int(np.clip(np.ceil(span / 0.12) + 1, 2, 129))
        pts = np.array([at(a) for a in np.linspace(lo, hi, steps)])
        base = dict(cid=c.id, axis=axis, origin=np.asarray(o, float),
                    u=np.asarray(u, float), v=np.asarray(v, float), normal=np.asarray(n, float),
                    radius=float(q), lo=float(lo), hi=float(hi))
        for which, a in (("lo", lo), ("hi", hi)):
            h = dict(base)
            h.update(kind="angular_end", which=which, world=at(a), angle=float(a))
            self.handles.append(h)
        h = dict(base)
        h.update(kind="arc", which=None, world=at((lo + hi) / 2), points=pts)
        self.handles.append(h)

    @staticmethod
    def handle_key(h):
        return (h["cid"], h["axis"], h["kind"], h.get("which"))

    def pick_limit(self, camera, x, y, tolerance=9.0):
        """Closest direct-edit handle under a pixel (endpoints/knobs win over lines)."""
        if not self.handles:
            return None
        mouse = np.array([x, y], float)
        best, best_d = None, np.inf
        for h in self.handles:
            if h["kind"] not in ("angular_end", "slider_end", "ball"):
                continue
            px, w = camera.project(h["world"])
            if w <= 0:
                continue
            d = float(np.linalg.norm(px - mouse))
            reach = tolerance + (1.5 if h["kind"] == "ball" else 0.0)
            if d <= reach and d < best_d:
                best, best_d = h, d
        if best is not None:
            return best
        for h in self.handles:
            pts = h.get("points")
            if pts is None:
                continue
            px, w = camera.project_many(pts)
            a, b = px[:-1], px[1:]
            ok = (w[:-1] > 0) & (w[1:] > 0)
            if not ok.any():
                continue
            d = segment_distance(mouse, a, b)
            d[~ok] = np.inf
            j = int(np.argmin(d))
            if d[j] <= tolerance - 2.0 and d[j] < best_d:
                best, best_d = h, float(d[j])
        return best

    def _to_world(self, part, local):
        p = self.batch.parts[part]
        return np.einsum("nij,ni->nj", p[:, :3, :3].astype(float), local) + p[:, 3, :3]

    def captions_px(self, camera):
        if not self.captions:
            return []
        part = np.array([c[1] for c in self.captions])
        px, w = camera.project_many(self._to_world(part, np.array([c[2] for c in self.captions])))
        return [(c[0], xy, c[3]) for c, xy, ww in zip(self.captions, px, w) if ww > 0]

    def pick(self, camera, x, y, tolerance=7.0):
        """(constraint id, world point) of the glyph under the pixel, or None."""
        if not self.items or self.batch.empty:
            return None
        mouse = np.array([x, y], float)
        best = np.full(len(self.items), np.inf)
        shown = self.batch.parts[self.line_part, 5, 0] > 0
        L, lp = self.batch.lines[shown], self.line_part[shown]
        if len(L):
            a, wa = camera.project_many(self._to_world(lp, L[:, :3]))
            b, wb = camera.project_many(self._to_world(lp, L[:, 3:6]))
            d = segment_distance(mouse, a, b)
            d[(wa <= 0) | (wb <= 0)] = np.inf
            np.minimum.at(best, self.owner[lp], d)
        if len(self.disc_part):
            c, w = camera.project_many(self._to_world(self.disc_part, self.disc_at))
            r = self.disc_r * self.batch.parts[self.disc_part, 5, 2]
            r = np.where(np.isin(self.disc_part, self._link_parts()), 0, r)
            d = np.maximum(np.linalg.norm(c - mouse, axis=1) - r, 0)
            d[w <= 0] = np.inf
            np.minimum.at(best, self.disc_owner, d)
        i = int(np.argmin(best))
        if best[i] > tolerance:
            return None
        near = np.flatnonzero(best <= best[i] + 0.5)        # overlapping: prefer selected, then closest
        depth = (self.origin[near] - camera.eye) @ camera.forward
        i = int(near[np.lexsort((depth, ~self.selected[near]))[0]])
        return self.items[i].id, self.origin[i].copy()

    def _link_parts(self):
        return [k for k, r in enumerate(self.roles) if r in ("LINK", "ROPE", "GAP", "RAIL")]
