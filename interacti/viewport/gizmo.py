"""Move / rotate / scale manipulator: handles, hit testing and drag arithmetic (no Qt)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from ..mathx import quat_axis_angle, quat_mul, quat_normalize, quat_to_mat
from .glyphs import Batch, Builder, arc
from .picking import segment_distance
from .theme import AXES, HIGHLIGHT

PIXELS = 94.0       # length of an axis arrow on screen
PI = np.pi


class Tool(Enum):
    SELECT = "select"
    MOVE = "move"
    ROTATE = "rotate"
    SCALE = "scale"
    PICK = "pick"


@dataclass
class GizmoDelta:
    """Total change since gizmo_started. World space; scale factors are along the gizmo's local axes."""
    kind: str
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    pivot: np.ndarray = field(default_factory=lambda: np.zeros(3))


def nice_step(x: float) -> float:
    """Largest 1/2/5 x 10^n not above x."""
    p = 10.0 ** np.floor(np.log10(max(x, 1e-9)))
    return p * (5 if x / p >= 5 else 2 if x / p >= 2 else 1)


class Gizmo:
    def __init__(self):
        self.frame = None               # (position, quaternion)
        self.tool = Tool.SELECT
        self.hover = None               # handle name
        self.active = None
        self.delta: GizmoDelta | None = None
        self.batches = {t: self._geometry(t) for t in (Tool.MOVE, Tool.ROTATE, Tool.SCALE)}

    # -- geometry ---------------------------------------------------------------
    @staticmethod
    def _geometry(tool):
        """Handle parts in order x, y, z, then (move) xy, yz, zx / (rotate) view ring / (scale) centre."""
        b = Builder()
        for ax, color in zip("xyz", AXES):
            i, p = "xyz".index(ax), b.part()
            unit = np.eye(3)[i]
            if tool is Tool.ROTATE:
                roll = {"z": [0, 1, 2], "x": [2, 0, 1], "y": [1, 2, 0]}[ax]
                b.line(arc(1, 0, 2 * PI, steps=97)[:, roll], 3.4, color, p)
            elif tool is Tool.MOVE:
                b.line([unit * 0.14, unit * 0.86], 3.4, color, p)
                b.shape("cone", unit * 0.80, [0.068, 0.068, 0.24], color, p, axis=ax)
            else:
                b.line([unit * 0.14, unit * 0.92], 3.4, color, p)
                b.shape("box", unit * 0.94, [0.062] * 3, color, p)
        if tool is Tool.MOVE:
            for i, color in ((2, AXES[2]), (0, AXES[0]), (1, AXES[1])):      # xy, yz, zx: colour of the normal
                p, u, v = b.part(), np.eye(3)[(i + 1) % 3], np.eye(3)[(i + 2) % 3]
                q = [u * .30 + v * .30, u * .52 + v * .30, u * .52 + v * .52, u * .30 + v * .52]
                b.polygon(q, color, p, 0.42, sheer=True)
                b.line(q, 1.6, color, p, closed=True)
            b.shape("sphere", [0, 0, 0], [0.045] * 3, (0.95, 0.97, 1), b.part())
        elif tool is Tool.ROTATE:
            b.line(arc(1.16, 0, 2 * PI, steps=97), 2.0, (0.78, 0.83, 0.90), b.part(), 0.85)
        else:
            b.shape("box", [0, 0, 0], [0.095] * 3, (0.92, 0.95, 1), b.part())
        return b.build()

    @property
    def handles(self):
        return {Tool.MOVE: ("x", "y", "z", "xy", "yz", "zx"), Tool.ROTATE: ("x", "y", "z", "view"),
                Tool.SCALE: ("x", "y", "z", "all")}.get(self.tool, ())

    def current_frame(self):
        """Frame including the drag in progress."""
        p, q = self.frame
        if self.active and self.delta:
            p, q = self.start
            p, q = p + self.delta.translation, quat_normalize(quat_mul(self.delta.rotation, q))
        return np.asarray(p, float), np.asarray(q, float)

    def _placement(self, camera):
        p, q = self.current_frame()
        return p, quat_to_mat(q), PIXELS * float(camera.world_per_pixel(p[None])[0])

    def place(self, camera, dpr=1.0) -> Batch:
        batch = self.batches[self.tool]
        p, r, s = self._placement(camera)
        view = camera.back if not camera.perspective else (camera.eye - p) / max(np.linalg.norm(camera.eye - p), 1e-12)
        for k, h in enumerate(self.handles):
            m, alpha = r * s, 1.0
            if h == "view":
                m = camera.basis * s
            elif len(h) == 1:
                along = abs(r[:, "xyz".index(h)] @ view)
                if self.tool is not Tool.ROTATE:
                    alpha = 1 - np.clip((along - 0.95) / 0.04, 0, 1)
                    if self.tool is Tool.SCALE and self.active and self.delta:
                        m = m * self.delta.scale["xyz".index(h)]
            elif len(h) == 2:
                alpha = np.clip((abs(r[:, self._normal(h)] @ view) - 0.10) / 0.12, 0, 1)
            lit = h == self.active or (not self.active and h == self.hover)
            if self.active and not lit:
                alpha *= 0.28
            batch.place(k, m, p, alpha=alpha, tint=HIGHLIGHT, mix=0.85 if lit else 0.0, hidden=1.0)
        if self.tool is Tool.MOVE:
            batch.place(6, r * s, p, hidden=1.0)
        return batch

    @staticmethod
    def _normal(h):
        return {"yz": 0, "zx": 1, "xy": 2}[h]

    # -- hit testing ----------------------------------------------------------------
    def hit(self, camera, x, y):
        """Name of the handle under the pixel, or None."""
        if self.frame is None or not self.handles:
            return None
        p, r, s = self._placement(camera)
        batch = self.place(camera)
        mouse, best = np.array([x, y], float), (np.inf, None)
        center, w = camera.project(p)
        if w <= 0:
            return None
        if self.tool is Tool.SCALE and np.linalg.norm(center - mouse) < 13:
            return "all"
        for k, h in enumerate(self.handles):
            if h == "all" or batch.parts[k, 5, 0] < 0.35:
                continue
            if len(h) == 2:
                n = self._normal(h)
                u, v = r[:, (n + 1) % 3], r[:, (n + 2) % 3]
                at = camera.on_plane(x, y, p, r[:, n])
                if at is not None and all(0.27 <= (at - p) @ e / s <= 0.55 for e in (u, v)):
                    best = min(best, (2.0, h))
                continue
            lines = batch.lines[batch.lines[:, 13] == k]
            m, o = batch.parts[k, :3, :3].astype(float), batch.parts[k, 3, :3].astype(float)
            a, b = lines[:, :3] @ m + o, lines[:, 3:6] @ m + o
            if self.tool is Tool.ROTATE and h != "view":    # the far half is hidden
                front = ((a + b) / 2 - p) @ camera.back > -0.06 * s
                a, b = a[front], b[front]
            elif self.tool is not Tool.ROTATE:
                b = b + (b - a) * 0.12                      # include the tip
            if len(a):
                d = segment_distance(mouse, camera.project_many(a)[0], camera.project_many(b)[0]).min()
                if d < 9:
                    best = min(best, (d, h))
        return best[1]

    # -- dragging -----------------------------------------------------------------------
    def begin(self, camera, handle, x, y) -> None:
        p, q = (np.array(v, float) for v in self.frame)
        self.start, self.active, self.anchor = (p, q), handle, np.array([x, y], float)
        self.axes = quat_to_mat(q)
        self.size = PIXELS * float(camera.world_per_pixel(p[None])[0])
        self.angle, self._last = 0.0, None
        self.delta = GizmoDelta(self.tool.value, pivot=p.copy())
        if self.tool is Tool.ROTATE:
            self.spin_axis = camera.back.copy() if handle == "view" else self.axes[:, "xyz".index(handle)]
            self._last = self._ring_angle(camera, x, y)
            self.ring_start = self._ring_vector(camera, x, y)
        else:
            self.grab = self._grab(camera, x, y)

    def _axis_point(self, camera, x, y, axis):
        """Distance along the axis through the pivot closest to the pixel's ray."""
        o, d = camera.ray(x, y)
        w, k = self.start[0] - o, axis @ d
        den = 1 - k * k
        return ((w @ d) * k - w @ axis) / den if den > 1e-5 else 0.0

    def _grab(self, camera, x, y):
        h = self.active
        if h == "all":
            return 0.0
        if len(h) == 1:
            return self._axis_point(camera, x, y, self.axes[:, "xyz".index(h)])
        return camera.on_plane(x, y, self.start[0], self.axes[:, self._normal(h)])

    def _ring_vector(self, camera, x, y):
        """Unit vector from the pivot to the mouse within the ring's plane."""
        at = camera.on_plane(x, y, self.start[0], self.spin_axis)
        if at is None:
            at = self.start[0] + camera.right
        v = at - self.start[0]
        v = v - self.spin_axis * (v @ self.spin_axis)
        n = np.linalg.norm(v)
        return v / n if n > 1e-12 else camera.right

    def _ring_angle(self, camera, x, y):
        p, n = self.start[0], self.spin_axis
        view = camera.back if not camera.perspective else (camera.eye - p) / np.linalg.norm(camera.eye - p)
        if abs(n @ view) > 0.2:
            v = self._ring_vector(camera, x, y)
            u = np.cross([0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0], n)
            u /= np.linalg.norm(u)
            return np.arctan2(v @ np.cross(n, u), v @ u)
        t = np.cross(n, view)           # ring seen edge-on: slide along it
        c, _ = camera.project(p)
        e, _ = camera.project(p + t / np.linalg.norm(t) * self.size)
        e = e - c
        return float((np.array([x, y]) - c) @ e / max(e @ e, 1e-9))

    def default_snap(self, camera):
        return nice_step(12 * float(camera.world_per_pixel(self.start[0][None])[0])), np.radians(15)

    def drag(self, camera, x, y, snap=None) -> GizmoDelta:
        """`snap` = (metres, radians) or None. Scale snaps to 10 %."""
        h, p = self.active, self.start[0]
        out = GizmoDelta(self.tool.value, pivot=p.copy())
        if self.tool is Tool.ROTATE:
            now = self._ring_angle(camera, x, y)
            self.angle += (now - self._last + PI) % (2 * PI) - PI
            self._last = now
            self.shown_angle = round(self.angle / snap[1]) * snap[1] if snap else self.angle
            out.rotation = quat_axis_angle(self.spin_axis, self.shown_angle)
        elif self.tool is Tool.MOVE:
            now = self._grab(camera, x, y)
            if now is None or (len(h) == 2 and self.grab is None):
                return self.delta
            local = np.zeros(3)
            if len(h) == 1:
                local["xyz".index(h)] = now - self.grab
            else:
                local = self.axes.T @ (now - self.grab)
                local[self._normal(h)] = 0.0
            if snap:
                local = np.round(local / snap[0]) * snap[0]
            self.local = local
            out.translation = self.axes @ local
        else:
            if h == "all":
                f = float(np.exp(((x - self.anchor[0]) - (y - self.anchor[1])) / 130))
            else:
                g = self.grab if abs(self.grab) > 0.05 * self.size else self.size
                f = self._axis_point(camera, x, y, self.axes[:, "xyz".index(h)]) / g
            f = max(f, 0.01)
            if snap:
                f = max(round(f * 10) / 10, 0.1)
            for i in range(3) if h == "all" else ("xyz".index(h),):
                out.scale[i] = f
        self.delta = out
        return out

    def end(self, committed: bool) -> None:
        if committed:
            self.frame = self.current_frame()
        else:
            self.frame = self.start
        self.active = self.delta = None
