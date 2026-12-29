"""Turntable camera. Pixels are logical (device independent), origin top left."""
from __future__ import annotations

import math

import numpy as np

VIEWS = {   # yaw, pitch in degrees; the camera sits in that direction from the target
    "front": (-90, 0), "back": (90, 0), "right": (0, 0), "left": (180, 0),
    "top": (-90, 90), "bottom": (-90, -90), "iso": (-52, 27),
}
MIN_DISTANCE, MAX_DISTANCE = 0.002, 5000.0


class Camera:
    def __init__(self):
        self.target = np.array([0.0, 0.0, 0.1])
        self.distance = 1.6
        self.yaw, self.pitch = (math.radians(a) for a in VIEWS["iso"])
        self.fov = math.radians(35)
        self.perspective = True
        self.width = self.height = 100
        self.near, self.far = 0.01, 100.0
        self.refresh()

    # -- state ------------------------------------------------------------
    def refresh(self) -> None:
        """Recompute everything derived. Call after changing any field."""
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        # Keep axis-aligned face views exactly on their axis (avoid trig round-off in the basis).
        cy, sy, cp, sp = (0.0 if abs(v) < 1e-12 else v for v in (cy, sy, cp, sp))
        self.back = np.array([cp * cy, cp * sy, sp])
        self.forward = -self.back
        self.right = np.array([-sy, cy, 0.0])
        self.up = np.cross(self.back, self.right)
        self.eye = self.target + self.back * self.distance
        self.basis = np.column_stack([self.right, self.up, self.back])   # camera -> world
        self.tan_y = math.tan(self.fov / 2)
        self.tan_x = self.tan_y * self.width / self.height
        self.view = np.eye(4)
        self.view[:3, :3] = self.basis.T
        self.view[:3, 3] = -self.basis.T @ self.eye
        n, f = self.near, self.far
        p = np.zeros((4, 4))
        if self.perspective:
            p[0, 0], p[1, 1] = 1 / self.tan_x, 1 / self.tan_y
            p[2, 2], p[2, 3], p[3, 2] = -(f + n) / (f - n), -2 * f * n / (f - n), -1
        else:
            h = self.distance * self.tan_y
            p[0, 0], p[1, 1] = 1 / (h * self.width / self.height), 1 / h
            p[2, 2], p[2, 3], p[3, 3] = -2 / (f - n), -(f + n) / (f - n), 1
        self.proj = p
        self.vp = p @ self.view

    def resize(self, w: int, h: int) -> None:
        self.width, self.height = max(1, w), max(1, h)
        self.refresh()

    def fit_depth(self, nearest: float, farthest: float) -> None:
        """Adapt the clipping planes to the scene's depth extent along the view direction."""
        d = self.distance
        if self.perspective:
            far = min(max(farthest * 1.05, d * 4), d * 4000)
            near = min(max(nearest * 0.8, d * 0.004, far * 2e-6), d * 0.4)
        else:   # the ortho eye may sit inside a body, so look behind it too
            far = max(farthest, d) + d * 3
            near = min(nearest, 0) - d * 3
        self.near, self.far = near, far
        self.refresh()

    # -- mapping ------------------------------------------------------------
    def project_many(self, points):
        """(N,3) -> pixels (N,2), clip w (N). w <= 0 means behind the camera."""
        p = np.asarray(points, float).reshape(-1, 3)
        c = p @ self.vp[:3, :3].T + self.vp[:3, 3]
        w = p @ self.vp[3, :3] + self.vp[3, 3]
        s = np.where(np.abs(w) < 1e-12, 1e-12, w)
        return np.column_stack([(c[:, 0] / s + 1) * self.width / 2, (1 - c[:, 1] / s) * self.height / 2]), w

    def project(self, point):
        px, w = self.project_many(point)
        return px[0], w[0]

    def ray(self, x: float, y: float):
        """World (origin, unit direction) through a pixel."""
        nx, ny = 2 * x / self.width - 1, 1 - 2 * y / self.height
        if self.perspective:
            d = self.forward + self.right * nx * self.tan_x + self.up * ny * self.tan_y
            return self.eye.copy(), d / np.linalg.norm(d)
        o = self.eye + self.distance * (self.right * nx * self.tan_x + self.up * ny * self.tan_y)
        return o + self.forward * min(self.near, 0.0), self.forward.copy()

    def world_per_pixel(self, points):
        """World length of one pixel at each point."""
        if not self.perspective:
            return np.full(len(points), 2 * self.distance * self.tan_y / self.height)
        depth = (np.asarray(points) - self.eye) @ self.forward
        return 2 * np.maximum(depth, self.near) * self.tan_y / self.height

    def on_plane(self, x, y, point, normal=None):
        """Intersection of the pixel's ray with a plane (default: parallel to the screen), or None."""
        o, d = self.ray(x, y)
        n = self.forward if normal is None else normal
        k = d @ n
        if abs(k) < 1e-9:
            return None
        t = (point - o) @ n / k
        return o + d * t if t > 0 else None

    # -- motion -------------------------------------------------------------
    def orbit(self, dx: float, dy: float) -> None:
        self.yaw -= dx * 0.0085
        self.pitch = float(np.clip(self.pitch + dy * 0.0085, -math.pi / 2, math.pi / 2))
        self.refresh()

    def pan(self, dx: float, dy: float) -> None:
        k = 2 * self.distance * self.tan_y / self.height
        self.target = self.target + (-self.right * dx + self.up * dy) * k
        self.refresh()

    def zoom(self, factor: float, anchor=None) -> None:
        """Scale the view distance; `anchor` (a world point) keeps its place on screen."""
        d = float(np.clip(self.distance * factor, MIN_DISTANCE, MAX_DISTANCE))
        f = d / self.distance
        if anchor is not None:
            self.target = anchor + (self.target - anchor) * f
        self.distance = d
        self.refresh()

    def fit(self, points, margin=1.18):
        """(target, distance) that show all points from the current direction."""
        q = np.asarray(points, float) @ self.basis
        mid = (q.min(axis=0) + q.max(axis=0)) / 2
        r = q - mid
        ax, ay = np.abs(r[:, 0]) / self.tan_x, np.abs(r[:, 1]) / self.tan_y
        toward = r[:, 2] if self.perspective else 0
        d = max(np.max(ax * margin + toward), np.max(ay * margin + toward), MIN_DISTANCE * 4)
        return self.basis @ mid, float(min(d, MAX_DISTANCE))
