"""Overlay of a clearance inspection: the closest points, the line between them and the triangles that touch.

Everything is in world coordinates as measured, so it belongs to one pose of the parts. The owner clears it when it is out of date.
"""
from __future__ import annotations

import numpy as np

from .glyphs import Batch, Builder

RED, AMBER, GREEN = (1.0, 0.16, 0.14), (1.0, 0.70, 0.16), (0.32, 0.85, 0.50)
MAX_TRIANGLES = 2000        # per part; more would only slow down drawing
HIDDEN = 0.55               # contacts are mostly inside or behind the parts


class InspectionLayer:
    def __init__(self):
        self.clear()

    def clear(self) -> None:
        self.batch, self.points, self.text, self.color = Batch(), None, "", GREEN

    def set(self, point_a=None, point_b=None, triangles=((), ()), color=GREEN, text="") -> None:
        b = Builder()
        world, *ends = (b.part() for _ in range(3))
        self.points, self.text, self.color = None, text, color
        if point_a is not None and point_b is not None:
            self.points = np.array([point_a, point_b], float)
            if np.linalg.norm(self.points[1] - self.points[0]) > 1e-9:
                b.line(self.points, 2.8, color, world)
            for p in ends:
                b.shape("sphere", [0, 0, 0], [1] * 3, color, p)
        for side in triangles:
            if len(side):
                t = np.asarray(side[:MAX_TRIANGLES], float).reshape(-1, 3, 3)
                b.triangles(t, None, RED, world, 0.55, sheer=True)
                rows = np.empty((3 * len(t), 14), np.float32)
                rows[:, :3], rows[:, 3:6] = t.reshape(-1, 3), np.roll(t, -1, axis=1).reshape(-1, 3)
                rows[:, 6], rows[:, 7] = 1.4, 0
                rows[:, 8] = np.linalg.norm(rows[:, 3:6] - rows[:, :3], axis=1)
                rows[:, 9:13], rows[:, 13] = (*RED, 0.95), world
                b._lines.append(rows)
        self.batch = b.build()

    def place(self, camera) -> Batch:
        self.batch.place(0, np.eye(3), np.zeros(3), hidden=HIDDEN)
        if self.points is not None:
            for i, w in enumerate(camera.world_per_pixel(self.points)):
                self.batch.place(1 + i, np.eye(3) * 4.5 * w, self.points[i], hidden=HIDDEN)
        return self.batch


__all__ = ["AMBER", "GREEN", "RED", "InspectionLayer"]
