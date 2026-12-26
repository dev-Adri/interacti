"""Transient annotations: contact forces, drag line, body axes, pick reticle, origin."""
from __future__ import annotations

import numpy as np

from .glyphs import Batch, Builder, arc, perpendicular
from .theme import AXES, CONTACT, DRAG

PI = np.pi


def _contact():
    b = Builder()
    shaft, spot, tip = b.part(), b.part(), b.part()
    b.line([[0, 0, 0], [0, 0, 1]], 2.4, CONTACT, shaft)
    b.fan(0, 1, 0, 2 * PI, CONTACT, spot, 0.45)
    b.line(arc(1, 0, 2 * PI, steps=20), 1.4, CONTACT, spot)
    b.shape("cone", [0, 0, 0], [0.8, 0.8, 2.0], CONTACT, tip)
    return b.build()


def _axes():
    b = Builder()
    p = b.part()
    for i, ax in enumerate("xyz"):
        u = np.eye(3)[i]
        b.line([u * 0, u * 0.86], 2.2, AXES[i], p)
        b.shape("cone", u * 0.80, [0.06, 0.06, 0.2], AXES[i], p, axis=ax)
    return b.build()


def _drag():
    b = Builder()
    rod, a, e = b.part(), b.part(), b.part()
    b.line([[0, 0, 0], [0, 0, 1]], 2.6, DRAG, rod)
    b.shape("sphere", [0, 0, 0], [1] * 3, DRAG, a)
    b.line(arc(1.6, 0, 2 * PI), 2.0, DRAG, e)
    b.shape("sphere", [0, 0, 0], [0.7] * 3, DRAG, e)
    return b.build()


def _reticle():
    b = Builder()
    p = b.part()
    b.fan(0, 1, 0, 2 * PI, DRAG, p, 0.20)
    b.line(arc(1, 0, 2 * PI, steps=49), 2.2, DRAG, p)
    for u in ([1, 0, 0], [0, 1, 0]):
        u = np.array(u, float)
        for s in (-1, 1):
            b.line([u * s * 0.35, u * s * 1.35], 1.8, DRAG, p)
    b.line([[0, 0, 0], [0, 0, 1.9]], 2.8, DRAG, p)
    b.shape("cone", [0, 0, 1.75], [0.17, 0.17, 0.55], DRAG, p)
    return b.build()


def _origin():
    b = Builder()
    p = b.part()
    b.line([[0, 0, 0], [0, 0, 1]], 2.0, AXES[2], p, 0.85)
    b.shape("cone", [0, 0, 0.97], [0.035, 0.035, 0.13], AXES[2], p)
    return b.build()


class Aids:
    def __init__(self):
        self.contact, self.axes = _contact(), _axes()
        self.contacts, self.triads = self.contact.repeated(16), self.axes.repeated(16)
        self.drag, self.reticle, self.origin = _drag(), _reticle(), _origin()

    @staticmethod
    def _room(batch, template, n) -> Batch:
        k = len(template.parts)
        if len(batch.parts) < n * k:
            batch = template.repeated(max(n, 2 * len(batch.parts) // k))
        batch.parts[:, 5, 0] = 0         # hidden until placed
        return batch

    def place_contacts(self, camera, contacts, points=True, forces=True) -> Batch:
        """A spot at each contact, and an arrow as long as its force is large."""
        self.contacts = out = self._room(self.contacts, self.contact, len(contacts))
        if contacts:
            wpp = camera.world_per_pixel(np.array([c.position for c in contacts], float))
            for i, c in enumerate(contacts):
                w, p, n = wpp[i], np.asarray(c.position, float), np.asarray(c.normal, float)
                m = perpendicular(n / max(np.linalg.norm(n), 1e-9))
                size = w * min(14 + 20 * np.log10(1 + abs(c.force)), 85)
                shaft = m.copy()
                shaft[:, 2] *= size
                if points:
                    out.place(3 * i + 1, m * 5 * w, p, hidden=0.35)
                if forces:
                    out.place(3 * i, shaft, p, hidden=0.35)
                    out.place(3 * i + 2, m * 5 * w, p + m[:, 2] * size, hidden=0.35)
        return out

    def place_axes(self, camera, bodies) -> Batch:
        rows = np.flatnonzero(bodies.visible)
        self.triads = out = self._room(self.triads, self.axes, len(rows))
        if len(rows):
            wpp = camera.world_per_pixel(bodies.positions[rows])
            for k, i in enumerate(rows):
                size = np.clip(bodies.radii[i] * 0.9, 20 * wpp[k], 64 * wpp[k])
                out.place(k, bodies.rotations[i] * size, bodies.positions[i], hidden=0.6)
        return out

    def place_drag(self, camera, line) -> Batch:
        a, e = (np.asarray(p, float) for p in line)
        wa, we = camera.world_per_pixel(np.array([a, e]))
        self.drag.place(0, perpendicular(e - a), a, hidden=0.7)
        self.drag.place(1, np.eye(3) * 4 * wa, a, hidden=0.7)
        self.drag.place(2, camera.basis * 5 * we, e, hidden=0.7)
        return self.drag

    def place_reticle(self, camera, hit) -> Batch:
        w = camera.world_per_pixel(hit.point[None])[0]
        self.reticle.place(0, perpendicular(hit.normal) * 17 * w, hit.point + hit.normal * w, hidden=1.0)
        return self.reticle

    def place_origin(self, camera) -> Batch:
        self.origin.place(0, np.eye(3) * camera.distance * 0.09, np.zeros(3), hidden=0.0)
        return self.origin
