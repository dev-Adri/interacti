"""Posed bodies as arrays, ready for the GPU and for ray casting."""
from __future__ import annotations

import numpy as np

from .glyphs import quats_to_mats


class BodySet:
    """Rows are sorted by mesh so equal meshes can be drawn as one instanced call."""

    def __init__(self, scene=None, cache=None):
        rows = []
        for b in (scene.bodies.values() if scene else ()):
            key, mesh = cache.get(scene, b)
            rows.append((str(key), key, mesh, b))
        rows.sort(key=lambda r: r[0])
        n = len(rows)
        self.keys, self.meshes = [r[1] for r in rows], [r[2] for r in rows]
        bodies = [r[3] for r in rows]
        self.ids, self.names = [b.id for b in bodies], [b.name for b in bodies]
        self.index = {b: i for i, b in enumerate(self.ids)}
        self.dynamic = np.array([b.motion == "dynamic" for b in bodies], bool)
        self.visible = np.array([b.visible for b in bodies], bool)
        self.colors = np.array([(*b.color, 1.0)[:4] for b in bodies], float).reshape(n, 4)
        self.scales = np.array([b.scale for b in bodies], float).reshape(n, 3)
        self.positions = np.array([b.position for b in bodies], float).reshape(n, 3)
        self.quats = np.array([b.rotation for b in bodies], float).reshape(n, 4)
        self.local_centers = np.array([m.center for m in self.meshes], float).reshape(n, 3) * self.scales
        self.halves = np.array([m.half for m in self.meshes], float).reshape(n, 3) * self.scales
        self.radii = np.linalg.norm(self.halves, axis=1)
        self.texels = np.zeros((n, 6, 4), np.float32)
        self.texels[:, 4] = self.colors
        self.matrices = np.tile(np.eye(4), (n, 1, 1))
        self.refresh()

    def update(self, scene, cache) -> bool:
        """Update transforms from a scene with the same bodies and meshes. False if it needs a rebuild."""
        rows = []
        for b in (scene.bodies.values() if scene else ()):
            key, mesh = cache.get(scene, b)
            rows.append((str(key), key, mesh, b))
        rows.sort(key=lambda r: r[0])
        if [r[0] for r in rows] != [str(k) for k in self.keys] or [r[3].id for r in rows] != self.ids:
            return False
        self.keys, self.meshes = [r[1] for r in rows], [r[2] for r in rows]
        bodies = [r[3] for r in rows]
        self.names = [b.name for b in bodies]
        self.dynamic = np.array([b.motion == "dynamic" for b in bodies], bool)
        self.visible = np.array([b.visible for b in bodies], bool)
        self.colors = np.array([(*b.color, 1.0)[:4] for b in bodies], float).reshape(len(bodies), 4)
        self.scales = np.array([b.scale for b in bodies], float).reshape(len(bodies), 3)
        self.positions = np.array([b.position for b in bodies], float).reshape(len(bodies), 3)
        self.quats = np.array([b.rotation for b in bodies], float).reshape(len(bodies), 4)
        self.local_centers = np.array([m.center for m in self.meshes], float).reshape(len(bodies), 3) * self.scales
        self.halves = np.array([m.half for m in self.meshes], float).reshape(len(bodies), 3) * self.scales
        self.radii = np.linalg.norm(self.halves, axis=1)
        self.texels[:, 4] = self.colors
        self.refresh()
        return True

    def __len__(self):
        return len(self.ids)

    def row(self, body_id) -> int:
        """Row of a body; the world (None) maps to one past the end."""
        return len(self.ids) if body_id is None else self.index[body_id]

    def set_poses(self, poses) -> None:
        for k, (p, q) in poses.items():
            i = self.index.get(k)
            if i is not None:
                self.positions[i], self.quats[i] = p, q
        self.refresh()

    def refresh(self) -> None:
        self.rotations = quats_to_mats(self.quats)
        self.matrices[:, :3, :3] = self.rotations * self.scales[:, None, :]
        self.matrices[:, :3, 3] = self.positions
        self.centers = self.positions + np.einsum("nij,nj->ni", self.rotations, self.local_centers)
        self.texels[:, :4] = self.matrices.transpose(0, 2, 1)

    def flag(self, hovered, selected) -> None:
        self.texels[:, 5] = 0
        if hovered in self.index:
            self.texels[self.index[hovered], 5, 0] = 1
        for b in selected:
            if b in self.index:
                self.texels[self.index[b], 5, 1] = 1

    def corners(self, rows) -> np.ndarray:
        """World corners of the oriented bounding boxes."""
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        local = self.local_centers[rows][:, None] + self.halves[rows][:, None] * signs
        return (np.einsum("nij,nkj->nki", self.rotations[rows], local) + self.positions[rows][:, None]).reshape(-1, 3)

    def runs(self, mask):
        """[(first row, count)] of consecutive rows that share a mesh and satisfy the mask."""
        out = []
        for i in np.flatnonzero(mask):
            if out and out[-1][0] + out[-1][1] == i and self.keys[i] == self.keys[out[-1][0]]:
                out[-1][1] += 1
            else:
                out.append([int(i), 1])
        return out
