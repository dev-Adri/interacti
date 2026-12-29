"""Find useful joint anchors in body geometry. All results are in world space, metres."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import trimesh

from ..geometry import body_mesh
from ..mathx import matrix, quat_to_mat, vec
from ..model import Body, Scene

MAX_FACES = 150_000
MAX_PLANES, MAX_ROUND = 8, 12
SMOOTH_ANGLE = np.radians(31)       # neighbouring facets of a 12-sided cylinder differ by 30 degrees


@dataclass
class Feature:
    id: str
    kind: str                       # center, face, hole, shaft, sphere, socket, end, apex, nearest, picked
    point: np.ndarray
    axis: np.ndarray | None = None  # cylinder axis or outward face normal
    radius: float | None = None
    length: float | None = None
    area: float | None = None
    note: str = ""


def _canonical(axis):
    axis = vec(axis) / np.linalg.norm(axis)
    return -axis if axis[np.argmax(np.abs(axis))] < 0 else axis


def world_mesh(scene: Scene, body: Body) -> trimesh.Trimesh:
    import trimesh
    v, f = body_mesh(scene, body)
    m = matrix(body.position, body.rotation, body.scale)
    mesh = trimesh.Trimesh(v @ m[:3, :3].T + m[:3, 3], f, process=False)
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    return mesh


def _primitive_features(body: Body) -> list[Feature]:
    r, o = quat_to_mat(body.rotation), vec(body.position)
    s, k, z = body.size, vec(body.scale), quat_to_mat(body.rotation)[:, 2]
    if body.shape == "box":
        out = []
        for i, name in enumerate("xyz"):
            half, others = s[name] * k[i] / 2, [j for j in range(3) if j != i]
            area = np.prod([s["xyz"[j]] * k[j] for j in others])
            for sign, label in ((1, "+"), (-1, "-")):
                out.append(Feature("", "face", o + sign * half * r[:, i], sign * r[:, i], area=area,
                                   note=f"local {label}{name.upper()} side"))
        return out
    round_ = np.isclose(k[0], k[1])
    if body.shape == "sphere":
        return [Feature("", "sphere", o, radius=s["radius"] * k[0])] if round_ and np.isclose(k[0], k[2]) else []
    half = s["length"] * k[2] / 2
    radius = s["radius"] * k[0] if round_ else None
    if body.shape == "cone":
        return [Feature("", "apex", o + half * z, z, note="cone tip"),
                Feature("", "face", o - half * z, -z, radius=radius, note="cone base")]
    kind, note = ("face", "flat end") if body.shape == "cylinder" else ("end", "centre of rounded end")
    return [Feature("", "shaft", o, z, radius=radius, length=2 * half, note="whole body"),
            Feature("", kind, o + half * z, z, radius=radius, note=note),
            Feature("", kind, o - half * z, -z, radius=radius, note=note)]


def _fit_cylinder(mesh, faces, points):
    normals, areas = mesh.face_normals[faces], mesh.area_faces[faces]
    w, e = np.linalg.eigh((normals * areas[:, None]).T @ normals / areas.sum())
    if w[0] > 1e-4 or w[1] < 0.08:                      # normals must lie in a plane and turn well around it
        return None
    axis, u, v = _canonical(e[:, 0]), e[:, 1], e[:, 2]
    base = points.mean(axis=0)
    x, y = (points - base) @ u, (points - base) @ v
    a, b, c = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x * x + y * y, rcond=None)[0]
    radius = np.sqrt(max(c + a * a + b * b, 0))
    if radius <= 0 or np.abs(np.hypot(x - a, y - b) - radius).max() > 0.02 * radius:
        return None
    angles = np.sort(np.arctan2(normals @ v, normals @ u))
    covered = 2 * np.pi - np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
    if covered < np.radians(150) or len(np.unique(np.round(angles, 2))) < 6:
        return None
    center = base + a * u + b * v
    t = (points - center) @ axis
    radial = mesh.triangles_center[faces] - center
    outward = np.sum(np.einsum("ij,ij->i", radial, normals) * areas) > 0
    return Feature("", "shaft" if outward else "hole", center + axis * (t.min() + t.max()) / 2, axis, radius, np.ptp(t),
                   areas.sum(), "" if covered > np.radians(300) else f"open arc, about {np.degrees(covered):.0f} deg")


def _fit_sphere(mesh, faces, points):
    if len(faces) < 20:
        return None
    base = points.mean(axis=0)
    p = points - base
    s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p * p).sum(axis=1), rcond=None)[0]
    radius = np.sqrt(max(s[3] + s[:3] @ s[:3], 0))
    area = mesh.area_faces[faces].sum()
    if radius <= 0 or np.abs(np.linalg.norm(p - s[:3], axis=1) - radius).max() > 0.02 * radius:
        return None
    if area < 0.15 * 4 * np.pi * radius ** 2:
        return None
    center = base + s[:3]
    outward = np.sum((mesh.triangles_center[faces] - center) * mesh.face_normals[faces]) > 0
    return Feature("", "sphere" if outward else "socket", center, radius=radius, area=area)


def _mesh_features(mesh: trimesh.Trimesh) -> list[Feature]:
    import trimesh
    if len(mesh.faces) == 0:
        return []
    smooth = mesh.face_adjacency[mesh.face_adjacency_angles < SMOOTH_ANGLE]
    round_, used = [], np.zeros(len(mesh.faces), bool)
    for faces in trimesh.graph.connected_components(smooth, min_len=8, nodes=np.arange(len(mesh.faces))):
        points = mesh.vertices[np.unique(mesh.faces[faces])]
        found = _fit_cylinder(mesh, faces, points) or _fit_sphere(mesh, faces, points)
        if found:
            round_.append(found)
            used[faces] = True
    planes = []
    order = np.argsort(-mesh.facets_area) if len(mesh.facets) else []
    for i in order:
        faces = mesh.facets[i]
        if used[faces[0]]:
            continue
        areas = mesh.area_faces[faces]
        planes.append(Feature("", "face", areas @ mesh.triangles_center[faces] / areas.sum(), mesh.facets_normal[i],
                              area=areas.sum()))
        if len(planes) == MAX_PLANES:
            break
    round_.sort(key=lambda f: -f.area)
    return round_[:MAX_ROUND] + planes


def body_features(scene: Scene, body: Body, label: str, mesh: trimesh.Trimesh) -> tuple[list[Feature], list[str]]:
    """Features with ids like 'A.hole1', plus notes about what could not be analysed."""
    notes = []
    center = Feature(f"{label}.center", "center", mesh.bounds.mean(axis=0), note="centre of bounding box")
    if body.shape != "mesh":
        found = _primitive_features(body)
    elif len(mesh.faces) > MAX_FACES:
        found = []
        notes.append(f"{label} is too detailed for feature detection")
    else:
        found = _mesh_features(mesh)
        if not mesh.is_winding_consistent or not mesh.is_watertight:
            notes.append(f"{label} is not a closed mesh, so hole and shaft may be confused")
    count = {}
    for f in found:
        count[f.kind] = count.get(f.kind, 0) + 1
        f.id = f"{label}.{f.kind}{count[f.kind]}"
    return [center, *found], notes


def nearest_region(a: trimesh.Trimesh, b: trimesh.Trimesh) -> tuple[Feature, float] | None:
    """Middle of the area where the two surfaces come closest, and the approximate gap."""
    import trimesh
    from scipy.spatial import cKDTree
    if a.area <= 0 or b.area <= 0:
        return None
    pa, pb = (np.vstack([trimesh.sample.sample_surface(m, 4000, seed=1)[0], m.vertices[:4000]]) for m in (a, b))
    distance, index = cKDTree(pb).query(pa)
    size = min(np.linalg.norm(np.ptp(m.bounds, axis=0)) for m in (a, b))
    near = distance <= distance.min() + 0.03 * size
    point = ((pa[near] + pb[index[near]]) / 2).mean(axis=0)
    return Feature("AB.nearest", "nearest", point, note="approximate middle of the closest surfaces"), float(distance.min())


def coaxial_pairs(fa: list[Feature], fb: list[Feature]) -> list[tuple[Feature, Feature, float]]:
    """Holes and shafts of A and B that share an axis: (a, b, axis offset)."""
    out = []
    for a in fa:
        for b in fb:
            if a.kind in ("hole", "shaft") and b.kind in ("hole", "shaft") and a.radius and b.radius:
                off = float(np.linalg.norm(np.cross(b.point - a.point, a.axis)))
                if abs(a.axis @ b.axis) > np.cos(np.radians(3)) and off < 0.25 * min(a.radius, b.radius):
                    out.append((a, b, off))
    return out
