"""Fitted collision shapes keep the holes and slots of CAD parts open, and say so when they could not."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull

from interacti.io import importers
from interacti.io.importers import decompose_asset, import_file
from interacti.model import MeshAsset

MM = 1e-3


def plate(outline, half=(20.0, 10.0), thickness=6.0):
    """A rectangular plate (mm in, metres out) with a hole through Z; the outline is star-shaped about the origin."""
    outline = np.asarray(outline, float)
    rim = outline * np.min(np.asarray(half) / np.maximum(np.abs(outline), 1e-12), axis=1)[:, None]
    n, z = len(outline), thickness / 2
    v = np.vstack([np.column_stack([ring, np.full(n, h)]) for ring, h in ((outline, z), (rim, z), (outline, -z), (rim, -z))])
    f = []
    for i in range(n):
        j = (i + 1) % n
        it, ot, ib, ob = ((k * n + i, k * n + j) for k in range(4))
        for a, b, c, d in ((it[0], ot[0], ot[1], it[1]), (ib[0], ib[1], ob[1], ob[0]),
                           (ob[0], ob[1], ot[1], ot[0]), (ib[0], it[0], it[1], ib[1])):
            f += [(a, b, c), (a, c, d)]
    mesh = trimesh.Trimesh(v * MM, f, process=False)
    assert mesh.is_watertight and mesh.volume > 0 and mesh.euler_number == 0
    return MeshAsset("plate", "Plate", mesh.vertices.view(np.ndarray), mesh.faces.view(np.ndarray).astype(np.int32))


def circle(radius, n=32):
    a = np.arange(n) * 2 * np.pi / n + np.arctan2(10, 20)       # one spoke meets a corner of the plate
    corners = np.arctan2([10, 10, -10, -10], [20, -20, -20, 20]) % (2 * np.pi)
    a = np.unique(np.round(np.concatenate([a % (2 * np.pi), corners]), 9))
    return radius * np.column_stack([np.cos(a), np.sin(a)])


def slot(straight, radius, n=12):
    a = np.linspace(-np.pi / 2, np.pi / 2, n + 1)
    end = np.column_stack([straight + radius * np.cos(a), radius * np.sin(a)])
    corner = np.array([[2 * radius, radius]])
    return np.vstack([end, corner, corner * [-1, 1], -end, -corner, corner * [1, -1]])


def depth(points, hulls):
    """How deep each point lies inside the deepest hull; negative = outside all of them."""
    return np.max([-(points @ e[:, :3].T + e[:, 3]).max(axis=1) for e in (ConvexHull(v).equations for v, _ in hulls)], axis=0)


def pin(radius, centres, half_length):
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.column_stack([np.cos(a), np.sin(a)])
    return np.array([[*(c + r * radius), z] for c in np.asarray(centres, float) for r in [*ring, *(ring / 2), np.zeros(2)]
                     for z in np.linspace(-half_length, half_length, 7)]) * MM


def assert_solid_kept(asset, hulls):
    mesh = trimesh.Trimesh(asset.vertices, asset.faces, process=False)
    centres = asset.vertices[asset.faces].mean(axis=1) - mesh.face_normals * 0.05 * MM    # just below the surface
    assert (depth(centres, hulls) > -0.02 * MM).all()
    lo = np.min([v.min(axis=0) for v, _ in hulls], axis=0)
    hi = np.max([v.max(axis=0) for v, _ in hulls], axis=0)
    np.testing.assert_allclose([lo, hi], mesh.bounds, atol=1e-6)
    assert sum(ConvexHull(v).volume for v, _ in hulls) == pytest.approx(mesh.volume, rel=0.1)


@pytest.mark.parametrize("radius", [5.0, 1.0])      # the small one is under 1.5 % of the volume
def test_round_hole_stays_open(radius):
    a = plate(circle(radius))
    warnings = []
    d = decompose_asset(a, warnings=warnings)
    assert not warnings and 2 <= len(d.hulls) <= 32
    assert depth(pin(0.93 * radius, [(0, 0)], 4), d.hulls).max() < 0
    assert_solid_kept(a, d.hulls)


def test_narrow_slot_takes_a_close_fitting_pin():
    a = plate(slot(12, 1.27))
    d = decompose_asset(a)
    assert depth(pin(1.2, [(x, 0) for x in np.linspace(-11.9, 11.9, 25)], 4), d.hulls).max() < 0
    assert_solid_kept(a, d.hulls)


def test_slot_with_fine_round_ends_and_noisy_walls():
    a = plate(slot(12, 1.27, n=48))
    a.vertices = a.vertices + np.random.default_rng(0).uniform(-1.5e-7, 1.5e-7, a.vertices.shape)    # as in real exports
    warnings = []
    d = decompose_asset(a, warnings=warnings)
    assert not warnings and len(d.hulls) <= 32
    assert depth(pin(1.2, [(x, 0) for x in np.linspace(-11.9, 11.9, 25)], 4), d.hulls).max() < 0
    assert_solid_kept(a, d.hulls)


def test_fit_again_starts_from_the_mesh_and_not_from_filled_hulls():
    a = plate(circle(4))
    box = trimesh.creation.box((0.04, 0.02, 0.006))
    a.hulls = [(np.array(box.vertices), np.array(box.faces, np.int32))]
    d = decompose_asset(a)
    assert depth(pin(3.6, [(0, 0)], 4), d.hulls).max() < 0 and len(a.hulls) == 1


def test_convex_part_keeps_one_piece():
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.01)
    a = MeshAsset("ball", "Ball", np.array(m.vertices), np.array(m.faces, np.int32))
    warnings = []
    assert len(decompose_asset(a, warnings=warnings).hulls) == 1 and not warnings


def bumpy():
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.01)
    v = np.array(m.vertices)
    v *= 1 + 0.15 * np.prod(np.sin(v * 2200), axis=1)[:, None]
    return MeshAsset("rock", "Rock", v, np.array(m.faces, np.int32))


def test_an_approximate_fit_is_reported():
    warnings = []
    d = decompose_asset(bumpy(), warnings=warnings)
    assert d.hulls and len(warnings) == 1 and "Rock" in warnings[0] and "hole" in warnings[0]


def test_the_window_shows_the_warning_of_an_approximate_fit(qapp):
    from interacti.session import Session
    from interacti.ui.files import Files
    a, said = plate(circle(5)), []
    session = Session()
    Files._decomposed(SimpleNamespace(session=session, say=lambda kind, text: said.append((kind, text))), a, a, ["closed"])
    assert ("warning", "closed") in said


def test_import_keeps_holes_open_and_forwards_warnings(tmp_path, monkeypatch):
    a = plate(circle(5))
    trimesh.Trimesh(a.vertices * 1000, a.faces).export(tmp_path / "plate.stl")
    r = import_file(tmp_path / "plate.stl", decompose=True)
    (asset,) = r.scene_part.assets.values()
    assert not r.warnings and depth(pin(4.6, [(0, 0)], 4), asset.hulls).max() < 0

    def approximate(meshes, tick, filled):
        filled.add(0)
        return [[(a.vertices, a.faces)]]
    monkeypatch.setattr(importers, "_hulls", approximate)
    assert any("hole" in w for w in import_file(tmp_path / "plate.stl", decompose=True).warnings)


@pytest.mark.parametrize("names, expected", [(["a.step"], True), (["a.STP", "b.iges"], True), (["a.stl"], False),
                                             (["a.step", "scan.stl"], False)])
def test_precise_collisions_are_the_default_for_cad(qtbot, names, expected):
    from interacti.ui.dialogs import ImportDialog
    d = ImportDialog(None, [Path(n) for n in names])
    qtbot.addWidget(d)
    assert d.options()["decompose"] is expected
