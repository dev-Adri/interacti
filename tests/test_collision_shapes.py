"""View > Show collision shapes draws the geometry physics collides with, at the live poses."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from scipy.spatial import ConvexHull

from interacti.mathx import quat_from_z, quat_rotate
from interacti.model import Body, MeshAsset, Scene
from interacti.physics.shapes import MAX_HULL_VERTICES, ShapeCache
from interacti.session import Session
from interacti.ui.main_window import MainWindow
from interacti.viewport.bodies import BodySet
from interacti.viewport.collision import CollisionLayer
from interacti.viewport.meshes import MeshCache


def block(lo, hi):
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * np.subtract(hi, lo) + lo
    return v, ConvexHull(v).simplices


def frame_asset():
    """A square plate with a square hole, split into four convex bars."""
    hulls = [block((-3, -3, -1), (-1, 3, 1)), block((1, -3, -1), (3, 3, 1)),
             block((-1, -3, -1), (1, -1, 1)), block((-1, 1, -1), (1, 3, 1))]
    hulls = [(v * 0.03, f) for v, f in hulls]
    faces = np.vstack([f + 8 * i for i, (_, f) in enumerate(hulls)])
    return MeshAsset("m", "Frame", np.vstack([v for v, _ in hulls]), faces, hulls=hulls)


def scene_of(*bodies):
    s = Scene()
    s.assets["m"] = frame_asset()
    for b in bodies:
        s.add_body(b)
    return s


def place(scene, layer=None):
    layer = layer or CollisionLayer()
    layer.place(scene, BodySet(scene, MeshCache()))
    return layer


def corners(layer, part):
    """Local triangle corners (N,3,3) of one part."""
    rows = layer.batch.sheer
    return rows[rows[:, -1] == part][:, :3].reshape(-1, 3, 3)


@pytest.fixture
def win(qtbot, tmp_path):
    session = Session()
    session.replace_scene(scene_of(Body(id="ball", shape="sphere", size={"radius": 0.04}, position=[0, 0, 0.4])))
    w = MainWindow(session=session, settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))   # no "discard changes?" prompt
    w.flush()
    return w


def overlay(win):
    win.flush()
    return dict(win.viewport.annotation_batches()).get("collision_shapes")


@pytest.mark.parametrize("shape, size, scale, kind, half", [
    ("box", dict(x=0.12, y=0.08, z=0.06), [1, 2, 1], "box", (0.06, 0.08, 0.03)),
    ("sphere", dict(radius=0.05), [2, 2, 2], "sphere", (0.1, 0.1, 0.1)),
    ("sphere", dict(radius=0.05), [1, 2, 3], "ellipsoid", (0.05, 0.1, 0.15)),
    ("cylinder", dict(radius=0.04, length=0.16), [2, 2, 1], "cylinder", (0.08, 0.08, 0.08)),
    ("capsule", dict(radius=0.03, length=0.12), [1, 1, 1], "capsule", (0.03, 0.03, 0.09)),
    ("cylinder", dict(radius=0.04, length=0.16), [1, 2, 1], "mesh", (0.04, 0.08, 0.08)),
    ("cone", dict(radius=0.04, length=0.1), [1, 1, 1], "mesh", (0.04, 0.04, 0.05)),
])
def test_primitives_have_physics_kind_and_scaled_size(shape, size, scale, kind, half):
    layer = place(scene_of(Body(id="b", shape=shape, size=size, scale=scale)))
    assert layer.items == [("b", kind)]
    tri = corners(layer, 0)
    assert np.allclose(np.abs(tri).reshape(-1, 3).max(axis=0), half, atol=1e-6)
    ends = layer.batch.lines[:, :6].reshape(-1, 3)
    assert np.allclose(np.abs(ends).max(axis=0), half, atol=1e-6)
    normals = layer.batch.sheer[::3, 3:6]
    assert np.all(np.einsum("ij,ij->i", normals, tri.mean(axis=1)) > 0)     # lit from outside


def test_each_convex_piece_is_its_own_part_and_the_hole_stays_open():
    scene = scene_of(Body(id="b", shape="mesh", asset="m", size={}))
    layer = place(scene)
    pieces = ShapeCache().shape(scene, scene.bodies["b"]).geoms
    assert layer.items == [("b", "mesh")] * 4
    for part, (_, points) in enumerate(pieces):
        drawn = np.unique(corners(layer, part).reshape(-1, 3).round(5), axis=0)
        assert np.allclose(drawn, np.unique(points.round(5), axis=0), atol=1e-6)
        assert np.count_nonzero(layer.batch.lines[:, -1] == part) == 12     # no face diagonals
    centres = np.vstack([corners(layer, i) for i in range(4)]).mean(axis=1)
    assert np.all(np.abs(centres[:, :2]).max(axis=1) > 0.029)
    colors = {tuple(layer.batch.lines[layer.batch.lines[:, -1] == i][0, 9:12]) for i in range(4)}
    assert len(colors) == 4


def test_detailed_hull_is_reduced_like_the_compiled_one():
    v = np.random.default_rng(1).normal(size=(600, 3))
    v *= 0.1 / np.linalg.norm(v, axis=1)[:, None]
    scene = scene_of(Body(id="b", shape="mesh", asset="m", size={}))
    scene.assets["m"] = MeshAsset("m", "Ball", v, ConvexHull(v).simplices)
    session = Session()
    session.replace_scene(scene)
    model = session.engine.m
    compiled = model.mesh_graph[model.mesh_graphadr[0]]         # number of hull vertices
    drawn = np.unique(corners(place(scene), 0).reshape(-1, 3), axis=0)
    assert len(drawn) == compiled <= MAX_HULL_VERTICES


def test_geometry_is_rebuilt_only_when_shapes_change():
    body = Body(id="b", shape="box", size=dict(x=0.1, y=0.1, z=0.1))
    scene = scene_of(body)
    layer = place(scene)
    batch = layer.batch
    body.position = [0.3, 0, 0]
    place(scene, layer)
    assert layer.batch is batch and np.allclose(batch.parts[0, 3, :3], [0.3, 0, 0])
    body.scale = [2, 1, 1]
    place(scene, layer)
    assert layer.batch is not batch and np.isclose(corners(layer, 0)[..., 0].max(), 0.1)


def test_bodies_that_do_not_collide_or_are_hidden_are_not_drawn():
    ball = dict(shape="sphere", size=dict(radius=0.05))
    layer = place(scene_of(Body(id="ghost", collides=False, **ball), Body(id="hidden", visible=False, **ball),
                           Body(id="b", **ball)))
    assert [b for b, _ in layer.items] == ["hidden", "b"]
    assert layer.batch.parts[:, 5, 0].tolist() == [0, 1]
    assert place(Scene(), layer).batch.empty


def test_view_menu_toggles_the_overlay(win):
    act = win.acts["show_collision_shapes"]
    view = next(a.menu() for a in win.menu_bar.actions() if a.text() == "&View")
    assert act in view.actions() and act.text() == "Show collision shapes"
    assert act.isCheckable() and not act.isChecked() and overlay(win) is None
    act.trigger()
    assert act.isChecked() and len(overlay(win).parts) == 1
    act.trigger()
    assert overlay(win) is None


def test_overlay_follows_assembly_edits_and_simulation(win):
    s = win.session
    win.acts["show_collision_shapes"].trigger()
    q = quat_from_z([1, 0, 0])
    with s.edit("Move") as scene:
        scene.bodies["ball"].position, scene.bodies["ball"].rotation = [0.1, 0.2, 0.5], list(q)
    m = overlay(win).parts[0]
    assert not s.simulating and np.allclose(m[3, :3], [0.1, 0.2, 0.5])
    assert np.allclose(m[2, :3], quat_rotate(q, [0, 0, 1]), atol=1e-6)
    revision = overlay(win).revision
    s.advance(0.2)
    batch = overlay(win)
    assert s.simulating and batch.revision == revision
    assert batch.parts[0, 3, 2] < 0.49 and np.allclose(batch.parts[0, 3, :3], s.pose("ball")[0], atol=1e-6)
