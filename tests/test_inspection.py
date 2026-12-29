"""Gap, contact and overlap between visual meshes."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from interacti.inspection import CACHED, MAX_TRIANGLES, MeshInspector
from interacti.mathx import quat_axis_angle, quat_mul, quat_rotate
from interacti.model import Body, MeshAsset, Scene

PROTOTYPE = Path(os.environ.get("INTERACTI_TEST_PROTOTYPE", ""))


def body(shape="box", at=(0, 0, 0), turn=(1, 0, 0, 0), scale=(1, 1, 1), **size):
    size = size or {"x": 0.01, "y": 0.01, "z": 0.01}
    return Body(name=shape, shape=shape, size=size, position=list(at), rotation=list(turn), scale=list(scale))


def mesh_body(scene, mesh, name="part", at=(0, 0, 0)):
    scene.assets[name] = MeshAsset(name, name, np.array(mesh.vertices, float), np.array(mesh.faces, np.int32))
    return Body(name=name, shape="mesh", size={}, asset=name, position=list(at))


def cube(side, at=(0, 0, 0)):
    """Built in mm and scaled down: trimesh treats very small triangles as degenerate."""
    m = trimesh.creation.box((side * 1000,) * 3)
    return trimesh.Trimesh(m.vertices / 1000 + at, m.faces, process=False)


def joined(*meshes):
    offsets = np.cumsum([0] + [len(m.vertices) for m in meshes])
    return trimesh.Trimesh(np.concatenate([m.vertices for m in meshes]),
                           np.concatenate([m.faces + o for m, o in zip(meshes, offsets)]), process=False)


def check(a, b, scene=None):
    r = MeshInspector().check(scene or Scene(), a, b)
    assert r.distance >= 0 and (r.status == "clear" or r.distance == 0)
    return r


def test_gap_and_closest_points():
    r = check(body(), body(at=(0.015, 0.001, 0.002)))
    assert r.status == "clear" and r.distance == pytest.approx(0.005, abs=1e-9)
    assert r.point_a[0] == pytest.approx(0.005) and r.point_b[0] == pytest.approx(0.010)
    assert r.triangles_a == r.triangles_b == () and r.note == ""


def test_result_follows_the_live_pose_far_from_the_origin():
    turn, away = quat_axis_angle([1, 2, 3], 0.7), np.array([40.0, -25.0, 8.0])
    a = body(at=away, turn=turn)
    b = body(at=away + quat_rotate(turn, [0.0100005, 0, 0]), turn=turn)
    r = check(a, b)
    assert r.status == "clear" and r.distance == pytest.approx(5e-7, abs=1e-10)
    assert quat_rotate(turn, [1, 0, 0]) @ (np.array(r.point_a) - away) == pytest.approx(0.005, abs=1e-9)
    b.position = (away + quat_rotate(turn, [0.02, 0, 0])).tolist()
    assert check(a, b).distance == pytest.approx(0.01, abs=1e-9)


def test_turned_box_points_are_in_the_world():
    b = body(at=(0.02, 0, 0), turn=quat_mul(quat_axis_angle([0, 1, 0], 0.3), quat_axis_angle([0, 0, 1], np.pi / 4)))
    r = check(body(), b)
    assert np.linalg.norm(np.subtract(r.point_a, r.point_b)) == pytest.approx(r.distance, abs=1e-9)
    assert r.point_a[0] == pytest.approx(0.005) and 0.01 < r.point_b[0] < 0.02


@pytest.mark.parametrize("scale", [(2, 1, 1), (-2, 1, 1)])
def test_scale_including_mirrored(scale):
    assert check(body(scale=scale), body(at=(0.02, 0, 0))).distance == pytest.approx(0.005, abs=1e-9)
    assert check(body(scale=scale), body(at=(0.013, 0.001, 0.001))).status == "overlap"


@pytest.mark.parametrize("offset", [(0.01, 0, 0), (0.01, 0.003, 0.002), (0.01, 0.01, 0), (0.01 + 1e-9, 0, 0)])
def test_touching_is_contact_and_not_overlap(offset):
    r = check(body(), body(at=offset))
    assert r.status == "contact" and r.triangles_a and r.triangles_b
    assert r.point_a[0] == pytest.approx(0.005, abs=1e-8)


@pytest.mark.parametrize("other", [
    body(at=(0.0095, 0.001, 0.001)),
    body(),                                                     # coincident: every corner lies on the other surface
    body(at=(0.004, 0, 0)),                                     # flush sides
    body(x=0.05, y=0.004, z=0.004),                             # passes right through, no corner inside
    body(x=0.05, y=0.01, z=0.01, turn=quat_axis_angle([0, 0, 1], np.pi / 2)),
])
def test_proven_overlap(other):
    r = check(body(), other)
    assert r.status == "overlap" and r.triangles_a and r.triangles_b
    assert np.abs(r.point_a).max() <= 0.005 + 1e-9


def test_part_inside_a_solid_is_overlap_in_either_order():
    small, big = body(x=0.002, y=0.002, z=0.002), body()
    for a, b in ((small, big), (big, small)):
        r = check(a, b)
        assert r.status == "overlap" and "inside" in r.note
        assert bool(r.triangles_a) == (a is small) and bool(r.triangles_b) == (b is small)


def test_one_loose_piece_inside_a_solid():
    scene = Scene()
    r = check(mesh_body(scene, joined(cube(0.002), cube(0.02, (0.1, 0, 0)))), body(), scene)
    assert r.status == "overlap" and len(r.triangles_a) == 12


def test_cavity_is_free_space():
    scene, outer, inner = Scene(), cube(0.04), cube(0.02)
    flipped = trimesh.Trimesh(inner.vertices, inner.faces[:, ::-1], process=False)
    r = check(body(), mesh_body(scene, joined(outer, flipped), "hollow"), scene)
    assert r.status == "clear" and r.distance == pytest.approx(0.005, abs=1e-9)
    # A cavity facing the wrong way cannot be told from a solid piece.
    assert check(body(), mesh_body(scene, joined(outer, inner), "wrong"), scene).status == "contact"


def test_open_meshes_never_prove_overlap():
    scene, box = Scene(), cube(0.04)
    cup = mesh_body(scene, trimesh.Trimesh(box.vertices, box.faces[box.face_normals[:, 2] < 0.5], process=False), "cup")
    r = check(body(), cup, scene)
    assert r.status == "clear" and r.distance == pytest.approx(0.015, abs=1e-9) and "open mesh" in r.note
    sheet = mesh_body(scene, trimesh.Trimesh([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], [[0, 1, 2]], process=False), "sheet")
    r = check(cup, sheet, scene)
    assert r.status == "contact" and "not closed" in r.note


def test_unwelded_stl_corners_still_count_as_closed():
    scene, box = Scene(), cube(0.04)
    soup = trimesh.Trimesh(box.vertices[box.faces].reshape(-1, 3), np.arange(36).reshape(-1, 3), process=False)
    assert check(body(), mesh_body(scene, soup), scene).status == "overlap"


def test_facets_of_a_fitting_shaft_are_not_overlap():
    scene = Scene()
    plate = mesh_body(scene, trimesh.creation.annulus(r_min=0.01, r_max=0.02, height=0.01, sections=36), "plate")

    def shaft(radius):
        return body("cylinder", radius=radius, length=0.05, turn=quat_axis_angle([0, 0, 1], 0.05))
    r = check(plate, shaft(0.01), scene)
    assert r.status == "contact" and r.note
    r = check(plate, shaft(0.0098), scene)
    assert r.status == "clear" and 0 < r.distance <= 0.0002
    assert check(plate, shaft(0.0105), scene).status == "overlap"


@pytest.mark.parametrize("shape, size, half", [
    ("sphere", {"radius": 0.0005}, 0.0005), ("sphere", {"radius": 0.05}, 0.05),
    ("cylinder", {"radius": 0.002, "length": 0.01}, 0.005), ("capsule", {"radius": 0.002, "length": 0.01}, 0.007),
    ("cone", {"radius": 0.002, "length": 0.01}, 0.005)])
def test_every_primitive_including_tiny_ones(shape, size, half):
    r = check(body(shape, **size), body(at=(0, 0, half + 0.006)))
    assert r.status == "clear" and r.distance == pytest.approx(0.001, abs=1e-6)
    assert check(body(shape, **size), body(at=(0, 0, half + 0.004))).status == "overlap"


def test_highlight_is_limited():
    scene, ball = Scene(), trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    ball = trimesh.Trimesh(ball.vertices / 100, ball.faces, process=False)
    r = check(mesh_body(scene, ball, "one"), mesh_body(scene, ball, "two", at=(0.002, 0, 0)), scene)
    assert r.status == "overlap"
    assert 0 < len(r.triangles_a) <= MAX_TRIANGLES and np.shape(r.triangles_a)[1:] == (3, 3)
    assert np.linalg.norm(np.array(r.triangles_a).reshape(-1, 3), axis=1) == pytest.approx(0.01, abs=1e-6)


def test_search_trees_are_reused_until_the_shape_changes():
    inspector, a, b = MeshInspector(), body(), body(at=(0.02, 0, 0))
    inspector.check(Scene(), a, b)
    (tree,) = inspector._meshes.values()
    b.position = [0.03, 0, 0]
    inspector.check(Scene(), a, b)
    assert list(inspector._meshes.values()) == [tree]
    b.size = {"x": 0.02, "y": 0.01, "z": 0.01}
    assert inspector.check(Scene(), a, b).distance == pytest.approx(0.015, abs=1e-9)
    for i in range(CACHED + 4):
        b.size["x"] = 0.001 * (i + 1)
        inspector.check(Scene(), a, b)
    assert len(inspector._meshes) == CACHED


def test_problems_are_explained():
    scene, a = Scene(), body()
    with pytest.raises(ValueError, match="two different parts"):
        check(a, a)
    with pytest.raises(ValueError, match="missing"):
        check(a, Body(name="gone", shape="mesh", asset="gone"))
    with pytest.raises(ValueError, match="no surface"):
        check(a, mesh_body(scene, trimesh.Trimesh(np.eye(3), np.zeros((0, 3), int), process=False)), scene)
    with pytest.raises(ValueError, match="scale"):
        check(a, body(scale=(1, 0, 1)))
    with pytest.raises(ValueError, match="position"):
        check(a, body(at=(np.nan, 0, 0)))


def test_missing_fcl_is_explained(monkeypatch):
    monkeypatch.setitem(sys.modules, "fcl", None)
    with pytest.raises(ValueError, match="python-fcl"):
        check(body(), body(at=(0.02, 0, 0)))


def test_import_is_lazy():
    code = "import sys, interacti.inspection; assert not {'fcl', 'scipy', 'trimesh', 'PySide6'} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


@pytest.mark.skipif(not PROTOTYPE.is_file(), reason="INTERACTI_TEST_PROTOTYPE is not set to a project file")
def test_prototype():
    from interacti.io.project import load_project
    scene, inspector = load_project(PROTOTYPE), MeshInspector()
    a, b = (x for x in scene.bodies.values() if x.visible)
    assert inspector.check(scene, a, b).status in ("clear", "contact", "overlap")
    b.position = (np.array(b.position) + [1, 0, 0]).tolist()
    r = inspector.check(scene, a, b)
    assert r.status == "clear"
    assert np.linalg.norm(np.subtract(r.point_a, r.point_b)) == pytest.approx(r.distance, abs=1e-9)
