"""Exact CAD geometry: kept through import, refit and project files, and measured by OpenCASCADE."""
import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from interacti import cad_inspection as cad
from interacti.io import project
from interacti.io.importers import decompose_asset, import_file
from interacti.io.project import ProjectError, load_project, save_project
from interacti.mathx import matrix, quat_axis_angle
from interacti.model import Body, Scene

pytest.importorskip("OCP")


def _step(path, *shapes):
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
    writer = STEPControl_Writer()
    for s in shapes:
        writer.Transfer(s, STEPControl_StepModelType.STEPControl_AsIs)
    writer.Write(str(path))
    return path


def _box(x, y, z, at=(0, 0, 0)):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    return BRepPrimAPI_MakeBox(gp_Pnt(*map(float, at)), float(x), float(y), float(z)).Shape()


def _cylinder(r, h, at=(0, 0, 0)):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*map(float, at)), gp_Dir(0, 0, 1)), float(r), float(h)).Shape()


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Two 10 mm cylinders (radius 5) whose axes are 12 mm apart, after import, save and reload."""
    folder = tmp_path_factory.mktemp("cad")
    result = import_file(_step(folder / "pins.step", _cylinder(5, 10, (100, 0, 0)), _cylinder(5, 10, (112, 0, 0))))
    assert not result.warnings
    save_project(result.scene_part, folder / "pins.interacti")
    return load_project(folder / "pins.interacti")


def _bodies(scene, *offset):
    scene = scene.snapshot()
    a, b = scene.bodies.values()
    b.position = (np.array(b.position) + np.array(offset or (0, 0, 0)) * 1e-3).tolist()
    return scene, a, b


def _primitive(scene, shape, position, **size):
    return scene.add_body(Body(shape=shape, size=size, position=list(position)))


def test_known_gap_after_reload(pair):
    scene, a, b = _bodies(pair)
    assert cad.available(scene, a, b)
    r = cad.check(scene, a, b)
    # a faceted cylinder would miss this by micrometres
    assert (r.status, r.note) == ("clear", "") and r.distance == pytest.approx(2e-3, abs=1e-10)
    assert r.point_a[0] == pytest.approx(0.105, abs=1e-9) and r.point_b[0] == pytest.approx(0.107, abs=1e-9)
    assert r.triangles_a == r.triangles_b == ()


def test_overlap_after_reload_is_proven_inside_both(pair):
    scene, a, b = _bodies(pair, -3, 0, 0)       # 1 mm deep
    r = cad.check(scene, a, b)
    assert r.status == "overlap" and r.distance == 0
    for body in (a, b):
        assert np.linalg.norm(np.subtract(r.point_a, body.position)[:2]) < 5e-3
    # the highlighted surface of each body lies within the common lens
    for triangles in (r.triangles_a, r.triangles_b):
        t = np.array(triangles)
        assert t.shape[1:] == (3, 3) and t[..., 0].min() > 0.104 - 1e-6 and t[..., 0].max() < 0.105 + 1e-6


def test_touching_is_contact_not_overlap(pair):
    scene, a, b = _bodies(pair, -2, 0, 0)       # along a line
    r = cad.check(scene, a, b)
    assert (r.status, r.distance) == ("contact", 0)
    scene, a, b = _bodies(pair, -12, 0, 10)     # flat on top of each other
    r = cad.check(scene, a, b)
    assert (r.status, r.distance) == ("contact", 0)
    t = np.array(r.triangles_a)
    assert np.allclose(t[..., 2], 0.01, atol=1e-9)
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
    assert area == pytest.approx(np.pi * 25e-6, rel=0.02)


def test_rotation_and_scale_are_applied(pair):
    scene, a, b = _bodies(pair)
    a.position, b.position = [5.0, -3.0, 2.0], [5.03, -3.0, 2.0]
    a.scale = [2.0, 2.0, 2.0]                   # radius 10
    b.rotation = quat_axis_angle([0, 1, 0], np.pi / 2).tolist()     # its 10 mm axis now runs along X
    assert cad.check(scene, a, b).distance == pytest.approx(0.030 - 0.010 - 0.005, abs=1e-9)
    b.scale = [1.0, 1.0, 3.0]                   # uneven, in the body's own axes: 30 mm long
    r = cad.check(scene, a, b)
    assert r.status == "clear" and r.distance == pytest.approx(0.030 - 0.010 - 0.015, abs=1e-8)


def test_native_shapes(pair):
    scene, a, _ = _bodies(pair)
    x, y, z = a.position
    ball = _primitive(scene, "sphere", (x, y + 0.02, z), radius=0.004)
    assert cad.check(scene, a, ball).distance == pytest.approx(0.011, abs=1e-9)
    inside = _primitive(scene, "sphere", (x, y, z), radius=0.001)
    assert cad.check(scene, a, inside).status == "overlap"
    for shape, size, top in (("box", dict(x=0.01, y=0.01, z=0.02), 0.01), ("capsule", dict(radius=0.002, length=0.02), 0.012),
                             ("cone", dict(radius=0.004, length=0.02), 0.01), ("cylinder", dict(radius=0.004, length=0.02), 0.01)):
        body = _primitive(scene, shape, (x, y, z - 0.03), **size)
        assert cad.check(scene, a, body).distance == pytest.approx(0.03 - 0.005 - top, abs=1e-9), shape
    cone = _primitive(scene, "cone", (0, 0, 0.1), radius=0.01, length=0.02)
    for z, status in ((0.109, "clear"), (0.092, "overlap")):       # the tip points up, the base is below
        block = _primitive(scene, "box", (0.008, 0, z), x=0.002, y=0.002, z=0.002)
        assert cad.check(scene, cone, block).status == status


def test_part_inside_a_hole_is_clear(tmp_path):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    plate = BRepAlgoAPI_Cut(_box(40, 40, 10, (-20, -20, 0)), _cylinder(6, 10)).Shape()
    scene = import_file(_step(tmp_path / "hole.step", plate, _cylinder(5, 10))).scene_part
    r = cad.check(scene, *scene.bodies.values())
    assert r.status == "clear" and r.distance == pytest.approx(1e-3, abs=1e-9)


def test_brep_matches_the_mesh_in_local_space(tmp_path):
    from interacti.io import _brep
    path = _step(tmp_path / "two.step", _box(10, 20, 30, (50, 0, 0)), _box(5, 5, 5, (0, 80, 0)))
    for options in ({}, {"split": False}, {"up": "y"}):
        scene = import_file(path, **options).scene_part
        assert len(scene.assets) == (1 if options == {"split": False} else 2)
        for asset in scene.assets.values():
            (tmp_path / "x.brep").write_bytes(asset.brep)
            box = _brep.bounds(_brep.read(str(tmp_path / "x.brep")))
            lo, hi = box.CornerMin(), box.CornerMax()
            assert np.allclose([lo.X(), lo.Y(), lo.Z()], asset.vertices.min(0) * 1e3, atol=1e-3)
            assert np.allclose([hi.X(), hi.Y(), hi.Z()], asset.vertices.max(0) * 1e3, atol=1e-3)


def test_brep_file_unit_is_baked_in(tmp_path):
    from OCP.BRepTools import BRepTools
    path = tmp_path / "ball.brep"
    BRepTools.Write_s(_cylinder(1, 2), str(path))
    scene = import_file(path, unit="cm").scene_part
    a, = scene.bodies.values()
    other = _primitive(scene, "box", (a.position[0] + 0.05, *a.position[1:]), x=0.02, y=0.02, z=0.02)
    assert cad.check(scene, a, other).distance == pytest.approx(0.05 - 0.01 - 0.01, abs=1e-9)


def test_refit_keeps_the_cad_shape(pair):
    asset = next(iter(pair.assets.values()))
    assert asset.brep and decompose_asset(asset).brep == asset.brep


def test_meshes_are_not_cad(pair, tmp_path):
    import trimesh
    trimesh.creation.box((10, 10, 10)).export(tmp_path / "box.stl")
    scene, a, _ = _bodies(pair)
    scene.merge(import_file(tmp_path / "box.stl").scene_part)
    stl = list(scene.bodies.values())[-1]
    assert scene.assets[stl.asset].brep == b""
    assert not cad.available(scene, a, stl) and not cad.available(scene, stl, a)
    with pytest.raises(ValueError, match="no exact CAD geometry"):
        cad.check(scene, a, stl)


def test_damaged_cad_data_is_a_readable_error(pair):
    from dataclasses import replace
    good = next(iter(pair.assets.values()))
    for data in (b"garbage", good.brep[:len(good.brep) // 2], good.brep[:200] + b"\xff" * 400 + good.brep[600:]):
        scene, a, b = _bodies(pair)
        scene.assets[a.asset] = replace(scene.assets[a.asset], brep=data)
        with pytest.raises(ValueError, match="could not be measured exactly"):
            cad.check(scene, a, b)


def _rewrite(source, target, change):
    with zipfile.ZipFile(source) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    document = json.loads(entries["project.json"])
    change(document, entries)
    entries["project.json"] = json.dumps(document).encode()
    with zipfile.ZipFile(target, "w") as z:
        for n, data in entries.items():
            z.writestr(n, data)
    return target


def test_project_compatibility_and_limits(pair, tmp_path, monkeypatch):
    path = tmp_path / "new.interacti"
    save_project(pair, path)

    def older(document, entries):
        for a in document["assets"]:
            del entries[a.pop("brep")]
    old = load_project(_rewrite(path, tmp_path / "old.interacti", older))
    assert all(a.brep == b"" for a in old.assets.values())
    assert not cad.available(old, *old.bodies.values())

    def missing(document, entries):
        del entries[document["assets"][0]["brep"]]
    with pytest.raises(ProjectError, match="CAD shape .* missing"):
        load_project(_rewrite(path, tmp_path / "missing.interacti", missing))

    monkeypatch.setattr(project, "MAX_BREP", 100)
    with pytest.raises(ProjectError, match="unreasonable size"):
        load_project(path)
    with pytest.raises(ProjectError, match="too large"):
        save_project(pair, path)


def test_module_does_not_load_opencascade():
    code = ("import sys, interacti.cad_inspection, interacti.io.project; "
            "assert not [m for m in sys.modules if m.startswith(('OCP', 'PySide'))]")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_transform_matches_the_model(pair):
    """The witness of an uneven, rotated overlap maps back into both unit shapes."""
    scene = Scene()
    a = _primitive(scene, "sphere", (0.2, 0.1, 0), radius=0.01)
    a.scale, a.rotation = [1.0, 3.0, 1.0], quat_axis_angle([0, 0, 1], 0.7).tolist()
    tip = matrix(a.position, a.rotation, a.scale) @ [0, 0.01, 0, 1]
    b = _primitive(scene, "sphere", tip[:3], radius=0.002)
    r = cad.check(scene, a, b)
    assert r.status == "overlap"
    for body in (a, b):
        local = np.linalg.inv(matrix(body.position, body.rotation, body.scale)) @ [*r.point_a, 1]
        assert np.linalg.norm(local[:3]) < body.size["radius"]
