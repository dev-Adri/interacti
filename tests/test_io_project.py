import csv
import io
import json
import os
import stat
import zipfile

import numpy as np
import pytest
import trimesh

from interacti.io import project
from interacti.io.export import export_motion_csv, export_scene_glb
from interacti.io.importers import import_file
from interacti.io.project import ProjectError, load_project, save_project
from interacti.mathx import quat_axis_angle
from interacti.model import SHAPE_DEFAULTS, Body, Coupling, MeshAsset, PoseControl, Scene


@pytest.fixture
def scene():
    s = Scene(name="Prüfstand \"1\"", notes="line 1\nline 2 ✓")
    s.world.gravity, s.world.length_unit, s.world.timestep = 1.62, "in", 0.001
    for i, shape in enumerate(SHAPE_DEFAULTS):
        if shape != "mesh":
            s.add_body(Body(name=shape, shape=shape, size=dict(SHAPE_DEFAULTS[shape]), position=[i * 0.3, 0.1 / 3, 0.5],
                            rotation=quat_axis_angle([1, 2, 3], 0.7).tolist(), color=[0.1, 0.2, 0.3, 0.5], group="A/B"))
    m = trimesh.creation.torus(0.05, 0.01)
    half = trimesh.creation.box((0.1, 0.1, 0.1))
    v = np.array(m.vertices) + 1 / 3
    asset = MeshAsset("mesh_1", "Ring", v, np.array(m.faces, np.int32), "ring.stl",
                      [(np.array(half.vertices), np.array(half.faces, np.int32)), (np.array(half.vertices) + 0.1, np.array(half.faces, np.int32))])
    s.assets[asset.id] = asset
    s.assets["unused"] = MeshAsset("unused", "Unused", v, asset.faces)
    s.assets["../odd id"] = MeshAsset("../odd id", "Odd", v * 2, asset.faces)
    s.add_body(Body(name="ring", shape="mesh", size={}, asset="mesh_1", scale=[1, 2, 0.5], motion="static"))
    s.add_body(Body(name="odd", shape="mesh", size={}, asset="../odd id"))
    ids = list(s.bodies)
    hinge = s.connect("hinge", ids[0], ids[1], [0.1, 0.2, 0.3], limited=True, lower=-1.0, upper=0.123456789012345)
    uni = s.connect("universal", None, ids[2], [0, 0, 1], drive="position", target2=0.3)
    s.connect("spring", ids[3], ids[4], [0, 0, 0], stiffness=1e5)
    cpl = Coupling(leader=hinge.id, follower=uni.id, follower_axis=1, ratio=-2 / 3)
    s.couplings[cpl.id] = cpl
    ctl = PoseControl(name="Close", channels=[{"constraint": hinge.id, "axis": 0, "at0": 0.0, "at1": 1.1}])
    s.controls[ctl.id] = ctl
    s.presets = {"Fist": {ctl.id: 0.75}}
    s.exclusions = [[ids[0], ids[2]]]
    s.validate()
    return s


def test_lossless_round_trip(scene, tmp_path):
    p = tmp_path / "bench.interacti"
    save_project(scene, p)
    back = load_project(p)
    assert back.to_dict() == scene.to_dict()
    assert set(back.assets) == {"mesh_1", "../odd id"}
    for key, b in back.assets.items():
        a = scene.assets[key]
        assert (a.id, a.name, a.source, len(a.hulls)) == (b.id, b.name, b.source, len(b.hulls))
        for x, y in [(a.vertices, b.vertices), (a.faces, b.faces), *(pair for h, k in zip(a.hulls, b.hulls) for pair in zip(h, k))]:
            assert x.dtype == y.dtype and np.array_equal(x, y)
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None and len(z.namelist()) == 3
        assert json.loads(z.read("project.json"))["app_version"]
    save_project(back, p)
    assert load_project(p).to_dict() == scene.to_dict()
    save_project(Scene(), p)
    assert load_project(p).to_dict() == Scene().to_dict()


def test_trusted_hulls_are_stored_and_off_in_older_projects(scene, tmp_path):
    p, old = tmp_path / "new.interacti", tmp_path / "old.interacti"
    scene.assets["mesh_1"].trust_hulls = True
    save_project(scene, p)
    assert {k: a.trust_hulls for k, a in load_project(p).assets.items()} == {"mesh_1": True, "../odd id": False}
    with zipfile.ZipFile(p) as z, zipfile.ZipFile(old, "w") as out:
        for n in z.namelist():
            data = z.read(n)
            if n == "project.json":
                d = json.loads(data)
                for a in d["assets"]:
                    del a["trust_hulls"]
                data = json.dumps(d)
            out.writestr(n, data)
    assert not any(a.trust_hulls for a in load_project(old).assets.values())


def test_numpy_values_are_stored(tmp_path):
    s = Scene()
    s.add_body(Body(position=np.array([1.0, 2, 3]), mass=np.float32(0.5)))
    save_project(s, tmp_path / "n.interacti")
    b, = load_project(tmp_path / "n.interacti").bodies.values()
    assert b.position == [1, 2, 3] and b.mass == 0.5


def test_imported_file_round_trips(tmp_path):
    trimesh.creation.box((10, 20, 30)).export(tmp_path / "b.stl")
    s = Scene()
    s.merge(import_file(tmp_path / "b.stl", decompose=True).scene_part)
    save_project(s, tmp_path / "p.interacti")
    back = load_project(tmp_path / "p.interacti")
    assert back.to_dict() == s.to_dict() and len(next(iter(back.assets.values())).hulls) == 1


def test_failed_save_keeps_the_old_file(scene, tmp_path, monkeypatch):
    p = tmp_path / "a.interacti"
    save_project(scene, p)
    before = p.read_bytes()
    body = next(iter(scene.bodies.values()))
    body.mass = float("nan")
    with pytest.raises(ProjectError):
        save_project(scene, p)
    body.mass = 1.0
    scene.world.gravity = float("inf")
    with pytest.raises(ProjectError):
        save_project(scene, p)
    scene.world.gravity = 9.81
    with monkeypatch.context() as m:
        def broken(a):
            raise OSError(28, "No space left on device")
        m.setattr(project, "_asset_bytes", broken)
        with pytest.raises(ProjectError, match="No space"):
            save_project(scene, p)
    with monkeypatch.context() as m:
        m.setattr(project.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
        with pytest.raises(ProjectError, match="Permission"):
            save_project(scene, p)
    assert p.read_bytes() == before and os.listdir(tmp_path) == ["a.interacti"]
    with pytest.raises(ProjectError):
        save_project(scene, tmp_path / "no" / "such" / "dir.interacti")


def test_save_keeps_permissions_and_symlinks(scene, tmp_path):
    p = tmp_path / "real.interacti"
    save_project(scene, p)
    assert stat.S_IMODE(p.stat().st_mode) & 0o600 == 0o600
    p.chmod(0o640)
    (tmp_path / "link.interacti").symlink_to(p)
    save_project(scene, tmp_path / "link.interacti")
    assert (tmp_path / "link.interacti").is_symlink() and stat.S_IMODE(p.stat().st_mode) == 0o640


# -- hostile and damaged files -------------------------------------------------------------------------
def rewrite(src, dst, change=None, files=None, extra=None):
    with zipfile.ZipFile(src) as z:
        content = {n: z.read(n) for n in z.namelist()}
    if change:
        d = json.loads(content["project.json"])
        change(d)
        content["project.json"] = json.dumps(d).encode()
    content.update(files or {})
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in [*content.items(), *(extra or {}).items()]:
            if data is not None:
                z.writestr(n, data)
    return dst


def test_damaged_files(scene, tmp_path):
    good = tmp_path / "good.interacti"
    save_project(scene, good)
    bad = tmp_path / "bad.interacti"
    data = good.read_bytes()
    for blob in (b"", b"nonsense", data[: len(data) // 2], data[:-30]):
        bad.write_bytes(blob)
        with pytest.raises(ProjectError):
            load_project(bad)
    flipped = bytearray(data)
    flipped[len(data) // 2] ^= 0xFF
    bad.write_bytes(flipped)
    with pytest.raises(ProjectError):
        load_project(bad)
    with pytest.raises(ProjectError, match="does not exist"):
        load_project(tmp_path / "missing.interacti")
    with pytest.raises(ProjectError):
        load_project(tmp_path)
    with pytest.raises(ProjectError, match="not an Interacti"):
        load_project(rewrite(good, bad, files={"project.json": None}))
    with pytest.raises(ProjectError, match="newer"):
        load_project(rewrite(good, bad, lambda d: d.update(format_version=99)))
    with pytest.raises(ProjectError):
        load_project(rewrite(good, bad, files={"meshes/mesh_1.npz": None}))


@pytest.mark.parametrize("change", [
    lambda d: d.update(scene=[]), lambda d: d.update(format="other"), lambda d: d.update(format_version="1"),
    lambda d: d["scene"]["bodies"][0].update(position=[1, 2]), lambda d: d["scene"]["bodies"][0].update(mass="heavy"),
    lambda d: d["scene"]["bodies"][0].update(mass=-1), lambda d: d["scene"]["bodies"][0].update(size={"x": 1}),
    lambda d: d["scene"]["bodies"][0].update(mass=float("nan")), lambda d: d["scene"]["bodies"][0].update(shape="blob"),
    lambda d: d["scene"]["bodies"][1].update(id=d["scene"]["bodies"][0]["id"]), lambda d: d["scene"]["bodies"][0].pop("id"),
    lambda d: d["scene"]["constraints"][0].update(body_a="ghost"), lambda d: d["scene"]["constraints"][0].update(limited="yes"),
    lambda d: d["scene"]["couplings"][0].update(leader="ghost"), lambda d: d["scene"]["world"].update(gravity=None),
    lambda d: d["scene"]["controls"][0]["channels"][0].pop("at1"), lambda d: d["scene"].update(exclusions=[["a"]]),
    lambda d: d["scene"].update(presets={"x": 3}), lambda d: d.update(assets=[]), lambda d: d["assets"][0].update(hulls=7),
])
def test_invalid_content(scene, tmp_path, change):
    good = tmp_path / "good.interacti"
    save_project(scene, good)
    with pytest.raises(ProjectError) as e:
        load_project(rewrite(good, tmp_path / "bad.interacti", change))
    assert len(str(e.value)) > 15


def npz(**arrays):
    b = io.BytesIO()
    np.savez(b, **arrays)
    return b.getvalue()


def test_malicious_archives(scene, tmp_path, monkeypatch):
    good, bad = tmp_path / "good.interacti", tmp_path / "bad.interacti"
    save_project(scene, good)
    for name in ("../evil.txt", "/etc/evil", "meshes/../../evil", "C:\\evil", "..\\evil"):
        with pytest.raises(ProjectError, match="unsafe"):
            load_project(rewrite(good, bad, extra={name: b"x"}))
    # pickled objects must never be executed
    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return os.mkdir, (str(marker),)
    with pytest.raises(ProjectError):
        load_project(rewrite(good, bad, files={"meshes/mesh_1.npz": npz(vertices=np.array([Evil()], object), faces=np.zeros((1, 3), int))}))
    assert not marker.exists()
    v = np.zeros((3, 3))
    for arrays in (dict(vertices=v, faces=np.array([[0, 1, 9]])), dict(vertices=v * np.nan, faces=np.array([[0, 1, 2]])),
                   dict(vertices=v[:, :2], faces=np.array([[0, 1, 2]])), dict(vertices=v)):
        with pytest.raises(ProjectError):
            load_project(rewrite(good, bad, files={"meshes/mesh_1.npz": npz(**arrays)}))
    monkeypatch.setattr(project, "MAX_JSON", 10_000_000)
    with pytest.raises(ProjectError, match="unreasonable"):
        load_project(rewrite(good, bad, files={"project.json": b" " * 11_000_000}))
    monkeypatch.setattr(project, "MAX_TOTAL", 20_000_000)
    with pytest.raises(ProjectError, match="unreasonable"):
        load_project(rewrite(good, bad, extra={"meshes/bomb.npz": b"\0" * 21_000_000}))
    # the same, hidden in a compressed inner archive
    b = io.BytesIO()
    np.savez_compressed(b, vertices=np.zeros((1_000_000, 3)), faces=np.zeros((1, 3), int))
    with pytest.raises(ProjectError, match="unreasonable"):
        load_project(rewrite(good, bad, files={"meshes/mesh_1.npz": b.getvalue()}))


# -- exports -----------------------------------------------------------------------------------------
def test_glb_export_reimports_in_place(scene, tmp_path):
    from interacti.geometry import body_bounds
    hidden = next(iter(scene.bodies.values()))
    hidden.visible = False
    p = tmp_path / "out.glb"
    export_scene_glb(scene, p)
    r = import_file(p)
    parts = {b.name: b for b in r.scene_part.bodies.values()}
    visible = [b for b in scene.bodies.values() if b.visible]
    assert list(parts) == [b.name for b in visible]
    for b in visible:
        got = r.scene_part.assets[parts[b.name].asset].vertices + parts[b.name].position
        np.testing.assert_allclose([got.min(0), got.max(0)], body_bounds(scene, b), atol=1e-6)
        np.testing.assert_allclose(parts[b.name].color, b.color, atol=1e-6)
    t = trimesh.load(p)     # an independent reader agrees (Y-up)
    lo, hi = r.bounds_m
    np.testing.assert_allclose(t.bounds, [[lo[0], lo[2], -hi[1]], [hi[0], hi[2], -lo[1]]], atol=1e-6)
    with pytest.raises(ValueError):
        export_scene_glb(Scene(), p)


def test_csv_export(tmp_path):
    p = tmp_path / "m.csv"
    export_motion_csv([{"time": 0.0, "angle, deg": 1.5}, {"time": 0.1, "extra": "ü"}], p)
    assert list(csv.reader(p.open(encoding="utf-8"))) == [["time", "angle, deg", "extra"], ["0.0", "1.5", ""], ["0.1", "", "ü"]]
    export_motion_csv(iter([["t", "x"], [1, 2]]), p)
    assert p.read_bytes() == b"t,x\r\n1,2\r\n"
