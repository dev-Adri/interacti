"""Persistence of drag-target origins: Scene.drag_changes travels in project.json like the rest of the document."""
import json
import zipfile

import numpy as np
import pytest

from interacti.io.project import ProjectError, load_project, save_project
from interacti.mathx import quat_from_z, quat_to_mat
from interacti.model import Body, Scene
from interacti.session import Session
from interacti.templates._build import named
from interacti.templates.hand import build_hand


def targets(scene):
    return {cid: (float(c.target), float(c.target2)) for cid, c in scene.constraints.items()}


def grip(session, body_id):
    p, q = session.engine.poses()[body_id]
    return p + quat_to_mat(q) @ [0.0, 0.0, 0.0]


def drag_finger(session, body_id, offset, seconds=0.4, hold=0.3):
    start = grip(session, body_id)
    session.begin_drag(body_id, start)
    n = round(seconds * 60)
    for i in range(n):
        session.move_drag(start + np.asarray(offset, float) * (i + 1) / n)
        session.advance(seconds / n)
    session.advance(hold)
    return start + np.asarray(offset, float)


def motor_arm():
    s = Scene()
    s.world.gravity_enabled = False
    arm = s.add_body(Body(id="arm", name="Arm", position=[0.1, 0, 1],
                          size={"x": 0.2, "y": 0.02, "z": 0.02}, mass=0.1))
    c = s.connect("hinge", None, arm.id, [0, 0, 1], quat_from_z([0, 1, 0]), id="pin", name="Pin",
                  drive="position", drive_gain=5.0, drive_max=2.0)
    return s, arm.id, c.id


def dragged_arm():
    session = Session()
    scene, arm, pin = motor_arm()
    scene.save_reference()
    session.replace_scene(scene)
    original = targets(session.scene)
    initial = {i: (np.array(p), np.array(q)) for i, (p, q) in
               ((i, session.scene.body_frame(i)) for i in session.scene.bodies)}
    session.advance(0.2)
    start = session.engine.poses()[arm][0]
    session.begin_drag(arm, start)
    session.move_drag(start + [0.02, 0, -0.06])
    session.advance(0.4)
    session.end_drag()
    assert targets(session.scene) != original
    assert session.scene.drag_changes
    return session, arm, pin, original, initial


def rewrite(src, dst, change):
    with zipfile.ZipFile(src) as z:
        content = {n: z.read(n) for n in z.namelist()}
    doc = json.loads(content["project.json"])
    change(doc)
    content["project.json"] = json.dumps(doc).encode()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in content.items():
            z.writestr(name, data)
    return dst


def test_bare_save_and_load_of_hand_after_drag(tmp_path):
    session = Session()
    scene = build_hand()
    scene.save_reference()
    session.replace_scene(scene)
    initial_scene = {i: (np.array(p), np.array(q)) for i, (p, q) in
                     ((i, session.scene.body_frame(i)) for i in session.scene.bodies)}
    initial_targets = targets(session.scene)

    session.advance(0.3)
    tip = named(session.scene.bodies, "Index distal").id
    before = grip(session, tip)
    drag_finger(session, tip, (-0.03, 0, -0.03))
    assert np.linalg.norm(grip(session, tip) - before) > 0.015
    session.end_drag()

    dragged_targets = targets(session.scene)
    changes = dict(session.scene.drag_changes)
    assert changes and dragged_targets != initial_targets

    path = tmp_path / "hand.interacti"
    save_project(session.scene, path)               # no Session.save, no extra zip pass
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert "drag_targets.json" not in z.namelist()
        assert "project.json" in z.namelist()
        doc = json.loads(z.read("project.json"))
        assert doc["scene"]["drag_changes"]

    loaded = load_project(path)
    assert loaded.drag_changes == changes
    assert targets(loaded) == dragged_targets
    assert loaded.to_dict() == session.scene.to_dict()

    resumed = Session()
    resumed.replace_scene(loaded)
    resumed.reset()
    assert targets(resumed.scene) == initial_targets
    assert resumed.scene.drag_changes == {}
    for i, (p, _q) in initial_scene.items():
        np.testing.assert_allclose(resumed.scene.body_frame(i)[0], p, atol=1e-6)


def test_drag_changes_survive_snapshots_undo_redo_and_autosave(tmp_path):
    session, arm, pin, original, _ = dragged_arm()
    dragged = targets(session.scene)
    changes = dict(session.scene.drag_changes)

    snap = session.scene.snapshot()
    assert snap.drag_changes == changes
    path = tmp_path / "autosave.interacti"
    save_project(snap, path)                        # what Autosave writes from a snapshot
    restored = load_project(path)
    assert restored.drag_changes == changes
    assert targets(restored) == dragged

    session.undo()
    assert targets(session.scene) == original
    assert session.scene.drag_changes == {}
    session.redo()
    assert targets(session.scene) == dragged
    assert session.scene.drag_changes == changes

    session.reset()
    assert targets(session.scene) == original
    assert session.scene.drag_changes == {}
    session.undo()
    assert targets(session.scene) == dragged
    assert session.scene.drag_changes == changes
    session.reset()
    assert targets(session.scene) == original
    assert session.scene.drag_changes == {}


def test_save_reference_clears_drag_changes(tmp_path):
    session, arm, pin, original, _ = dragged_arm()
    dragged = targets(session.scene)
    session.save_reference()
    assert session.scene.drag_changes == {}
    path = tmp_path / "ref.interacti"
    session.save(path)
    session.new()
    session.open(path)
    assert session.scene.drag_changes == {}
    assert targets(session.scene) == dragged
    session.reset()
    assert targets(session.scene) == dragged     # saved reference owns the pose, not the drag origin


def test_old_files_without_drag_changes_open(tmp_path):
    session, arm, pin, original, _ = dragged_arm()
    path = tmp_path / "current.interacti"
    session.save(path)
    old = rewrite(path, tmp_path / "old.interacti", lambda d: d["scene"].pop("drag_changes"))
    loaded = load_project(old)
    assert loaded.drag_changes == {}
    assert targets(loaded) == targets(session.scene)
    assert Scene.from_dict(Scene().to_dict()).drag_changes == {}


@pytest.mark.parametrize("change", [
    lambda d: d["scene"].update(drag_changes=[]),
    lambda d: d["scene"].update(drag_changes={"pin": 3}),
    lambda d: d["scene"].update(drag_changes={"pin": [[0, 0]]}),
    lambda d: d["scene"].update(drag_changes={"pin": [[0, 0], [0]]}),
    lambda d: d["scene"].update(drag_changes={"pin": [[0, "x"], [0, 0]]}),
    lambda d: d["scene"].update(drag_changes={"pin": [[True, 0], [0, 0]]}),
    lambda d: d["scene"].update(drag_changes={"pin": [[0, 0], [0, None]]}),
    lambda d: d["scene"].update(drag_changes={"pin": [[0, 0, 0], [0, 0]]}),
])
def test_malformed_drag_changes_are_refused(tmp_path, change):
    session, arm, pin, original, _ = dragged_arm()
    good = tmp_path / "good.interacti"
    session.save(good)
    with pytest.raises(ProjectError):
        load_project(rewrite(good, tmp_path / "bad.interacti", change))


def test_non_finite_drag_changes_cannot_be_saved_or_built(tmp_path):
    s = Scene()
    s.drag_changes["ghost"] = ((0.0, 0.0), (float("nan"), 1.0))
    with pytest.raises(ProjectError):
        save_project(s, tmp_path / "bad.interacti")
    base, _arm, pin = motor_arm()
    doc = base.to_dict()
    doc["drag_changes"] = {pin: [[0, 0], [float("inf"), 0]]}
    with pytest.raises(ValueError):
        Scene.from_dict(doc)
    doc["drag_changes"] = {pin: [[0, 0], [0, float("nan")]]}
    with pytest.raises(ValueError):
        Scene.from_dict(doc)
    assert not (tmp_path / "bad.interacti").exists()


def test_drag_changes_follow_constraint_lifecycle_and_ids():
    s, arm, pin = motor_arm()
    s.drag_changes[pin] = ((0.0, 0.0), (0.4, 0.0))
    copy = s.with_new_ids()
    new_pin = next(iter(copy.constraints))
    assert copy.drag_changes == {new_pin: ((0.0, 0.0), (0.4, 0.0))}
    copy.remove_constraint(new_pin)
    assert copy.drag_changes == {}
    target = Scene()
    target.merge(s)
    assert target.drag_changes == {pin: ((0.0, 0.0), (0.4, 0.0))}
