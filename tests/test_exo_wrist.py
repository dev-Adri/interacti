"""The exoskeleton example has a rigid wrist by default, while dragging its linkages still moves the fingers."""
import numpy as np
import pytest

from interacti.mathx import quat_to_mat
from interacti.physics.engine import PhysicsEngine
from interacti.templates._build import named
from interacti.templates.exo import build_exo_example


def run(scene, seconds=0.0):
    engine = PhysicsEngine()
    engine.load(scene)
    for _ in range(round(seconds / engine._h)):
        engine.step_once()
    return engine


def drag(engine, body_id, offset, seconds=0.4, hold=0.3, grab=None):
    start = engine.body_state(body_id).position.copy() if grab is None else np.asarray(grab, float)
    engine.begin_drag(body_id, start)
    n = round(seconds * 60)
    for i in range(n):
        engine.move_drag(start + np.asarray(offset, float) * (i + 1) / n)
        engine.step_once()
    for _ in range(round(hold / engine._h)):
        engine.step_once()
    engine.end_drag()
    return start


def pose(engine, body_id):
    state = engine.body_state(body_id)
    return state.position.copy(), state.rotation.copy()


def assert_same_pose(actual, expected, atol=1e-5):
    np.testing.assert_allclose(actual[0], expected[0], atol=atol)
    assert abs(float(np.dot(actual[1], expected[1]))) == pytest.approx(1.0, abs=atol)


def test_exo_wrist_is_fixed_and_keeps_its_resting_pose():
    s = build_exo_example()
    wrist = named(s.constraints, "Wrist")
    assert wrist.type == "fixed"
    assert not wrist.limited and not wrist.limited2
    assert wrist.drive == "off"
    assert not any(c.name.startswith("Wrist ") for c in s.controls.values())
    assert all(k in s.controls for preset in s.presets.values() for k in preset)
    p, q = s.world_frame(wrist, "a")
    np.testing.assert_allclose(p, s.world_frame(wrist, "b")[0], atol=1e-9)
    assert abs(float(np.dot(q, s.world_frame(wrist, "b")[1]))) == pytest.approx(1.0, abs=1e-9)

    palm, forearm = named(s.bodies, "Palm"), named(s.bodies, "Forearm")
    e = run(s, 0.5)
    assert_same_pose(pose(e, palm.id), (np.array(palm.position), np.array(palm.rotation)))
    assert_same_pose(pose(e, forearm.id), (np.array(forearm.position), np.array(forearm.rotation)))
    assert e.constraint_state(wrist.id).error < 1e-6
    assert not e.warnings


@pytest.mark.parametrize("part, offset", [("Index knuckle lever", (0.0, 0.04, 0.02)),
                                           ("Index middle joint push rod", (0.02, 0.0, 0.03))])
def test_dragging_exo_linkage_moves_fingers_but_not_the_wrist(part, offset):
    s = build_exo_example()
    e = run(s, 0.2)
    palm, forearm = named(s.bodies, "Palm").id, named(s.bodies, "Forearm").id
    linkage = named(s.bodies, part)
    rod = named(s.bodies, "Index knuckle push rod").id
    finger = named(s.bodies, "Index proximal").id
    assert linkage.group == "Exoskeleton"
    palm_before, forearm_before = pose(e, palm), pose(e, forearm)
    start = e.body_state(linkage.id).position.copy()
    rod_before, finger_before = e.body_state(rod).position.copy(), e.body_state(finger).position.copy()

    drag(e, linkage.id, offset)
    assert_same_pose(pose(e, palm), palm_before)
    assert_same_pose(pose(e, forearm), forearm_before)
    assert np.linalg.norm(e.body_state(linkage.id).position - start) > 0.004
    assert np.linalg.norm(e.body_state(rod).position - rod_before) > 0.004
    assert np.linalg.norm(e.body_state(finger).position - finger_before) > 0.004
    assert not e.warnings


def test_freed_wrist_is_mobile_and_preserves_the_resting_pose():
    from interacti.ui.inspector import change_type

    s = build_exo_example()
    palm = named(s.bodies, "Palm")
    wrist = named(s.constraints, "Wrist")
    before = (np.array(palm.position), np.array(palm.rotation))
    assert change_type(s, wrist, "universal") == []
    assert wrist.type == "universal"
    assert not wrist.limited and not wrist.limited2       # no stale wrist limits carried over
    assert wrist.drive == "off"
    e = run(s)
    assert_same_pose(pose(e, palm.id), before)
    state = e.body_state(palm.id)
    grip = state.position + quat_to_mat(state.rotation) @ [0.08, 0.0, 0.0]
    drag(e, palm.id, [0.0, 0.0, 0.06], grab=grip)
    assert abs(float(np.dot(e.body_state(palm.id).rotation, before[1]))) < 0.999
    assert not e.warnings
