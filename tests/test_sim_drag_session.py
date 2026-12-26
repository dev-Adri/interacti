"""Live physics dragging through Session: motor targets, pause/stop, saving and independent Reset."""
import numpy as np
import pytest

from interacti.mathx import quat_from_z, quat_to_mat
from interacti.model import Body, Scene
from interacti.session import Session
from interacti.templates._build import named
from interacti.templates.hand import build_hand


def scene_poses(session):
    return {i: (np.array(p, dtype=float), np.array(q, dtype=float))
            for i, (p, q) in ((i, session.scene.body_frame(i)) for i in session.scene.bodies)}


def engine_poses(session):
    return {i: (np.array(p), np.array(q)) for i, (p, q) in session.engine.poses().items()}


def assert_poses(a, b, atol=1e-6):
    assert a.keys() == b.keys()
    for i in a:
        np.testing.assert_allclose(a[i][0], b[i][0], atol=atol)
        assert abs(float(np.dot(a[i][1], b[i][1]))) == pytest.approx(1.0, abs=max(1e-9, atol))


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
    """A motorised arm with no gravity, so its target alone decides where it rests."""
    s = Scene()
    s.world.gravity_enabled = False
    arm = s.add_body(Body(id="arm", name="Arm", position=[0.1, 0, 1], size={"x": 0.2, "y": 0.02, "z": 0.02}, mass=0.1))
    c = s.connect("hinge", None, arm.id, [0, 0, 1], quat_from_z([0, 1, 0]), id="pin", name="Pin",
                  drive="position", drive_gain=5.0, drive_max=2.0)
    return s, arm.id, c.id


# -- the hand through all session flows -------------------------------------------------------------------
def test_dragging_a_finger_holds_where_released_across_session_flows(tmp_path):
    session = Session()
    scene = build_hand()
    scene.save_reference()
    session.replace_scene(scene)
    initial_scene = scene_poses(session)
    initial_targets = targets(session.scene)

    session.advance(0.3)
    initial_run = engine_poses(session)
    tip = named(session.scene.bodies, "Index distal").id
    before = grip(session, tip)
    drag_finger(session, tip, (-0.03, 0, -0.03))
    assert np.linalg.norm(grip(session, tip) - before) > 0.015
    session.end_drag()

    # Releasing writes the yielded motor targets into the scene as an undoable edit.
    assert session.undo_label == "Drag"
    dragged_targets = targets(session.scene)
    assert dragged_targets != initial_targets
    assert session.engine.drag_line is None
    released = engine_poses(session)

    # Parameter edits must not restore the old targets and pull the finger back.
    with session.edit("Friction") as s:
        s.world.ground_friction = 0.5
    session.advance(0.2)
    session.pause()
    assert_poses(released, engine_poses(session), atol=0.003)

    # Pausing keeps it there; resuming continues from the new targets.
    session.play()
    session.advance(0.2)
    session.pause()
    assert_poses(released, engine_poses(session), atol=0.003)

    # Stop preserves the current pose and the dragged targets.
    session.stop()
    stopped = engine_poses(session)
    assert not session.simulating
    assert_poses(stopped, scene_poses(session))
    assert targets(session.scene) == dragged_targets
    session.step()
    session.advance(0.2)
    assert_poses(stopped, engine_poses(session), atol=0.003)

    # Saving and opening preserves the pose and targets, and playing on does not jump back.
    saved_pose = engine_poses(session)
    path = tmp_path / "dragged.interacti"
    session.save(path)
    session.new()
    session.open(path)
    assert not session.simulating
    assert targets(session.scene) == dragged_targets
    assert_poses(saved_pose, scene_poses(session))
    session.advance(0.2)
    assert_poses(saved_pose, engine_poses(session), atol=0.003)

    # Reset is independent of the dragged motor targets: the original reference comes back and stays.
    session.reset()
    assert not session.simulating
    assert targets(session.scene) == initial_targets
    assert_poses(initial_scene, scene_poses(session))
    session.advance(0.3)
    assert_poses(initial_run, engine_poses(session), atol=0.003)


def test_reset_during_a_first_run_clears_dragged_targets_too():
    session = Session()
    scene = build_hand()
    session.replace_scene(scene)
    original_pose = scene_poses(session)
    original_targets = targets(session.scene)
    session.advance(0.25)
    tip = named(session.scene.bodies, "Index distal").id
    drag_finger(session, tip, (-0.03, 0, -0.03), seconds=0.3, hold=0.1)
    session.end_drag()
    assert targets(session.scene) != original_targets

    session.reset()
    assert not session.simulating
    assert targets(session.scene) == original_targets
    assert_poses(original_pose, scene_poses(session))
    before = engine_poses(session)
    session.advance(0.3)
    assert_poses(before, engine_poses(session), atol=0.003)


# -- undo / redo around drag, pause, stop and reset -------------------------------------------------------
def test_pause_ends_an_active_drag_and_undo_redo_targets():
    session = Session()
    scene, arm, pin = motor_arm()
    session.replace_scene(scene)
    session.advance(0.2)
    original = targets(session.scene)
    before = session.engine.constraint_state(pin).value

    session.play()
    start = session.engine.poses()[arm][0]
    session.begin_drag(arm, start)
    session.move_drag(start + [0.02, 0, -0.06])
    session.advance(0.4)
    session.pause()                                     # releases the drag and commits its targets
    assert session.engine.drag_line is None and session.paused
    assert session.undo_label == "Drag"
    dragged = targets(session.scene)
    assert dragged != original
    released = session.engine.constraint_state(pin).value
    assert abs(released - before) > 0.3

    session.advance(0.3)
    assert session.engine.constraint_state(pin).value == pytest.approx(released, abs=0.01)

    session.undo()
    assert targets(session.scene) == original
    session.redo()
    assert targets(session.scene) == dragged
    session.advance(0.3)
    assert session.engine.constraint_state(pin).value == pytest.approx(released, abs=0.02)


def test_stop_with_an_active_drag_keeps_pose_and_targets_as_one_undo_step():
    session = Session()
    scene, arm, pin = motor_arm()
    session.replace_scene(scene)
    session.advance(0.2)
    original = targets(session.scene)

    start = session.engine.poses()[arm][0]
    session.begin_drag(arm, start)
    session.move_drag(start + [0.02, 0, -0.06])
    session.advance(0.4)
    session.stop()
    stopped = scene_poses(session)
    dragged = targets(session.scene)
    assert not session.simulating and dragged != original
    assert_poses(engine_poses(session), stopped)

    session.undo()                                      # takes back stop and drag together
    assert targets(session.scene) == original
    session.redo()
    assert targets(session.scene) == dragged
    assert_poses(stopped, scene_poses(session))


def test_undo_redo_stop_and_reset_after_a_released_drag():
    session = Session()
    scene, arm, pin = motor_arm()
    scene.save_reference()
    session.replace_scene(scene)
    initial_scene = scene_poses(session)
    original = targets(session.scene)
    session.advance(0.2)

    start = session.engine.poses()[arm][0]
    session.begin_drag(arm, start)
    session.move_drag(start + [0.02, 0, -0.06])
    session.advance(0.4)
    session.end_drag()
    dragged = targets(session.scene)
    assert dragged != original
    session.stop()
    stopped = scene_poses(session)
    assert session.undo_label == "Simulation"

    session.reset()
    assert targets(session.scene) == original
    assert_poses(initial_scene, scene_poses(session))
    assert session.undo_label == "Reset pose"

    session.undo()                                      # back to the stopped dragged pose
    assert targets(session.scene) == dragged
    assert_poses(stopped, scene_poses(session))
    session.reset()                                     # reset works again after undo
    assert targets(session.scene) == original
    assert_poses(initial_scene, scene_poses(session))
    assert session.redo_label is None                   # a new reset clears the redo branch

    # Undoing the stop then the drag edit restores the pre-run document, and redo brings both back.
    again = Session()
    scene2, arm2, pin2 = motor_arm()
    scene2.save_reference()
    again.replace_scene(scene2)
    initial2 = scene_poses(again)
    original2 = targets(again.scene)
    again.advance(0.2)
    start2 = again.engine.poses()[arm2][0]
    again.begin_drag(arm2, start2)
    again.move_drag(start2 + [0.02, 0, -0.06])
    again.advance(0.4)
    again.end_drag()
    dragged2 = targets(again.scene)
    released2 = engine_poses(again)
    again.stop()
    stopped2 = scene_poses(again)
    again.undo()                                        # undo the stop; the drag edit remains
    assert targets(again.scene) == dragged2
    assert_poses(initial2, scene_poses(again))
    again.undo()                                        # undo the drag edit
    assert targets(again.scene) == original2
    again.redo()
    assert targets(again.scene) == dragged2
    again.redo()
    assert_poses(stopped2, scene_poses(again))
    assert_poses(released2, engine_poses(again), atol=0.003)


def test_reset_during_a_run_with_existing_reference_never_snaps_back_to_drag():
    session = Session()
    scene, arm, pin = motor_arm()
    scene.save_reference()
    session.replace_scene(scene)
    original = targets(session.scene)
    reference = scene_poses(session)
    session.advance(0.2)

    start = session.engine.poses()[arm][0]
    session.begin_drag(arm, start)
    session.move_drag(start + [0.02, 0, -0.06])
    session.advance(0.4)
    session.end_drag()
    released_target = targets(session.scene)[pin]
    assert released_target != original[pin]
    dragged_pose = engine_poses(session)

    session.reset()                                     # still simulating, bodies were at the reference in the scene
    assert not session.simulating
    assert targets(session.scene) == original
    assert_poses(reference, scene_poses(session))
    session.advance(0.2)
    assert session.engine.constraint_state(pin).value == pytest.approx(0.0, abs=0.02)
    assert abs(session.engine.constraint_state(pin).value) < 1e-6 * max(1.0, abs(dragged_pose[arm][0][2]))


def test_parameter_edit_during_an_active_drag_still_commits_its_targets():
    session = Session()
    scene, arm, pin = motor_arm()
    session.replace_scene(scene)
    session.advance(0.2)
    original = targets(session.scene)

    start = session.engine.poses()[arm][0]
    session.begin_drag(arm, start)
    session.move_drag(start + [0.02, 0, -0.06])
    session.advance(0.2)
    with session.edit("Heavier") as s:
        s.bodies[arm].mass = 0.12
    session.move_drag(start + [0.02, 0, -0.06])
    session.advance(0.3)
    released = session.engine.poses()[arm][0].copy()
    session.end_drag()
    assert targets(session.scene) != original
    assert session.engine.drag_line is None
    session.advance(0.3)
    np.testing.assert_allclose(session.engine.poses()[arm][0], released, atol=0.003)
