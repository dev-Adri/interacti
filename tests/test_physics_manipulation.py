"""Live manipulation: firm dragging, release, yielding motors and the global collision switch."""
import numpy as np
import pytest

from interacti import model
from interacti.mathx import quat_from_z, quat_to_mat
from interacti.model import Scene
from interacti.physics.engine import PhysicsEngine, write_targets
from interacti.templates._build import named
from interacti.templates.exo import build_exo_example
from interacti.templates.hand import build_hand

Y = quat_from_z([0, 1, 0])


def space(gravity=False, ground=False):
    s = Scene()
    s.world.gravity_enabled, s.world.ground = gravity, ground
    return s


def box(s, position, size=(0.1, 0.1, 0.1), **kw):
    return s.add_body(model.Body(position=list(position), size=dict(zip("xyz", size)), **kw)).id


def run(s, seconds=0.0):
    e = PhysicsEngine()
    e.load(s)
    advance(e, seconds)
    return e


def advance(e, seconds):
    for _ in range(round(seconds / e._h)):
        e.step_once()


def place(e, b):
    return e.body_state(b).position


def drag(e, b, offset, seconds=0.4, hold=0.3, grab=None):
    """Move the mouse in a straight line, as 60 Hz events, then hold it still."""
    start = place(e, b) if grab is None else np.asarray(grab, float)
    e.begin_drag(b, start)
    n = max(round(seconds * 60), 1)
    for i in range(n):
        e.move_drag(start + np.asarray(offset, float) * (i + 1) / n)
        advance(e, seconds / n)
    advance(e, hold)
    return start + offset


# ---------------------------------------------------------------- firm pull and release
@pytest.mark.parametrize("mass", [0.002, 0.5, 50])
@pytest.mark.parametrize("gravity", [False, True])
def test_pull_follows_without_sag_or_overshoot(mass, gravity):
    s = space(gravity)
    b = box(s, (0, 0, 1), mass=mass)
    e = run(s)
    e.begin_drag(b, [0, 0, 1])
    e.move_drag([0.2, 0, 1])
    furthest = 0.0
    for _ in range(300):
        e.step_once()
        furthest = max(furthest, place(e, b)[0])
    assert furthest < 0.2005
    assert place(e, b) == pytest.approx([0.2, 0, 1], abs=5e-4)


def test_release_in_mid_motion_does_not_fling():
    s = space()
    b, other = box(s, (0, 0, 1)), box(s, (0, 3, 1))
    e = run(s)
    e.d.qvel[e.m.body_dofadr[e._index[other]]] = 0.3
    e._stale = True
    e.begin_drag(b, [0.04, 0.04, 1])
    e.move_drag([1, 0.04, 1])
    advance(e, 0.1)
    assert e.body_state(b).speed > 0.5
    released = place(e, b)
    e.end_drag()
    advance(e, 0.5)
    assert place(e, b) == pytest.approx(released, abs=1e-3)
    assert place(e, other)[0] == pytest.approx(0.18, abs=1e-3)      # an unrelated body keeps drifting


def test_released_body_still_falls():
    s = space(gravity=True)
    b = box(s, (0, 0, 1))
    e = run(s)
    drag(e, b, [0, 0, 0.2])
    e.end_drag()
    advance(e, 0.2)
    assert place(e, b)[2] == pytest.approx(1.2 - 0.5 * 9.81 * 0.2 ** 2, abs=0.005)


def test_explicit_spring_still_pulls_back():
    s = space()
    b = box(s, (0.05, 0, 1), (0.02, 0.02, 0.02), mass=0.02)
    c = s.connect("hinge", None, b, [0, 0, 1], Y, stiffness=0.05, damping=0.005)
    e = run(s)
    drag(e, b, [-0.02, 0, 0.04])
    assert abs(e.constraint_state(c.id).value) > 0.5
    assert e.end_drag() == {}
    advance(e, 2)
    assert e.constraint_state(c.id).value == pytest.approx(0, abs=0.01)


# ---------------------------------------------------------------- constraints and contacts
def test_hinge_stays_exact_and_within_limits():
    s = space()
    b = box(s, (0.1, 0, 1), (0.2, 0.02, 0.02), mass=0.1)
    c = s.connect("hinge", None, b, [0, 0, 1], Y, limited=True, lower=-0.5, upper=0.5)
    e = run(s)
    e.begin_drag(b, [0.2, 0, 1])
    for target in ([0, 0, 2], [0, 0, 0], [-1, 0, 1.01], [3, 0, 1]):
        e.move_drag(target)
        for _ in range(200):
            e.step_once()
            state = e.constraint_state(c.id)
            assert state.error < 1e-6 and abs(state.value) < 0.5 + np.radians(1)
    e.move_drag([0.2 * np.cos(0.3), 0, 1 - 0.2 * np.sin(0.3)])
    advance(e, 0.4)
    assert e.constraint_state(c.id).value == pytest.approx(0.3, abs=0.005)
    e.end_drag()
    advance(e, 0.5)
    assert e.constraint_state(c.id).value == pytest.approx(0.3, abs=0.005)


@pytest.mark.parametrize("mass", [0.01, 1.0])
def test_wall_stops_a_dragged_body(mass):
    s = space()
    box(s, (0.2, 0, 1), (0.01, 1, 1), motion="static")
    b = box(s, (0, 0, 1), (0.04, 0.04, 0.04), mass=mass)
    e = run(s)
    e.begin_drag(b, [0, 0, 1])
    e.move_drag([1, 0, 1])                  # one jump far behind the wall
    for _ in range(500):
        e.step_once()
        assert place(e, b)[0] < 0.175 + 0.001
    released = place(e, b)
    e.end_drag()
    advance(e, 0.5)
    assert place(e, b) == pytest.approx(released, abs=0.002)        # no rebound from the wall


# ---------------------------------------------------------------- motors
def motor_arm(gravity=False, **kw):
    s = space(gravity)
    b = box(s, (0.1, 0, 1), (0.2, 0.02, 0.02), mass=0.1)
    c = s.connect("hinge", None, b, [0, 0, 1], Y, **{**dict(drive="position", drive_gain=5, drive_max=2), **kw})
    return s, b, c


@pytest.mark.parametrize("gravity", [False, True])
def test_position_motor_yields_and_holds_where_released(gravity):
    s, b, c = motor_arm(gravity)
    e = run(s, 0.5)
    before = e.constraint_state(c.id).value
    drag(e, b, [-0.03, 0, -0.07])
    released = e.constraint_state(c.id).value
    assert released - before > 0.5
    targets = e.end_drag()
    assert set(targets) == {c.id}
    advance(e, 1)
    assert e.constraint_state(c.id).value == pytest.approx(released, abs=0.01)
    write_targets(s, targets)
    assert (c.target, c.target2) == targets[c.id]
    assert e.update_parameters(s)
    advance(e, 1)
    assert e.constraint_state(c.id).value == pytest.approx(released, abs=0.01)
    c.target = 0.0                          # the motor itself is as strong as before
    e.update_parameters(s)
    advance(e, 1.5)
    assert e.constraint_state(c.id).value == pytest.approx(before, abs=0.01)


def test_parameter_change_during_a_drag_keeps_the_motor_yielding():
    s, b, c = motor_arm()
    e = run(s)
    drag(e, b, [-0.03, 0, -0.07])
    value = e.constraint_state(c.id).value
    s.world.ground_friction = 0.5
    assert e.update_parameters(s)
    s.bodies[b].mass = 0.12
    e.load(s, keep_state=True)
    e.end_drag()
    advance(e, 0.5)
    assert e.constraint_state(c.id).value == pytest.approx(value, abs=0.02)


def test_a_mere_click_or_a_reset_changes_no_target():
    s, b, c = motor_arm(gravity=True)
    e = run(s, 0.5)
    e.begin_drag(b, place(e, b))
    advance(e, 0.2)
    assert e.end_drag() == {} and e.end_drag() == {}
    drag(e, b, [-0.03, 0, -0.07])
    e.reset()
    advance(e, 1)
    assert abs(e.constraint_state(c.id).value) < 0.05


def test_velocity_motor_keeps_running_while_its_part_is_held():
    s, b, c = motor_arm(drive="velocity", target=1.0, drive_gain=0.5, drive_max=0.05)
    e = run(s, 0.3)
    e.begin_drag(b, place(e, b))
    advance(e, 0.5)
    assert e.end_drag() == {}
    advance(e, 0.5)
    assert e.constraint_state(c.id).rate == pytest.approx(1, rel=0.05)


# ---------------------------------------------------------------- the hand and the exoskeleton
def grip(e, b):
    """A point 80 mm (palm) or 0 mm (other parts) ahead of the origin: the palm's origin lies on the wrist axis."""
    state = e.body_state(b)
    return state.position + quat_to_mat(state.rotation) @ [0.08 if e._inertial[b][0] > 0.15 else 0, 0, 0]


@pytest.mark.parametrize("gravity", [False, True])
@pytest.mark.parametrize("part, offset", [("Index distal", (-0.03, 0, -0.03)), ("Index distal", (0, 0, 0.04)),
                                          ("Thumb distal", (0.01, -0.02, -0.02)), ("Palm", (0, 0.0, 0.03))])
def test_hand_stays_where_it_is_released(part, offset, gravity):
    s = build_hand()
    s.world.gravity_enabled = gravity
    e = run(s, 0.3)
    b = named(s.bodies, part).id
    ring = named(s.constraints, "Ring PIP").id
    ring_before = e.constraint_state(ring).value
    before = grip(e, b)
    drag(e, b, offset, grab=before)
    released = {i: p for i, (p, _) in e.poses().items()}
    assert np.linalg.norm(grip(e, b) - before) > 0.015
    targets = e.end_drag()
    write_targets(s, targets)
    assert e.update_parameters(s)
    advance(e, 1.5)
    assert max(np.linalg.norm(p - released[i]) for i, (p, _) in e.poses().items()) < 0.002
    assert ring not in targets and e.constraint_state(ring).value == pytest.approx(ring_before, abs=0.02)
    assert not e.warnings


def test_write_targets_moves_the_pose_sliders():
    s = build_hand()
    curl = named(s.controls, "Index curl")
    mcp, pip = (named(s.constraints, f"Index {j}") for j in ("MCP", "PIP"))
    write_targets(s, {mcp.id: (np.radians(42.5), mcp.target2), pip.id: (np.radians(51), 0.0)})
    assert curl.value == pytest.approx(0.5, abs=1e-6)
    assert mcp.target == pytest.approx(np.radians(42.5))


def furthest_x(e, s, prefix):
    """Largest world x of the meshes whose name starts with `prefix`, as simulated."""
    poses = e.poses()
    return max((s.assets[b.asset].vertices @ quat_to_mat(poses[b.id][1]).T + poses[b.id][0])[:, 0].max()
               for b in s.bodies.values() if b.name.startswith(prefix))


def test_dragged_finger_does_not_pass_a_wall():
    s = build_hand()
    s.world.gravity_enabled = False
    s.apply_control(named(s.controls, "Index curl").id, 0.6)
    e = run(s, 1.5)
    tip = named(s.bodies, "Index distal")
    x = furthest_x(e, s, "Index") + 0.005
    start = place(e, tip.id)
    box(s, (x + 0.004, start[1], 0.3), (0.008, 0.016, 0.6), motion="static", name="Wall")     # clear of the next finger
    e.load(s, keep_state=True)
    e.begin_drag(tip.id, start)
    for i in range(60):
        e.move_drag(start + [0.10 * min(i / 20, 1), 0, 0.05 * min(i / 20, 1)])
        advance(e, 1 / 60)
        assert furthest_x(e, s, "Index") < x + 0.0005
    released = place(e, tip.id)
    e.end_drag()
    advance(e, 0.5)
    assert place(e, tip.id) == pytest.approx(released, abs=0.003)


def test_worn_exoskeleton_touches_the_world_but_not_the_hand():
    s = build_exo_example()
    wrist = named(s.constraints, "Wrist")                 # opt into a mobile, held wrist for this palm drag
    wrist.type = "universal"
    wrist.drive, wrist.target, wrist.target2 = "position", 0.0, 0.0
    wrist.drive_gain, wrist.drive_max, wrist.damping = 18.0, 5.0, 1.4
    worn = {b.id for b in s.bodies.values() if b.group == "Exoskeleton"}
    lever = named(s.bodies, "Index knuckle lever")
    p = np.array(lever.position)
    e = run(s, 0.5)
    assert not any({c.body_a, c.body_b} & worn for c in e.contacts())
    box(s, p + [0, 0, 0.055], (0.2, 0.2, 0.01), motion="static", name="Ceiling")
    palm = named(s.bodies, "Palm").id
    e = run(s, 0.1)
    drag(e, palm, [0, 0, 0.08], hold=0.1, grab=grip(e, palm))
    ceiling = named(s.bodies, "Ceiling").id
    assert any(ceiling in (c.body_a, c.body_b) and {c.body_a, c.body_b} & worn for c in e.contacts())


# ---------------------------------------------------------------- collision switch
def test_collisions_toggle_live_including_ground():
    s = space(gravity=True, ground=True)
    low = box(s, (0, 0, 0.05))
    top = box(s, (0, 0, 0.15))
    e = run(s, 0.5)
    when = e.time
    assert e.contacts() and place(e, top)[2] == pytest.approx(0.15, abs=0.001)
    s.collisions_enabled = False
    assert e.update_parameters(s) and e.time == when and e.contacts() == []
    advance(e, 0.1)
    assert place(e, low)[2] == pytest.approx(0.05 - 0.5 * 9.81 * 0.01, abs=0.002)
    s.collisions_enabled = True
    assert e.update_parameters(s)
    for _ in range(500):
        e.step_once()
        assert e.body_state(top).speed < 2          # pushed out gently, not shot out
    assert place(e, low)[2] == pytest.approx(0.05, abs=0.002)


def test_collisions_toggle_preserves_exclusions():
    s = space(gravity=True, ground=True)
    a, b, c = box(s, (0, 0, 0.05)), box(s, (0, 0, 0.18)), box(s, (0.5, 0, 0.05))
    s.exclusions = [[a, b]]
    s.collisions_enabled = False
    e = run(s)
    assert e.contacts() == []
    s.collisions_enabled = True
    assert e.update_parameters(s)
    advance(e, 0.6)
    pairs = {frozenset((k.body_a, k.body_b)) for k in e.contacts()}
    assert pairs == {frozenset((i, None)) for i in (a, b, c)}


def test_violent_drags_respect_the_joint_limits_of_the_hand():
    s = build_hand()
    e = run(s, 0.2)
    tip = named(s.bodies, "Index distal").id
    start, random = place(e, tip), np.random.default_rng(3)
    e.begin_drag(tip, start)
    worst = 0.0
    for _ in range(15):
        e.move_drag(start + random.normal(size=3) * [0.1, 0.06, 0.12])
        for _ in range(50):
            e.step_once()
            for c in s.constraints.values():
                state = e.constraint_state(c.id)
                worst = max(worst, state.value - c.upper, c.lower - state.value)
                if c.limited2:
                    worst = max(worst, state.value2 - c.upper2, c.lower2 - state.value2)
    assert np.degrees(worst) < 1 and not e.warnings
