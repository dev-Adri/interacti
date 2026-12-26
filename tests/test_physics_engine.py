"""Quantitative checks of PhysicsEngine against textbook results."""
import math
import os
import time

import numpy as np
import pytest

from interacti import model
from interacti.mathx import compose, quat_axis_angle, quat_conj, quat_from_z, quat_mul, quat_normalize, quat_rotate
from interacti.model import SHAPE_DEFAULTS, Constraint, Coupling, MeshAsset, Scene
from interacti.physics.engine import PhysicsEngine

G = 9.81
Y = quat_from_z([0, 1, 0])          # frame whose Z points along world +Y
X = quat_from_z([1, 0, 0])


def body(scene, position=(0, 0, 1), shape="box", size=None, **kw):
    size = {**SHAPE_DEFAULTS[shape], **(size or {})}
    return scene.add_body(model.Body(shape=shape, size=size, position=list(position), **kw)).id


def cube(edge):
    return dict(x=edge, y=edge, z=edge)


def space(gravity=True, ground=False, **kw):
    s = Scene()
    s.world.gravity_enabled, s.world.ground = gravity, ground
    for k, v in kw.items():
        setattr(s.world, k, v)
    return s


def run(scene, seconds=0.0):
    e = PhysicsEngine()
    e.load(scene)
    if seconds:
        advance(e, seconds)
    return e


def advance(e, seconds):
    """Independent of the wall clock, unlike step()."""
    for _ in range(round(seconds / e._h)):
        e.step_once()


def momentum(e, scene):
    p, l = np.zeros(3), np.zeros(3)
    for b in scene.bodies.values():
        s, (mass, com, inertia) = e.body_state(b.id), e._inertial[b.id]
        r = quat_rotate(s.rotation, com)
        v = s.linear_velocity + np.cross(s.angular_velocity, r)
        local = quat_rotate(quat_conj(s.rotation), s.angular_velocity)
        p += mass * v
        l += np.cross(s.position + r, mass * v) + quat_rotate(s.rotation, inertia @ local)
    return p, l


def set_velocity(e, body_id, v=(0, 0, 0), w=(0, 0, 0)):
    n = next(n for n in e._nodes if n.body == body_id and n.free)
    e.d.qvel[n.vadr:n.vadr + 6] = [*v, *quat_rotate(quat_conj(e.d.xquat[n.index]), w)]
    e._stale = True


# ---------------------------------------------------------------- free bodies
def test_empty_scene():
    e = run(Scene(), 0.1)
    e.step(0.05)
    e.reset()
    assert e.poses() == {} and e.contacts() == [] and e.energy() == (0, 0) and e.time == 0 and e.drag_line is None
    assert e.update_parameters(Scene())


def test_free_fall_and_gravity_settings():
    s = space()
    b = body(s, (0, 0, 10), "cone")
    e = run(s, 1)
    assert e.poses()[b][0][2] == pytest.approx(10 - G / 2, abs=0.011)
    assert e.body_state(b).linear_velocity[2] == pytest.approx(-G, rel=1e-6)
    s.world.gravity_direction = [2, 0, 0]
    assert e.update_parameters(s)
    advance(e, 1)
    assert e.body_state(b).linear_velocity == pytest.approx([G, 0, -G], rel=1e-6)
    s.world.gravity_enabled = False
    assert e.update_parameters(s)
    v = e.body_state(b).linear_velocity
    advance(e, 0.5)
    assert e.body_state(b).linear_velocity == pytest.approx(v)


def test_body_damping():
    s = space()
    b = body(s, mass=0.5, linear_damping=2.0)
    heavy = body(s, (1, 0, 1), mass=0.001, size=cube(0.005), linear_damping=50.0)     # c dt / m = 100
    spin = body(s, (2, 0, 1), angular_damping=0.001, linear_damping=0.1)
    e = run(s)
    set_velocity(e, spin, w=(0, 0, 10))
    advance(e, 0.5)
    inertia = 0.5 * 0.01 / 6
    assert e.body_state(spin).angular_velocity[2] == pytest.approx(10 * math.exp(-0.001 * 0.5 / inertia), rel=0.01)
    advance(e, 2)
    assert e.body_state(b).speed == pytest.approx(0.5 * G / 2, rel=0.02)
    assert e.body_state(heavy).speed < 0.03


def test_momentum_conserved_in_zero_g():
    s = space(gravity=False)
    ids = [body(s, (0.12 * i, 0, 1), "cone", mass=0.1 + 0.2 * i) for i in range(4)]
    for i, kind in enumerate(("hinge", "ball", "universal")):
        s.connect(kind, ids[i], ids[i + 1], [0.12 * i + 0.06, 0, 1], Y, stiffness=1.0, limited=kind != "ball")
    s.connect("spring", ids[0], ids[3], [0, 0, 1], stiffness=100, rest=0.1)
    e = run(s)
    set_velocity(e, ids[3], v=(0.3, 0.5, 0.1), w=(1, 2, 3))
    p0, l0 = momentum(e, s)
    advance(e, 2)
    p, l = momentum(e, s)
    assert p == pytest.approx(p0, abs=1e-6 * np.linalg.norm(p0))
    assert l == pytest.approx(l0, abs=0.02 * np.linalg.norm(l0))


# ---------------------------------------------------------------- joints
def test_pendulum_period():
    s = space()
    b = body(s, (0.02, 0, 0.5), "sphere", dict(radius=0.01))
    length = math.hypot(0.02, 0.5)
    c = s.connect("hinge", None, b, [0, 0, 1], Y)
    e = run(s)
    crossings, last = [], None
    for _ in range(4000):
        e.step_once()
        x = e.poses()[b][0][0]
        if last is not None and last < 0 <= x:
            crossings.append(e.time - e._h * x / (x - last))
        last = x
    inertia = length ** 2 + 0.4 * 0.01 ** 2
    assert np.diff(crossings).mean() == pytest.approx(2 * math.pi * math.sqrt(inertia / G / length), rel=0.003)
    assert e.constraint_state(c.id).error < 1e-9


@pytest.mark.parametrize("flip", [False, True])
def test_hinge_limits_sign_and_direction(flip):
    """The arm falls about +Y. Seen A->B that is positive when the arm is B, negative when it is A."""
    s = space()
    b = body(s, (0.1, 0, 1))
    c = s.connect("hinge", *((b, None) if flip else (None, b)), [0, 0, 1], Y, limited=True,
                  lower=math.radians(-20), upper=math.radians(35), damping=0.02)
    e = run(s, 2)
    st = e.constraint_state(c.id)
    assert math.degrees(st.value) == pytest.approx(-20 if flip else 35, abs=0.2)
    assert st.at_limit and st.force == pytest.approx(0.5 * G, rel=0.01)
    drop = math.degrees(math.asin((1 - e.poses()[b][0][2]) / 0.1))
    assert drop == pytest.approx(20 if flip else 35, abs=0.2)


@pytest.mark.parametrize("flip", [False, True])
def test_slider(flip):
    s = space()
    b = body(s)
    c = s.connect("slider", *((b, None) if flip else (None, b)), [0, 0, 1], limited=True, lower=-0.1, upper=0.25)
    e = run(s, 1.5)
    st = e.constraint_state(c.id)
    assert e.poses()[b][0][2] == pytest.approx(0.75 if flip else 0.9, abs=1e-3)
    assert st.value == pytest.approx(0.25 if flip else -0.1, abs=1e-3) and st.at_limit


def test_ball_limit():
    s = space()
    b = body(s, (0.1, 0, 1))
    c = s.connect("ball", None, b, [0, 0, 1], limited=True, upper=math.radians(40), damping=0.02)
    e = run(s, 2)
    assert math.degrees(e.constraint_state(c.id).value) == pytest.approx(40, abs=0.3)
    c.upper = math.radians(20)
    assert e.update_parameters(s)
    advance(e, 1)
    assert math.degrees(e.constraint_state(c.id).value) == pytest.approx(20, abs=0.3)


@pytest.mark.parametrize("flip", [False, True])
def test_universal_axes_convention(flip):
    """Drives reach both targets, and B relative to A equals Rz(value) Ry(value2) in both traversals."""
    s = space(gravity=False)
    anchor = body(s, (0, 0, 1), motion="static")
    arm = body(s, (0.2, 0, 1))
    a, b = (arm, anchor) if flip else (anchor, arm)
    c = s.connect("universal", a, b, [0.1, 0, 1], quat_normalize([1, 0.3, -0.2, 0.5]), drive="position",
                  target=0.7, target2=-0.4, drive_gain=5)
    e = run(s, 1.5)
    st = e.constraint_state(c.id)
    assert (st.value, st.value2) == pytest.approx((0.7, -0.4), abs=1e-3)
    fa, fb = e._world_frame(c, "a")[1], e._world_frame(c, "b")[1]
    want = quat_mul(quat_axis_angle([0, 0, 1], 0.7), quat_axis_angle([0, 1, 0], -0.4))
    assert abs(quat_mul(quat_conj(fa), fb) @ want) == pytest.approx(1, abs=1e-6)
    s.world.gravity_enabled, c.drive = True, "off"
    c.limited = c.limited2 = True
    assert e.update_parameters(s)
    advance(e, 1)
    st = e.constraint_state(c.id)
    assert c.lower - 0.01 < st.value < c.upper + 0.01 and c.lower2 - 0.01 < st.value2 < c.upper2 + 0.01


def test_non_zero_start_coordinate():
    s = space(gravity=False)
    a, b = body(s, (0, 0, 1)), body(s, (0.2, 0, 1), mass=0.1)
    c = s.connect("hinge", a, b, [0.1, 0, 1], Y)
    p, q = compose(np.array([0.1, 0, 1]), quat_axis_angle([0, 1, 0], 0.5), [0.1, 0, 0], [1, 0, 0, 0])
    s.bodies[b].position, s.bodies[b].rotation = p.tolist(), q.tolist()
    e = run(s)
    assert e.constraint_state(c.id).value == pytest.approx(0.5) and not e.warnings
    assert e.poses()[b][0] == pytest.approx(p, abs=1e-12)


def test_fixed_tree_and_loop():
    s = space()
    ids = [body(s, (0.1 * i, 0, 1), mass=0.2) for i in range(3)]
    s.connect("fixed", None, ids[0], [0, 0, 1])
    s.connect("fixed", ids[0], ids[1], [0.05, 0, 1])
    s.connect("fixed", ids[1], ids[2], [0.15, 0, 1])
    e = run(s, 1)
    assert e.poses()[ids[2]][0] == pytest.approx([0.2, 0, 1], abs=1e-9)
    s = space()     # triangle: one of the three must be a loop weld
    ids = [body(s, (0.1 * i, 0, 1), mass=0.2) for i in range(3)]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        c = s.connect("fixed", ids[a], ids[b], [0.1, 0.1, 1])
    e = run(s, 0.5)
    assert max(e.constraint_state(c).error for c in s.constraints) < 1e-5


def test_two_static_bodies_only_warn():
    s = space()
    a, b = (body(s, (i, 0, 1), motion="static") for i in range(2))
    c = s.connect("hinge", a, b, [0.5, 0, 1])
    e = run(s, 0.1)
    assert len(e.warnings) == 1 and "static" in e.warnings[0]
    assert e.constraint_state(c.id).force is None and e.poses()[a][0] == pytest.approx([0, 0, 1])


def test_dry_friction_holds_until_overcome():
    s = space()
    b = body(s, (0.1, 0, 1))                    # gravity torque 0.4905 N·m
    c = s.connect("hinge", None, b, [0, 0, 1], Y, dry_friction=0.6)
    e = run(s, 1)
    assert abs(e.constraint_state(c.id).value) < 0.01
    c.dry_friction = 0.3
    assert e.update_parameters(s)
    advance(e, 1)
    assert e.constraint_state(c.id).value > 0.3


# ---------------------------------------------------------------- springs, ropes, joint springs
def test_spring_static_deflection():
    s = space()
    b = body(s, (0, 0, 0.8), mass=0.4)
    c = s.connect("spring", None, b, [0, 0, 1], stiffness=200, damping=5, rest=0.2)
    c.pos_b = [0, 0, 0]
    e = run(s, 3)
    st = e.constraint_state(c.id)
    assert st.value - 0.2 == pytest.approx(0.4 * G / 200, rel=1e-3) and st.force == pytest.approx(0.4 * G, rel=1e-3)


def test_spring_frequency_and_energy():
    s = space(gravity=False)
    b = body(s, (0, 0, 0.7), mass=0.4)
    c = s.connect("spring", None, b, [0, 0, 1], stiffness=100, rest=0.2)
    c.pos_b = [0, 0, 0]
    e = run(s)
    start = sum(e.energy())
    period = 2 * math.pi * math.sqrt(0.4 / 100)
    advance(e, 5 * period)
    assert e.constraint_state(c.id).value == pytest.approx(0.3, abs=0.002)
    assert sum(e.energy()) == pytest.approx(start, rel=0.05)


def test_stiff_spring_on_light_body_is_stable():
    s = space()
    b = body(s, (0, 0, 0.95), mass=0.001, size=cube(0.005))
    c = s.connect("spring", None, b, [0, 0, 1], stiffness=1e5, damping=0, rest=0.04)
    c.pos_b = [0, 0, 0.0025]
    e = run(s, 1)
    assert e.constraint_state(c.id).value == pytest.approx(0.04, abs=1e-4) and len(e.warnings) == 0


def test_rope_and_rod():
    s = space()
    b = body(s, (0.1, 0, 1), "sphere", linear_damping=1.0)
    rope = s.connect("distance", None, b, [0, 0, 1], lower=0, upper=0.3)
    rope.pos_b = [0, 0, 0]
    e = run(s)
    advance(e, 0.1)
    assert e.constraint_state(rope.id).force == pytest.approx(0, abs=1e-9)      # slack
    advance(e, 5)
    st = e.constraint_state(rope.id)
    assert st.value == pytest.approx(0.3, abs=1e-3) and st.at_limit and st.force == pytest.approx(0.5 * G, rel=0.02)
    rope.lower = rope.upper = 0.25
    assert e.update_parameters(s)
    advance(e, 1)
    assert e.constraint_state(rope.id).value == pytest.approx(0.25, abs=1e-3)


def test_joint_spring_on_both_universal_axes():
    s = space(gravity=False)
    b = body(s, (0.1, 0, 1))
    c = s.connect("universal", None, b, [0, 0, 1], stiffness=2, damping=0.05, rest=0.3, rest2=-0.2)
    e = run(s, 2)
    st = e.constraint_state(c.id)
    assert (st.value, st.value2) == pytest.approx((0.3, -0.2), abs=1e-3)


# ---------------------------------------------------------------- contact
@pytest.mark.parametrize("mu, slides", [(0.4, True), (0.7, False)])
def test_friction_on_slope(mu, slides):
    s = space()
    tilt = quat_axis_angle([0, 1, 0], math.radians(30))         # tan = 0.577
    body(s, (0, 0, 0), size=dict(x=4, y=1, z=0.1), motion="static", rotation=tilt.tolist(), friction=mu)
    b = body(s, quat_rotate(tilt, [-1, 0, 0.1]), rotation=tilt.tolist(), friction=mu)
    e = run(s, 0.05)
    start = e.poses()[b][0]
    v0 = e.body_state(b).speed
    advance(e, 0.5)
    moved = np.linalg.norm(e.poses()[b][0] - start)
    a = G * (math.sin(math.radians(30)) - mu * math.cos(math.radians(30)))
    assert moved == pytest.approx(v0 * 0.5 + a * 0.125, rel=0.05) if slides else moved < 5e-4


def test_restitution():
    s = space(ground=True)
    ids = {r: body(s, (i, 0, 0.55), "sphere", restitution=r) for i, r in enumerate((0.1, 0.5, 0.8))}
    ids["box"] = body(s, (5, 0, 0.55), restitution=0.8)
    e = run(s, 0.33)
    top = dict.fromkeys(ids, 0.0)
    for _ in range(300):
        e.step_once()
        for k, b in ids.items():
            top[k] = max(top[k], e.poses()[b][0][2] - 0.05)
    for r in (0.5, 0.8):
        assert top[r] == pytest.approx(0.5 * r * r, rel=0.1)
    assert top[0.1] < 0.02 and top["box"] == pytest.approx(0.32, rel=0.1)


def test_stack_rests_and_reports_contacts():
    s = space(ground=True)
    ids = [body(s, (0, 0, 0.05 + 0.1 * i)) for i in range(5)]
    e = run(s, 3)
    for i, b in enumerate(ids):
        assert e.poses()[b][0] == pytest.approx([0, 0, 0.05 + 0.1 * i], abs=2e-3)
        assert e.body_state(b).speed < 1e-3
    ground = [c for c in e.contacts() if c.body_b is None]
    assert sum(c.force for c in ground) == pytest.approx(2.5 * G, rel=0.01)
    assert all(c.body_a == ids[0] and c.normal[2] > 0.99 for c in ground)


def test_collision_filtering():
    def overlap(**kw):
        """Two overlapping boxes hinged together: contact pushes them apart unless filtered."""
        s = space(gravity=False)
        a, b = body(s, (0, 0, 1)), body(s, (0.11, 0, 1))
        s.connect("slider", a, b, [0.05, 0, 1], X, drive="velocity", target=-0.2, drive_gain=20, drive_max=5,
                  collide_connected=kw.get("collide", False))
        s.bodies[a].collides = kw.get("collides", True)
        s.exclusions = [[a, b]] if kw.get("exclude") else []
        e = run(s, 1)
        return np.linalg.norm(e.poses()[b][0] - e.poses()[a][0]) < 0.095
    assert overlap()
    assert not overlap(collide=True)
    assert overlap(collide=True, collides=False)
    assert overlap(collide=True, exclude=True)


def test_connected_to_static_collides_when_asked():
    for collide in (True, False):
        s = space()
        post = body(s, (0, 0, 0), size=dict(x=0.5, y=0.5, z=0.1), motion="static")
        b = body(s, (0, 0, 0.3))
        s.connect("slider", post, b, [0, 0, 0.3], collide_connected=collide)
        z = run(s, 1).poses()[b][0][2]
        assert (z == pytest.approx(0.1, abs=2e-3)) if collide else z < -1


def test_world_jointed_body_lands_on_ground():
    s = space(ground=True)
    b = body(s, (0, 0, 0.3))
    s.connect("slider", None, b, [0, 0, 0.3])
    assert run(s, 1).poses()[b][0][2] == pytest.approx(0.05, abs=1e-3)


# ---------------------------------------------------------------- loops and couplings
def four_bar(**kw):
    s = space()
    pts = [np.array(p, float) for p in ((0, 0, 1), (0, 0, 1.1), (0.25, 0, 1.2), (0.25, 0, 1))]
    ids = [None]
    for p, q in zip(pts, pts[1:]):
        d = q - p
        ids.append(body(s, (p + q) / 2, size=dict(x=0.01, y=0.01, z=float(np.linalg.norm(d))), mass=0.1,
                        rotation=quat_from_z(d).tolist(), collides=False))
    joints = [s.connect("hinge", ids[i], ids[(i + 1) % 4], pts[i], Y, **(kw if i == 0 else {})) for i in range(4)]
    return s, joints


def test_four_bar_stays_closed():
    s, joints = four_bar(drive="velocity", target=6.0, drive_gain=1, drive_max=5)
    e = run(s)
    worst = 0
    for _ in range(1000):
        e.step_once()
        worst = max(worst, *(e.constraint_state(c.id).error for c in joints))
    assert worst < 5e-4
    assert e.constraint_state(joints[0].id).value == pytest.approx(12, rel=0.03)    # full turns are counted
    assert math.remainder(sum(e.constraint_state(c.id).value for c in joints), 2 * math.pi) == pytest.approx(0, abs=0.01)


def test_loop_joints_obey_limits_and_drives():
    """All four hinges are limited, so whichever one closes the loop must obey its limits as well."""
    s, joints = four_bar(damping=0.01)
    for c in joints:
        c.limited, c.lower, c.upper = True, -0.3, 0.3
    e = run(s, 2)
    values = [e.constraint_state(c.id).value for c in joints]
    assert max(map(abs, values)) < 0.305 and max(map(abs, values)) > 0.29
    loop = next(n.con.id for n in e._nodes if n.twin)
    s.constraints[loop].drive, s.constraints[loop].target, s.constraints[loop].drive_gain = "position", 0.1, 50
    assert e.update_parameters(s)
    advance(e, 1)
    assert e.constraint_state(loop).value == pytest.approx(0.1, abs=0.02)


@pytest.mark.parametrize("kind", ["slider", "universal", "ball", "hinge"])
def test_parallel_joint_closes_loop(kind):
    """Two bodies joined twice. Total weight must still be carried although a twin takes half the mass."""
    s = space()
    a, b = body(s, (0, 0, 1), motion="static"), body(s, (0.2, 0, 1), mass=0.3)
    first = s.connect(kind, a, b, [0.1, 0, 1], Y if kind != "slider" else (1, 0, 0, 0), limited=True, lower=-0.1, upper=0.1)
    second = s.connect(kind, b, a, [0.1, 0, 1], Y if kind != "slider" else (1, 0, 0, 0), limited=True, lower=-0.1, upper=0.1)
    e = run(s, 1)
    p, q = e.constraint_state(first.id), e.constraint_state(second.id)
    assert abs(p.value) < 0.102 and p.error < 1e-4 and q.error < 1e-4
    assert q.value == pytest.approx(p.value if kind in ("ball", "universal") and abs(q.value - p.value) < 0.01 else -p.value,
                                    abs=0.01)


def test_coupling_ratio():
    s = space(gravity=False)
    a, b = body(s, (0, 0, 1), collides=False), body(s, (0.3, 0, 1), collides=False)
    c1 = s.connect("hinge", None, a, [0, 0, 1], drive="position", target=0.6)
    c2 = s.connect("hinge", b, None, [0.3, 0, 1])
    k = Coupling(leader=c1.id, follower=c2.id, ratio=-1.5, offset=0.1)
    s.couplings[k.id] = k
    e = run(s, 1.5)
    leader, follower = e.constraint_state(c1.id).value, e.constraint_state(c2.id).value
    assert leader == pytest.approx(0.6, abs=0.005) and follower == pytest.approx(-0.8, abs=0.005)
    k.ratio = 0.5
    assert e.update_parameters(s)
    advance(e, 1.5)
    assert e.constraint_state(c2.id).value == pytest.approx(0.4, abs=0.005)


def test_coupling_to_spring_length_uses_penalty():
    s = space(gravity=False)
    a, b = body(s, (0, 0, 1)), body(s, (0.5, 0, 1))
    c1 = s.connect("hinge", None, a, [0, 0, 1], drive="position", target=0.2)
    c2 = s.connect("spring", None, b, [1, 0, 1], damping=0.5)
    c2.pos_b = [0, 0, 0]
    k = Coupling(leader=c1.id, follower=c2.id, ratio=1, offset=0.2)
    s.couplings[k.id] = k
    e = run(s, 2)
    leader = e.constraint_state(c1.id).value
    assert e.constraint_state(c2.id).value == pytest.approx(leader + 0.2, abs=0.005) and 0.15 < leader < 0.25


# ---------------------------------------------------------------- drives
def test_position_drive_settles_without_overshoot():
    s = space(gravity=False)
    light = body(s, (0.005, 0, 1), size=cube(0.005), mass=0.001)
    heavy = body(s, (1.2, 0, 1), size=cube(0.2), mass=20)
    cs = [s.connect("hinge", None, light, [0, 0, 1], drive="position", target=0.8),
          s.connect("hinge", None, heavy, [1, 0, 1], drive="position", target=0.8, drive_gain=100, drive_max=50)]
    e = run(s)
    peak = [0, 0]
    for _ in range(3000):
        e.step_once()
        peak = [max(p, e.constraint_state(c.id).value) for p, c in zip(peak, cs)]
    for c, p in zip(cs, peak):
        st = e.constraint_state(c.id)
        assert st.value == pytest.approx(0.8, abs=0.005) and abs(st.rate) < 0.01 and p < 0.84


def test_drive_max_is_a_hard_ceiling():
    s = space()
    b = body(s, (0.1, 0, 1))                    # needs 0.4905 N·m to hold
    c = s.connect("hinge", None, b, [0, 0, 1], Y, drive="position", target=0, drive_gain=1000, drive_max=0.6)
    e = run(s, 0.5)
    assert abs(e.constraint_state(c.id).value) < 0.002
    c.drive_max = 0.4
    assert e.update_parameters(s)
    advance(e, 0.2)
    inertia = 0.5 * (0.01 / 6 + 0.01)
    assert e.constraint_state(c.id).rate == pytest.approx(0.0905 / inertia * 0.2, rel=0.1)


def test_velocity_drive_tracks_and_saturates():
    s = space(gravity=False)
    b = body(s)
    c = s.connect("slider", None, b, [0, 0, 1], drive="velocity", target=0.5, drive_gain=100, drive_max=1)
    e = run(s, 0.1)
    assert e.constraint_state(c.id).rate == pytest.approx(0.2, rel=0.02)        # a = F / m = 2 m/s^2
    advance(e, 0.5)
    assert e.constraint_state(c.id).rate == pytest.approx(0.5, rel=0.01)


# ---------------------------------------------------------------- dragging
def test_drag_moves_light_and_heavy_bodies():
    s = space(ground=True)
    ids = [body(s, (0, 0, 0.0025), size=cube(0.005), mass=0.001), body(s, (1, 0, 0.1), size=cube(0.2), mass=50)]
    e = run(s, 0.2)
    for b in ids:
        p = e.poses()[b][0]
        target = p + [0.1, 0, 0.3]
        e.begin_drag(b, p)
        e.move_drag(target)
        advance(e, 1.5)
        point, goal = e.drag_line
        assert goal == pytest.approx(target) and np.linalg.norm(point - target) < 0.015
        assert e.body_state(b).speed < 0.02
        e.end_drag()
        assert e.drag_line is None


def test_drag_is_not_weakened_by_a_resisting_joint():
    """The part goes to the mouse however stiff its spring; the pull then balances the spring exactly."""
    s = space(gravity=False)
    b = body(s, (0.05, 0, 1), size=cube(0.01), mass=0.002)
    c = s.connect("hinge", None, b, [0, 0, 1], Y, stiffness=0.01, damping=0.001)
    e = run(s)
    e.begin_drag(b, [0.05, 0, 1])
    e.move_drag([0.05 * math.cos(0.4), 0, 1 + 0.05 * math.sin(0.4)])
    advance(e, 2)
    point, target = e.drag_line
    assert e.body_state(b).speed < 1e-4 and np.linalg.norm(point - target) < 2e-4
    st = e.constraint_state(c.id)
    assert np.cross(point - [0, 0, 1], e._drag_force)[1] == pytest.approx(0.01 * st.value, rel=0.02)
    assert st.value == pytest.approx(-0.4, abs=0.005)


def test_drag_against_limits_never_explodes():
    s = space()
    palm = body(s, (0, 0, 1), motion="static")
    prev, x = palm, 0.05
    for _ in range(3):
        b = body(s, (x + 0.015, 0, 1), "capsule", dict(radius=0.007, length=0.02), mass=0.01)
        c = s.connect("hinge", prev, b, [x, 0, 1], Y, limited=True, lower=-0.2, upper=1.5, damping=1e-4)
        prev, x = b, x + 0.03
    e = run(s)
    e.begin_drag(prev, e.poses()[prev][0])
    for i in range(1000):
        e.move_drag([3 * math.sin(i / 10), 0, 1 + 3 * math.cos(i / 7)])
        e.step_once()
        assert e.body_state(prev).speed < 100
    assert all(e.constraint_state(c).error < 1e-6 for c in s.constraints)
    assert -0.25 < e.constraint_state(c.id).value < 1.55 and not e.warnings
    e.begin_drag(palm, [0, 0, 1])
    assert e.drag_line is None


# ---------------------------------------------------------------- editing while running
def test_disable_enable_keep_state():
    s = space()
    a = body(s, (0.1, 0, 1), "cone")
    b = body(s, (0.3, 0, 1), mass=0.2)
    c1 = s.connect("hinge", None, a, [0, 0, 1], Y)
    c2 = s.connect("universal", a, b, [0.2, 0, 1], X)
    e = run(s, 0.3)
    poses, states = e.poses(), {i: e.body_state(i) for i in (a, b)}
    for other in (False, True):                 # cut the root joint, then restore it: the tree root changes twice
        c1.enabled = other
        assert not e.update_parameters(s)
        e.load(s, keep_state=True)
        assert e.time == pytest.approx(0.3)
        for i in (a, b):
            st = e.body_state(i)
            assert st.position == pytest.approx(poses[i][0], abs=1e-9)
            assert abs(st.rotation @ poses[i][1]) == pytest.approx(1, abs=1e-12)
            assert st.linear_velocity == pytest.approx(states[i].linear_velocity, abs=1e-8)
            assert st.angular_velocity == pytest.approx(states[i].angular_velocity, abs=1e-8)
    c1.enabled = c2.enabled = False
    e.load(s, keep_state=True)
    z = e.body_state(b).linear_velocity[2]
    advance(e, 0.1)
    assert e.body_state(b).linear_velocity[2] - z == pytest.approx(-G * 0.1, rel=1e-6)
    assert e.constraint_state(c2.id).force is None


def test_keep_state_counts_turns():
    s = space(gravity=False)
    b = body(s)
    c = s.connect("hinge", None, b, [0, 0, 1], drive="velocity", target=10)
    e = run(s, 1)
    v = e.constraint_state(c.id).value
    e.load(s, keep_state=True)
    assert v > 9 and e.constraint_state(c.id).value == pytest.approx(v)


def test_reset_is_exact_and_repeatable():
    s, _ = four_bar()
    s.world.ground = True
    b = body(s, (0.1, 0.02, 0.3), "cone")
    e = run(s)
    advance(e, 0.7)
    first = e.poses()
    e.reset()
    assert e.time == 0
    for i, o in s.bodies.items():
        assert e.poses()[i][0] == pytest.approx(o.position, abs=1e-12) and e.body_state(i).speed == 0
    advance(e, 0.7)
    assert all(np.array_equal(first[i][0], e.poses()[i][0]) for i in first) and b in first


def test_update_parameters_detects_structure_and_is_cheap():
    s, joints = four_bar(drive="position", target=0.1)
    e = run(s)
    t = time.perf_counter()
    for i in range(100):
        joints[0].target = i / 1000
        assert e.update_parameters(s)
    assert (time.perf_counter() - t) / 100 < 0.002
    joints[0].type = "ball"
    assert not e.update_parameters(s)
    joints[0].type = "hinge"
    assert e.update_parameters(s)
    next(iter(s.bodies.values())).mass = 3
    assert not e.update_parameters(s)


# ---------------------------------------------------------------- shapes
def test_shapes_scale_mass_and_rest_height():
    s = space(ground=True)
    scale = [1.0, 1.5, 0.5]
    heights = {}
    for i, shape in enumerate(("box", "sphere", "cylinder", "capsule", "cone")):
        b = body(s, (i, 0, 0.2), shape, scale=scale, mass=0.3 + i, angular_damping=0.01)
        half = {"box": 0.05, "sphere": 0.05, "cylinder": 0.05, "capsule": 0.08, "cone": 0.05}[shape] * 0.5
        if shape != "capsule":
            heights[b] = half
    e = run(s, 2)
    for i, b in enumerate(s.bodies.values()):
        assert e.m.body_mass[e._index[b.id]] == pytest.approx(b.mass, rel=1e-12)
        if b.id in heights:
            assert e.poses()[b.id][0][2] == pytest.approx(heights[b.id], abs=1.5e-3), b.shape
    assert sum(c.force for c in e.contacts()) == pytest.approx(G * sum(b.mass for b in s.bodies.values()), rel=0.02)


def test_inertia_matches_mesh_of_same_shape():
    from interacti.geometry import body_mesh
    s = Scene()
    for shape in ("box", "sphere", "cylinder", "capsule", "cone"):
        b = body(s, shape=shape, scale=[1, 2, 0.7])
        s.assets[shape] = MeshAsset(shape, shape, *body_mesh(s, s.bodies[b]))
        m = s.add_body(model.Body(shape="mesh", asset=shape, size={}, scale=[1, 2, 0.7])).id
        e = run(s)
        assert e._inertial[m][1] == pytest.approx(e._inertial[b][1], abs=1e-4)
        assert e._inertial[m][2] == pytest.approx(e._inertial[b][2], rel=0.02, abs=1e-7), shape


def test_awkward_meshes():
    s = space(ground=True)
    square = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], float) - [0.05, 0.05, 0]
    tri = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    tetra = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [0, 2, 3]], np.int32)
    lift = square + [0, 0, 1e-3] * np.array([[0], [1], [0], [1]])
    meshes = {"flat": (square, tri), "line": (square * [1, 0, 0], tri), "point": (square * 0, tri),
              "tiny": (lift * 1e-3, tetra), "small": (lift * 0.05, tetra)}
    for i, (name, (v, f)) in enumerate(meshes.items()):
        s.assets[name] = MeshAsset(name, name, v, f)
        s.add_body(model.Body(id=name, name=name, shape="mesh", asset=name, size={}, position=[i, 0, 0.05], mass=0.001))
    hull = (square + [0, 0, 0.05], tri), (np.vstack([square, square + [0, 0, 0.05]]) + [0.2, 0, 0], tri)
    s.assets["pieces"] = MeshAsset("pieces", "pieces", *hull[1], hulls=list(hull))
    s.add_body(model.Body(id="pieces", shape="mesh", asset="pieces", size={}, position=[9, 0, 0.1]))
    e = run(s, 1)
    assert any("flat" in w for w in e.warnings) and not any("unstable" in w for w in e.warnings)
    for b in ("flat", "small", "pieces"):
        assert -2e-3 < e.poses()[b][0][2] < 0.06, b


def test_tiny_parts_are_stable():
    s = space(ground=True)
    ids = [body(s, (0, 0, 0.0025 + 0.0052 * i), size=cube(0.005), mass=0.001) for i in range(4)]
    e = run(s, 2)
    for i, b in enumerate(ids):
        assert e.poses()[b][0] == pytest.approx([0, 0, 0.0025 + 0.005 * i], abs=5e-4)
    assert not e.warnings


# ---------------------------------------------------------------- robustness
def test_recovers_from_instability():
    s = space()
    b = body(s, (0, 0, 5))
    e = run(s, 0.3)
    e.d.qvel[:] = np.nan
    e._stale = True
    e.step(0.02)
    assert np.isfinite(e.poses()[b][0]).all() and 4 < e.poses()[b][0][2] <= 5
    assert len(e.warnings) == 1 and "unstable" in e.warnings[0]
    advance(e, 0.2)
    assert e.body_state(b).speed > 1
    e.d.qvel[:] = 1e9
    e._stale = True
    advance(e, 0.1)
    assert abs(e.poses()[b][0][2]) < 10 and len(e.warnings) == 1


def test_failed_load_keeps_the_running_model():
    s = space()
    b = body(s)
    e = run(s)
    bad = s.snapshot()
    bad.bodies[b].shape = "mesh"
    with pytest.raises(KeyError):
        e.load(bad)
    advance(e, 0.1)
    assert b in e.poses()


def test_solver_diagnostics_are_reported(monkeypatch, caplog, tmp_path):
    """MuJoCo drops contacts when its memory runs out; the user has to hear about it, once."""
    options = PhysicsEngine._options

    def cramped(spec, h):
        options(spec, h)
        spec.memory = 60_000
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(PhysicsEngine, "_options", staticmethod(cramped))
    s = space(ground=True)
    for i in range(30):
        body(s, (0.2 * i, 0, 0.049))
    with caplog.at_level("WARNING", "interacti.physics"):
        e = run(s, 0.05)
    found = [w for w in e.warnings if w.startswith("Physics solver:")]
    assert found and len(found) == len(set(found))
    assert any(r.name.startswith("interacti.physics") for r in caplog.records)
    assert os.listdir(tmp_path) == []


def test_failed_step_logs_its_cause(caplog):
    s = space()
    body(s)
    e = run(s)

    def fail():
        raise np.linalg.LinAlgError("singular test matrix")
    e._solve = fail
    with caplog.at_level("WARNING", "interacti.physics"):
        e.step_once()
    assert "singular test matrix" in caplog.text and len(e.warnings) == 1


def test_failed_mass_properties_are_reported(monkeypatch):
    from interacti.physics import shapes

    def fail(*_):
        raise ValueError("bad surface")
    monkeypatch.setattr(shapes, "_solid", fail)
    s = space()
    v = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], float)
    s.assets["m"] = MeshAsset("m", "m", v, np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32))
    s.add_body(model.Body(name="Part", shape="mesh", asset="m", size={}))
    assert any("Part" in w and "bounding box" in w for w in run(s).warnings)


def test_no_log_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = space()
    body(s)
    e = run(s, 0.05)
    e.d.qpos[:] = np.nan
    e._stale = True
    advance(e, 0.05)
    assert os.listdir(tmp_path) == []


def test_step_accumulates_and_caps_catch_up():
    s = space()
    body(s)
    e = run(s)
    for _ in range(10):
        e.step(0.0033)
    assert e.time == pytest.approx(0.032, abs=1e-9)
    t = time.perf_counter()
    e._advance = lambda capture: time.sleep(0.01)
    e.step(0.1)
    e.step(0.0)
    assert time.perf_counter() - t < 0.3


def test_thirty_bodies_faster_than_realtime():
    s = space(ground=True)
    for k in range(3):
        prev = None
        for i in range(10):
            b = body(s, (0.12 * i, k, 0.5), "capsule", dict(radius=0.02, length=0.06), mass=0.1)
            if i % 5:
                s.connect("hinge", prev, b, [0.12 * i - 0.06, k, 0.5], Y, limited=True, damping=0.001,
                          drive="position", target=0.2)
            prev = b
    e = run(s)
    t = time.perf_counter()
    advance(e, 1)
    assert time.perf_counter() - t < 0.8
    assert not e.warnings
