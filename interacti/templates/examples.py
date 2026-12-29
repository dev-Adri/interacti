"""Ready-made example scenes. Every function returns a fresh, ordinary, fully editable Scene."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..mathx import mat_to_quat, quat_axis_angle, quat_conj, quat_from_z, quat_mul, quat_rotate
from ..model import Body, Coupling, PoseControl, Scene
from ._build import (AMBER, BLUE, CORAL, DARK, GREY, PALE, PLUM, SAGE, TEAL, add_link, apply_preset, axis_quat,
                     mesh_body, named, prism, unit)
from .exo import build_exo_example
from .hand import build_hand

Y = (0.0, 1.0, 0.0)
FACE = axis_quat(Y)               # hinge frame for mechanisms that move in the X-Z plane
RAD = np.pi / 180


@dataclass(frozen=True)
class Example:
    key: str
    title: str
    description: str
    build: Callable[[], Scene]


# -- small parts -------------------------------------------------------------------------------------

def _box(s, name, size, at, color=GREY, **kw) -> Body:
    return s.add_body(Body(name=name, shape="box", size=dict(zip("xyz", map(float, size))),
                           position=[float(v) for v in at], color=list(color), **kw))


def _ball(s, name, radius, at, color=CORAL, **kw) -> Body:
    return s.add_body(Body(name=name, shape="sphere", size={"radius": radius}, position=[float(v) for v in at],
                           color=list(color), **kw))


def _rod(s, name, a, b, radius, color=GREY, **kw) -> Body:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return s.add_body(Body(name=name, shape="cylinder", size={"radius": radius, "length": float(np.linalg.norm(b - a))},
                           position=((a + b) / 2).tolist(), rotation=quat_from_z(b - a).tolist(), color=list(color), **kw))


def _meet(p, q, rp, rq, side=1):
    """Point at distance rp from p and rq from q in the X-Z plane (side selects the upper / lower solution)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    r = np.linalg.norm(d)
    a = (rp ** 2 + r ** 2 - rq ** 2) / (2 * r)
    d /= r
    return p + a * d + side * np.sqrt(rp ** 2 - a ** 2) * np.array([-d[2], 0, d[0]])


STATIC = dict(motion="static")


def _scene(name: str, notes: str) -> Scene:
    """An example world. Its mechanisms rely on weight, whatever the default for a new scene is."""
    s = Scene(name=name, notes=notes)
    s.world.gravity_enabled = True
    return s


# -- mechanisms, reused by the playground -------------------------------------------------------------

def _slider_crank(s, at, group, speed=3.5):
    """Motor-driven crank, connecting rod and piston. `at` is the crank centre."""
    at = np.array(at, float)
    crank, rod, y = 0.05, 0.17, np.array([0, -0.028, 0])
    st = dict(group=group, **STATIC)
    _box(s, "Machine bed", (0.42, 0.09, 0.016), (at[0] + 0.12, at[1], 0.008), DARK, **st)
    post = _box(s, "Crank bearing", (0.05, 0.022, at[2] + 0.02 - 0.016), (at[0], at[1] + 0.022, (at[2] + 0.036) / 2), GREY, **st)
    pin = at + [crank * np.cos(2.2), 0, crank * np.sin(2.2)]
    end = at + [np.sqrt(rod ** 2 - (pin - at)[2] ** 2) + (pin - at)[0], 0, 0]
    wheel = _rod(s, "Crank wheel", at + [0, -0.008, 0], at + [0, 0.008, 0], 0.066, BLUE, mass=0.35, group=group)
    link = add_link(s, "Connecting rod", pin + y * 0.6, end + y * 0.6, 0.022, 0.012, Y, color=list(AMBER), mass=0.06, group=group)
    guide = _box(s, "Piston guide", (0.17, 0.05, 0.02), (at[0] + 0.17, at[1] + 0.012, at[2] - 0.035), GREY, **st)
    _box(s, "Guide support", (0.03, 0.04, at[2] - 0.045 - 0.016), (at[0] + 0.17, at[1] + 0.012, (at[2] - 0.045 + 0.016) / 2), GREY, **st)
    piston = _box(s, "Piston", (0.055, 0.042, 0.046), end + [0, 0.012, 0], CORAL, mass=0.15, friction=0.1, group=group)
    s.exclusions += [[piston.id, guide.id], [link.id, guide.id], [wheel.id, piston.id]]
    s.connect("hinge", post.id, wheel.id, at, FACE, name="Crank motor", drive="velocity", target=speed,
              drive_gain=0.6, drive_max=2.5, damping=0.002, group=group)
    s.connect("slider", guide.id, piston.id, end, axis_quat([1, 0, 0]), name="Piston slide", damping=0.5, group=group)
    s.connect("hinge", wheel.id, link.id, pin, FACE, name="Crank pin", group=group)
    s.connect("hinge", link.id, piston.id, end, FACE, name="Wrist pin", group=group)
    s.exclusions.append([post.id, link.id])


def _pendulum(s, at, group, height=0.40, length=0.24, start=60, limit=50):
    """A pendulum between two rubber-like stops (joint limits)."""
    at = np.array(at, float)
    st = dict(group=group, **STATIC)
    _box(s, "Pendulum foot", (0.14, 0.12, 0.016), (at[0], at[1] + 0.02, 0.008), DARK, **st)
    column = _box(s, "Pendulum column", (0.026, 0.02, height + 0.02 - 0.016), (at[0], at[1] + 0.045, (height + 0.036) / 2), GREY, **st)
    top = at + [0, 0, height]
    _rod(s, "Pendulum axle", top + [0, 0.035, 0], top + [0, -0.012, 0], 0.007, DARK, collides=False, **st)
    d = quat_rotate(quat_axis_angle(Y, start * RAD), [0, 0, -1.0])
    arm = add_link(s, "Pendulum rod", top, top + d * length, 0.018, 0.010, Y, color=list(PALE), mass=0.05, group=group)
    bob = _rod(s, "Pendulum bob", top + d * length - [0, 0.014, 0], top + d * length + [0, 0.014, 0], 0.036, CORAL, mass=0.4, group=group)
    s.connect("fixed", arm.id, bob.id, bob.position, name="Bob to rod", group=group)
    c = s.connect("hinge", column.id, arm.id, top, FACE, name="Pendulum pivot", limited=True, lower=-limit * RAD,
                  upper=limit * RAD, damping=0.001, group=group)
    # The zero of the coordinate is straight down.
    c.rot_a = quat_mul(quat_conj(quat_axis_angle(Y, start * RAD)), FACE).tolist()


def _hanging_mass(s, beam, at_top, group, color, damping, label, mass=1.0, stiffness=160.0, lift=0.05, drop=0.20):
    """A block on a coil spring, guided vertically. It starts `lift` above its equilibrium."""
    top = np.array(at_top, float)
    rest = drop - mass * 9.81 / stiffness
    block = _box(s, label, (0.07, 0.07, 0.07), top - [0, 0, drop - lift + 0.035], color, mass=mass, group=group)
    zero = top - [0, 0, drop + 0.035]
    c = s.connect("slider", beam, block.id, zero, name=f"{label} guide", group=group)
    c.pos_b = [0.0, 0.0, 0.0]
    s.connect("spring", beam, block.id, top, name=f"{label} spring", stiffness=stiffness, damping=damping, rest=rest,
              group=group).pos_b = [0.0, 0.0, 0.035]
    return block


def _domino(s, i, at, heading, color, group, size=(0.012, 0.042, 0.084)):
    b = _box(s, f"Domino {i}", size, (at[0], at[1], size[2] / 2), color, mass=0.035, friction=0.45, restitution=0.05, group=group)
    b.rotation = quat_axis_angle([0, 0, 1], heading).tolist()
    return b


_SPLINE_MAX_DIRECT = 64


def _not_a_knot_cubic(u, y, x):
    """Evaluate a not-a-knot cubic spline at `x` using only small NumPy linear algebra."""
    u = np.asarray(u, float)
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    n = len(u)
    h = np.diff(u)
    A = np.zeros((n, n), float)
    rhs = np.zeros((n,) + y.shape[1:], float)
    # Interior continuity equations for the second derivatives.
    for i in range(1, n - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    # Not-a-knot boundary conditions (continuous third derivative at the inner knots).
    A[0, 0], A[0, 1], A[0, 2] = h[1], -(h[0] + h[1]), h[0]
    A[-1, -3], A[-1, -2], A[-1, -1] = h[-1], -(h[-2] + h[-1]), h[-2]
    m = np.linalg.solve(A, rhs)

    k = np.clip(np.searchsorted(u, x, side="right") - 1, 0, n - 2)
    left = u[k + 1] - x
    right = x - u[k]
    hi = h[k]
    if m.ndim > 1:
        left, right, hi = left[:, None], right[:, None], hi[:, None]
    return (m[k] * left ** 3 / (6 * hi) + m[k + 1] * right ** 3 / (6 * hi)
            + (y[k] - m[k] * hi ** 2 / 6) * left / hi
            + (y[k + 1] - m[k + 1] * hi ** 2 / 6) * right / hi)


def _domino_path(s, points, group, colors, spacing=0.036):
    """Evenly spaced dominoes along a smooth path through 2-D points; returns the first position and heading."""
    pts = np.asarray(points, float)
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    x = np.linspace(0, u[-1], 2000)
    if 4 <= len(pts) <= _SPLINE_MAX_DIRECT:
        fine = _not_a_knot_cubic(u, pts, x)
    else:
        from scipy.interpolate import CubicSpline
        fine = CubicSpline(u, pts)(x)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    n = int(along[-1] / spacing) + 1
    for i in range(n):
        k = np.searchsorted(along, i * spacing)
        a, b = fine[max(k - 5, 0)], fine[min(k + 5, len(fine) - 1)]
        c = np.array(colors[0]) * (1 - i / n) + np.array(colors[1]) * i / n
        _domino(s, i + 1, fine[min(k, len(fine) - 1)], np.arctan2(*(b - a)[::-1]), c, group)


def _ramp(s, foot, group, length=0.26, angle=20, radius=0.022, heading=0.0, mass=0.12):
    """A grooved ramp rising backwards from `foot` with a ball waiting near the top."""
    turn = quat_axis_angle([0, 0, 1], heading)
    a = angle * RAD
    q = quat_mul(turn, quat_axis_angle(Y, a))
    foot = np.array([*foot[:2], 0.0])

    def at(x, z):                         # x back along the slope surface, z off the surface
        return foot + quat_rotate(turn, [-x * np.cos(a) + z * np.sin(a), 0, x * np.sin(a) + z * np.cos(a)])

    t = 0.012
    lift = np.array([0, 0, t * np.cos(a) + 0.001])
    st = dict(group=group, friction=0.7, **STATIC)
    deck = _box(s, "Ramp", (length, 0.07, t), at(length / 2, -t / 2) + lift, GREY, **st)
    deck.rotation = q.tolist()
    for side in (-1, 1):
        wall = _box(s, "Ramp rail", (length, 0.008, 0.026), at(length / 2, 0.001) + lift + quat_rotate(turn, [0, side * 0.031, 0]), DARK, **st)
        wall.rotation = q.tolist()
    high = at(length * 0.86, -t)[2] + lift[2]
    leg = at(length * 0.86, -t) + lift
    post = _box(s, "Ramp leg", (0.02, 0.06, high - 0.004), (leg[0], leg[1], (high - 0.004) / 2), DARK, **st)
    post.rotation = turn.tolist()
    return _ball(s, "Ball", radius, at(length * 0.9, radius + 0.0003) + lift, CORAL, mass=mass, friction=0.6,
                 restitution=0.2, group=group)


# -- scenes ------------------------------------------------------------------------------------------------

def playground() -> Scene:
    s = _scene("Mechanism playground", notes=(
        "Several small machines to explore. Turn Simulation on with Space, then drag anything that moves.\n"
        "Try: change the speed of 'Crank motor', soften the spring of the hanging mass, or narrow the limits of "
        "'Pendulum pivot'. Press Home to reset and put the dominoes back up."))
    _slider_crank(s, (-0.36, 0.26, 0.15), "Slider-crank")
    g = "Spring mass"
    x, y = 0.12, 0.27
    _box(s, "Spring stand foot", (0.16, 0.14, 0.016), (x, y + 0.02, 0.008), DARK, group=g, **STATIC)
    _box(s, "Spring stand column", (0.026, 0.026, 0.384), (x, y + 0.075, 0.208), GREY, group=g, **STATIC)
    beam = _box(s, "Spring stand arm", (0.04, 0.14, 0.02), (x, y + 0.02, 0.41), GREY, group=g, **STATIC)
    _hanging_mass(s, beam.id, (x, y, 0.40), g, TEAL, 0.6, "Hanging mass")
    _pendulum(s, (0.41, 0.25, 0), "Pendulum", length=0.20, start=-45)
    _ramp(s, (-0.20, -0.17), "Domino run")
    _domino_path(s, [(-0.13, -0.17), (0.02, -0.17), (0.17, -0.13), (0.28, -0.03), (0.40, 0.02)], "Domino run", (BLUE, SAGE))
    for i, (px, pz) in enumerate(((-0.0325, 0), (0.0325, 0), (0, 1))):
        _box(s, f"Block {i + 1}", (0.05, 0.05, 0.05), (0.34 + px, -0.24, 0.025 + 0.0502 * pz), (AMBER, PLUM, CORAL)[i],
             mass=0.12, group="Blocks")
    return s


def double_pendulum() -> Scene:
    s = _scene("Double pendulum", notes=(
        "Two links, almost no friction: small changes of the starting pose lead to a completely different motion.\n"
        "Try: turn Simulation off, rotate a link by one degree, then turn it on and compare. Add damping to "
        "'Elbow' to calm it down, or press Home to reset."))
    s.world.timestep = 0.001
    top = np.array([0, 0, 0.52])
    _box(s, "Foot", (0.26, 0.20, 0.02), (0, 0.06, 0.01), DARK, **STATIC)
    column = _box(s, "Column", (0.04, 0.03, 0.53), (0, 0.075, 0.285), GREY, **STATIC)
    _rod(s, "Axle", top + [0, 0.06, 0], top + [0, -0.012, 0], 0.008, DARK, collides=False, **STATIC)
    a, b = 125 * RAD, 160 * RAD
    p = top + 0.22 * np.array([np.sin(a), 0, -np.cos(a)])
    q = p + 0.18 * np.array([np.sin(b), 0, -np.cos(b)])
    step = np.array([0, -0.016, 0])
    upper = add_link(s, "Upper link", top, p, 0.032, 0.014, Y, color=list(BLUE), mass=0.25)
    lower = add_link(s, "Lower link", p + step, q + step, 0.028, 0.014, Y, color=list(AMBER), mass=0.16)
    tip = _ball(s, "Tip weight", 0.026, q + step, CORAL, mass=0.15)
    s.connect("fixed", lower.id, tip.id, tip.position, name="Tip to lower link")
    s.connect("hinge", column.id, upper.id, top, FACE, name="Shoulder", damping=0.0004)
    s.connect("hinge", upper.id, lower.id, p, FACE, name="Elbow", damping=0.0002)
    return s


def four_bar() -> Scene:
    s = _scene("Four-bar linkage", notes=(
        "A motor turns the short crank; the coupler drives the rocker back and forth.\n"
        "Try: select 'Motor' and change its speed or force ceiling, hold the rocker with the mouse, or change a "
        "link and see whether the crank can still make a full turn (shortest + longest <= sum of the others)."))
    _box(s, "Bed", (0.50, 0.12, 0.02), (0.03, 0.02, 0.01), DARK, **STATIC)
    a, d = np.array([-0.13, 0, 0.14]), np.array([0.14, 0, 0.14])
    pa = _box(s, "Motor post", (0.045, 0.024, 0.145), (a[0], 0.032, 0.0925), GREY, **STATIC)
    pd = _box(s, "Rocker post", (0.045, 0.024, 0.145), (d[0], 0.032, 0.0925), GREY, **STATIC)
    b = a + 0.08 * np.array([np.cos(1.0), 0, np.sin(1.0)])
    c = _meet(b, d, 0.25, 0.20, 1)
    y = np.array([0, -0.017, 0])
    crank = add_link(s, "Crank", a, b, 0.032, 0.014, Y, color=list(CORAL), mass=0.12)
    rocker = add_link(s, "Rocker", d, c, 0.032, 0.014, Y, color=list(TEAL), mass=0.20)
    # The coupler is a triangular plate whose apex traces a coupler curve.
    along = unit(c - b)
    up = np.array([-along[2], 0, along[0]])
    centre = (b + c) / 2
    corners = np.array([[-0.125, 0], [0.125, 0], [0.0, 0.10]])
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    rim = 0.016 * np.column_stack([np.cos(t), np.sin(t)])
    v, f = prism(np.vstack([k + rim for k in corners]), 0.014)
    coupler = mesh_body(s, "Coupler plate", v, f, position=(centre + y).tolist(), color=list(AMBER), mass=0.20,
                        rotation=mat_to_quat(np.column_stack([along, up, np.cross(along, up)])).tolist())
    pen = _ball(s, "Tracer", 0.013, centre + up * 0.10 + y * 2, BLUE, mass=0.01, collides=False)
    s.connect("fixed", coupler.id, pen.id, pen.position, name="Tracer to coupler")
    s.connect("hinge", pa.id, crank.id, a, FACE, name="Motor", drive="velocity", target=3.0, drive_gain=0.8, drive_max=3.0)
    s.connect("hinge", crank.id, coupler.id, b, FACE, name="Crank pin", damping=0.0005)
    s.connect("hinge", pd.id, rocker.id, d, FACE, name="Rocker pivot", damping=0.001)
    s.connect("hinge", coupler.id, rocker.id, c, FACE, name="Rocker pin", damping=0.0005)
    s.exclusions += [[crank.id, rocker.id], [pa.id, coupler.id], [pd.id, coupler.id]]
    return s


def slider_crank() -> Scene:
    s = _scene("Slider-crank", notes=(
        "Rotation becomes straight-line motion, as in an engine or a pump.\n"
        "Try: plot 'Piston slide' against 'Crank motor', reverse the motor speed, or block the piston and watch the "
        "motor stall at its force ceiling."))
    _slider_crank(s, (-0.12, 0, 0.15), "", 4.0)
    return s


def suspension() -> Scene:
    s = _scene("Spring and damper", notes=(
        "Three equal masses on equal springs, released together. Only the damping differs: almost none, light, and "
        "close to critical.\nTry: change stiffness, damping or mass and compare how quickly each one settles."))
    _box(s, "Foot", (0.56, 0.20, 0.02), (0, 0.04, 0.01), DARK, **STATIC)
    for x in (-0.25, 0.25):
        _box(s, "Column", (0.03, 0.03, 0.46), (x, 0.09, 0.25), GREY, **STATIC)
    beam = _box(s, "Beam", (0.53, 0.15, 0.024), (0, 0.03, 0.492), GREY, **STATIC)
    for x, c, d, name in ((-0.15, CORAL, 0.15, "Undamped mass"), (0, AMBER, 3.0, "Lightly damped mass"),
                          (0.15, TEAL, 22.0, "Well damped mass")):
        _hanging_mass(s, beam.id, (x, 0, 0.48), "", c, d, name, lift=0.07, drop=0.25)
    return s


def newtons_cradle() -> Scene:
    s = _scene("Newton's cradle", notes=(
        "One ball in, one ball out: momentum passes through the row.\n"
        "Try: turn Simulation off, swing two balls out, then turn it on with Space, or lower the restitution of the "
        "balls to see the energy fade. Press Home to reset."))
    s.world.timestep = 0.0005
    r, top, n = 0.027, 0.36, 5
    _box(s, "Foot", (0.40, 0.22, 0.018), (0, 0, 0.009), DARK, **STATIC)
    for x in (-0.185, 0.185):
        for y in (-0.095, 0.095):
            _rod(s, "Post", (x, y, 0.018), (x, y, top + 0.006), 0.006, GREY, **STATIC)
    rails = [_rod(s, "Rail", (-0.191, y, top), (0.191, y, top), 0.006, GREY, **STATIC) for y in (-0.095, 0.095)]
    pitch, drop = 2 * r + 0.0004, 0.24
    for i in range(n):
        x = (i - (n - 1) / 2) * pitch
        swing = 38 * RAD if i == 0 else 0.0
        pivot = np.array([x, 0, top])
        q = quat_axis_angle(Y, swing)
        at = pivot + quat_rotate(q, [0, 0, -drop])
        ball = _ball(s, f"Ball {i + 1}", r, at, CORAL if i == 0 else PALE, mass=0.2, friction=0.0, restitution=0.98)
        ball.rotation = q.tolist()
        for y in (-0.095, 0.095):
            wire = _rod(s, f"Wire {i + 1}", pivot + [0, y, 0], at, 0.0009, DARK, mass=0.0003, collides=False)
            s.connect("fixed", ball.id, wire.id, at, name=f"Wire {i + 1} to ball")
        c = s.connect("hinge", rails[0].id, ball.id, pivot, FACE, name=f"Swing {i + 1}", damping=0.00002)
        c.rot_b = FACE.tolist()
    return s


def hinge_limits() -> Scene:
    s = _scene("Joint limits playground", notes=(
        "Four joints with visible end stops: a self-closing door, a falling flap, a sliding block and a ball joint "
        "with a cone limit.\nTry: turn on the limits display, select a joint and drag its limit values, or switch "
        "'limited' off and turn the simulation on again with Space."))
    # Door with a return spring.
    g = "Door"
    _box(s, "Door sill", (0.24, 0.06, 0.012), (-0.27, 0.16, 0.006), DARK, group=g, **STATIC)
    jamb = _box(s, "Door jamb", (0.022, 0.03, 0.28), (-0.377, 0.16, 0.152), GREY, group=g, **STATIC)
    pivot = np.array([-0.362, 0.142, 0.152])
    q = quat_axis_angle([0, 0, 1], -85 * RAD)
    door = _box(s, "Door", (0.20, 0.014, 0.25), pivot + quat_rotate(q, [0.104, 0, 0]), BLUE, mass=0.5, group=g)
    door.rotation = q.tolist()
    c = s.connect("hinge", jamb.id, door.id, pivot, name="Door hinge", limited=True, lower=-100 * RAD, upper=0.0,
                  stiffness=0.10, rest=0.0, damping=0.03, group=g)
    c.rot_a = [1.0, 0.0, 0.0, 0.0]
    c.rot_b = [1.0, 0.0, 0.0, 0.0]
    # A flap that falls onto its stop.
    g = "Flap"
    _box(s, "Flap foot", (0.10, 0.12, 0.016), (0.02, 0.16, 0.008), DARK, group=g, **STATIC)
    post = _box(s, "Flap post", (0.03, 0.03, 0.22), (0.02, 0.18, 0.126), GREY, group=g, **STATIC)
    pivot = np.array([0.02, 0.14, 0.22])
    start = -75 * RAD                                  # negative = raised; zero = horizontal
    q = quat_axis_angle(Y, start)
    flap = _box(s, "Flap", (0.17, 0.045, 0.014), pivot + quat_rotate(q, [0.09, 0, 0]), CORAL, mass=0.2, group=g)
    flap.rotation = q.tolist()
    c = s.connect("hinge", post.id, flap.id, pivot, FACE, name="Flap hinge", limited=True, lower=-80 * RAD,
                  upper=35 * RAD, damping=0.004, group=g)
    c.rot_b = FACE.tolist()
    # A block sliding between two stops on an inclined rail.
    g = "Slider"
    tilt = quat_axis_angle(Y, 14 * RAD)
    mid = np.array([-0.20, -0.14, 0.085])
    rail = _box(s, "Rail", (0.36, 0.03, 0.014), mid, GREY, group=g, **STATIC)
    rail.rotation = tilt.tolist()
    for x, h in ((-0.12, 0.105), (0.12, 0.045)):
        _box(s, "Rail leg", (0.018, 0.05, h), (mid[0] + x, mid[1], h / 2), DARK, group=g, **STATIC)
    axis = quat_rotate(tilt, [1, 0, 0])
    normal = quat_rotate(tilt, [0, 0, 1])
    zero = mid + normal * 0.029
    block = _box(s, "Sliding block", (0.06, 0.05, 0.04), zero - axis * 0.12, AMBER, mass=0.25, group=g)
    block.rotation = tilt.tolist()
    c = s.connect("slider", rail.id, block.id, zero, axis_quat(axis), name="Block slide", limited=True, lower=-0.13,
                  upper=0.13, damping=0.4, group=g)
    c.pos_b = [0.0, 0.0, 0.0]
    # A joystick-like ball joint, upside down so that gravity does the work.
    g = "Ball joint"
    _box(s, "Ball joint foot", (0.14, 0.14, 0.016), (0.28, 0.02, 0.008), DARK, group=g, **STATIC)
    _box(s, "Ball joint column", (0.024, 0.024, 0.32), (0.28, 0.075, 0.176), GREY, group=g, **STATIC)
    arm = _box(s, "Ball joint arm", (0.03, 0.11, 0.02), (0.28, 0.032, 0.346), GREY, group=g, **STATIC)
    pivot = np.array([0.28, 0.0, 0.322])
    q = quat_axis_angle(unit([0.8, 1, 0]), 32 * RAD)
    bell = s.add_body(Body(name="Bell", shape="cone", size={"radius": 0.045, "length": 0.13}, mass=0.3, group=g,
                           position=(pivot + quat_rotate(q, [0, 0, -0.095])).tolist(), rotation=q.tolist(), color=list(TEAL)))
    c = s.connect("ball", arm.id, bell.id, pivot, name="Bell joint", limited=True, lower=0.0, upper=35 * RAD,
                  damping=0.0015, group=g)
    c.rot_b = [1.0, 0.0, 0.0, 0.0]
    return s


def domino_run() -> Scene:
    s = _scene("Domino run", notes=(
        "The ball rolls down the ramp and starts the chain.\n"
        "Try: remove one domino, change their friction, or drag the ball back and press Home to reset."))
    _ramp(s, (-0.36, -0.22), "Ramp")
    _domino_path(s, [(-0.29, -0.22), (-0.10, -0.23), (0.12, -0.22), (0.28, -0.13), (0.28, 0.03), (0.12, 0.09),
                     (-0.10, 0.06), (-0.28, 0.12), (-0.28, 0.25), (-0.12, 0.31), (0.12, 0.30), (0.34, 0.30)], "Dominoes",
                 (BLUE, AMBER))
    return s


def compliant_gripper() -> Scene:
    s = _scene("Compliant gripper", notes=(
        "The jaws are driven, but every finger has two sprung joints that let it wrap around whatever it holds.\n"
        "Try: turn Simulation on with Space, wait for the grip, then choose the 'Lift' preset. Change the stiffness "
        "of the flexures or swap the ball for another shape."))
    s.world.timestep = 0.001
    _box(s, "Foot", (0.26, 0.24, 0.02), (0, 0.06, 0.01), DARK, **STATIC)
    column = _box(s, "Column", (0.05, 0.03, 0.50), (0, 0.13, 0.27), GREY, **STATIC)
    _rod(s, "Pedestal", (0, 0, 0.02), (0, 0, 0.105), 0.022, GREY, friction=0.9, **STATIC)
    carriage = _box(s, "Lift carriage", (0.22, 0.05, 0.035), (0, 0.0, 0.32), PALE, mass=0.4)
    bracket = _box(s, "Carriage bracket", (0.05, 0.08, 0.05), (0, 0.068, 0.32), DARK, mass=0.1, collides=False)
    s.connect("fixed", carriage.id, bracket.id, bracket.position, name="Bracket to carriage")
    lift = s.connect("slider", column.id, carriage.id, carriage.position, name="Lift", limited=True, lower=-0.01,
                     upper=0.13, drive="position", drive_gain=1500.0, drive_max=40.0, damping=120.0)
    _ball(s, "Ball to grip", 0.035, (0, 0, 0.1402), CORAL, mass=0.10, friction=1.0, restitution=0.0)
    jaws = []
    for side, label in ((-1, "Left"), (1, "Right")):
        x = side * 0.082
        jaw = _box(s, f"{label} jaw", (0.026, 0.04, 0.05), (x, 0, 0.2765), BLUE, mass=0.08)
        j = s.connect("slider", carriage.id, jaw.id, (x, 0, 0.30), axis_quat([-side, 0, 0]), name=f"{label} jaw slide",
                      limited=True, lower=-0.005, upper=0.06, damping=25.0, drive="position", drive_gain=900.0, drive_max=10.0)
        jaws.append(j)
        parent, z = jaw, 0.2515
        for part, length, k in (("finger", 0.075, 1.8), ("fingertip", 0.062, 0.9)):
            link = _box(s, f"{label} {part}", (0.012, 0.036, length - 0.004), (x, 0, z - length / 2), AMBER if part == "finger" else TEAL,
                        mass=0.02, friction=1.2, restitution=0.0)
            s.connect("hinge", parent.id, link.id, (x, 0, z), axis_quat([0, side, 0]), name=f"{label} {part} flexure",
                      limited=True, lower=-40 * RAD, upper=40 * RAD, stiffness=k, rest=(0.0 if part == "finger" else 14 * RAD),
                      damping=0.006)
            parent, z = link, z - length
    k = Coupling(name="Jaws move together", leader=jaws[0].id, follower=jaws[1].id)
    s.couplings[k.id] = k
    for name, joints, hi in (("Grip", jaws, 0.055), ("Lift height", [lift], 0.12)):
        p = PoseControl(name=name, group="Gripper", channels=[
            {"constraint": j.id, "axis": 0, "at0": 0.0, "at1": hi} for j in joints])
        s.controls[p.id] = p
    grip, up = s.controls
    s.presets = {"Open": {grip: 0.0, up: 0.0}, "Grip": {grip: 1.0, up: 0.0}, "Lift": {grip: 1.0, up: 1.0}}
    apply_preset(s, "Grip")                # the jaws start open and close when simulated
    return s


def hand() -> Scene:
    s = build_hand("right")
    s.world.gravity_enabled = False
    s.notes = ("Gravity is off so you can pose the hand without external forces. Press Shift+G to turn it on.\n"
               + s.notes)
    return s


def hand_grasp() -> Scene:
    s = build_hand("right")
    s.name = "Hand grasping objects"
    s.world.gravity_enabled = True
    s.notes = ("Turn Simulation on with Space: the hand closes around the bar. Then choose 'Lift' to raise it by "
               "bending the wrist, or 'Release' to let go. The ball and the block are there to be picked up or dragged "
               "into the hand.\n" + s.notes.splitlines()[-1])
    ids = {c.name: c.id for c in s.controls.values()}

    def pose(curl, opposition, thumb, wrist):
        values = {ids[f"{f} curl"]: curl for f in ("Index", "Middle", "Ring", "Little")}
        return {**values, ids["Finger spread"]: 0.05, ids["Thumb opposition"]: opposition, ids["Thumb curl"]: thumb,
                ids["Wrist flexion"]: wrist, ids["Wrist deviation"]: 0.0}
    s.presets = {"Release": pose(0.22, 0.80, 0.0, 5), "Grasp": pose(0.80, 0.85, 0.45, 5), "Lift": pose(0.80, 0.85, 0.45, -35), **s.presets}
    apply_preset(s, "Release", move=True)
    palm = named(s.bodies, "Palm")
    centre = np.array(palm.position) + quat_rotate(palm.rotation, [0.100, 0.0, -0.0385])
    _rod(s, "Bar", centre - [0, 0.075, 0], centre + [0, 0.075, 0], 0.018, TEAL, mass=0.12, friction=1.0, restitution=0.0)
    for y in (-0.066, 0.066):
        h = centre[2] - 0.0182
        _box(s, "Bar rest", (0.02, 0.008, h), (centre[0], y, h / 2), GREY, **STATIC)
    _box(s, "Table", (0.16, 0.12, 0.03), (0.24, -0.14, 0.015), GREY, **STATIC)
    _ball(s, "Soft ball", 0.03, (0.21, -0.14, 0.0601), CORAL, mass=0.06, friction=1.0)
    _box(s, "Block", (0.04, 0.04, 0.04), (0.28, -0.14, 0.0501), AMBER, mass=0.06, friction=0.9)
    apply_preset(s, "Grasp")
    return s


EXAMPLES: list[Example] = [
    Example("playground", "Mechanism playground", "A slider-crank, a hanging mass, a pendulum and a domino run on one stage.", playground),
    Example("hand", "Articulated hand", "A complete hand with pose sliders, grips and gentle joint drives.", hand),
    Example("exoskeleton", "Finger exoskeleton", "Elastic cords and remote-pivot linkages help the fingers open.", build_exo_example),
    Example("hand_grasp", "Hand grasping objects", "Grasp a bar, lift it with the wrist and let go.", hand_grasp),
    Example("gripper", "Compliant gripper", "Sprung fingers adapt to the object they hold.", compliant_gripper),
    Example("four_bar", "Four-bar linkage", "A motor-driven crank rocks an output lever.", four_bar),
    Example("slider_crank", "Slider-crank", "Turns rotation into straight-line motion.", slider_crank),
    Example("double_pendulum", "Double pendulum", "Simple parts, chaotic motion.", double_pendulum),
    Example("suspension", "Spring and damper", "Three masses that differ only in damping.", suspension),
    Example("cradle", "Newton's cradle", "Momentum and energy passing through a row of balls.", newtons_cradle),
    Example("limits", "Joint limits playground", "A door, flap, slider and ball joint with end stops.", hinge_limits),
    Example("dominoes", "Domino run", "A ball starts a long chain reaction.", domino_run),
]
