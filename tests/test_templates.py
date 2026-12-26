"""Templates: structure, anatomy, and short real simulations of every scene."""
import itertools

import mujoco
import numpy as np
import pytest
import trimesh

from interacti.geometry import body_bounds, body_mesh
from interacti.mathx import quat_rotate, quat_to_mat
from interacti.model import Scene
from interacti.physics.engine import PhysicsEngine
from interacti.templates._build import apply_preset, drive_values, named
from interacti.templates.examples import EXAMPLES, compliant_gripper, domino_run, hand_grasp
from interacti.templates.exo import build_exo_example
from interacti.templates.hand import FINGERS, build_hand

BY_KEY = {e.key: e for e in EXAMPLES}
HAND_PRESETS = ("Open", "Relaxed", "Fist", "Pinch", "Point", "Hook grip", "Cylinder grip")
DEG = 180 / np.pi


# -- helpers: an overlap check that is independent of the physics engine ---------------------------------

def connected_or_excluded(scene):
    skip = {frozenset(p) for p in scene.exclusions}
    skip |= {frozenset((c.body_a, c.body_b)) for c in scene.constraints.values()
             if c.enabled and not c.collide_connected and c.type not in ("spring", "distance")}
    return skip


class Overlaps:
    """Signed distances between the collision shapes of a scene."""

    def __init__(self, scene):
        self.scene = scene
        spec = mujoco.MjSpec()
        self.geoms = {}
        for b in scene.bodies.values():
            if not b.collides:
                continue
            body = spec.worldbody.add_body(name=b.id, mocap=True)
            v, f = body_mesh(scene, b)
            hulls = scene.assets[b.asset].hulls if b.shape == "mesh" else []
            self.geoms[b.id] = []
            for i, (hv, _) in enumerate(hulls or [(v, f)]):
                name = f"{b.id}_{i}"
                h = trimesh.convex.convex_hull(np.asarray(hv) * b.scale)
                spec.add_mesh(name=name, uservert=h.vertices.ravel(), userface=h.faces.ravel())
                body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, mass=1)
                self.geoms[b.id].append(name)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.skip = connected_or_excluded(scene)

    def distance(self, a, b, far=0.05):
        return min(mujoco.mj_geomDistance(self.model, self.data, self.model.geom(x).id, self.model.geom(y).id, far, None)
                   for x in self.geoms[a] for y in self.geoms[b])

    def update(self):
        for b in self.scene.bodies.values():
            if b.id in self.geoms:
                m = self.model.body(b.id).mocapid[0]
                self.data.mocap_pos[m], self.data.mocap_quat[m] = b.position, b.rotation
        mujoco.mj_forward(self.model, self.data)

    def deepest(self, tolerance=0.0):
        """[(depth in m, name, name)] for pairs that can collide and overlap by more than the tolerance."""
        self.update()
        out = []
        s = self.scene.bodies
        for a, b in itertools.combinations(self.geoms, 2):
            if s[a].motion == s[b].motion == "static" or frozenset((a, b)) in self.skip:
                continue
            d = self.distance(a, b, 0.001)
            if d < -tolerance:
                out.append((-d, s[a].name, s[b].name))
        return sorted(out, reverse=True)


def start(scene):
    engine = PhysicsEngine()
    engine.load(scene)
    return engine


def use(engine, scene, preset, seconds):
    apply_preset(scene, preset)
    assert engine.update_parameters(scene)
    engine.step(seconds)


def angles(engine, scene, name):
    s = engine.constraint_state(named(scene.constraints, name).id)
    return s.value * DEG, s.value2 * DEG


def fastest(engine, scene):
    return max(engine.body_state(b).speed for b in scene.bodies)


def tip_gap(engine, scene):
    """Surface distance between thumb and index fingertips in the simulated pose."""
    s = scene.snapshot()
    for b, (p, q) in engine.poses().items():
        s.bodies[b].position, s.bodies[b].rotation = p.tolist(), q.tolist()
    o = Overlaps(s)
    o.update()
    return o.distance(named(s.bodies, "Index distal").id, named(s.bodies, "Thumb distal").id)


def limit_excess(engine, scene):
    worst = 0.0
    for c in scene.constraints.values():
        if c.type in ("hinge", "universal"):
            s = engine.constraint_state(c.id)
            if c.limited:
                worst = max(worst, s.value - c.upper, c.lower - s.value)
            if c.limited2:
                worst = max(worst, s.value2 - c.upper2, c.lower2 - s.value2)
    return worst * DEG


# -- hand structure ------------------------------------------------------------------------------------------

def test_hand_size_and_mass():
    s = build_hand()
    s.validate()
    apply_preset(s, "Open", move=True)
    wrist = s.world_frame(named(s.constraints, "Wrist"))[0]
    v, _ = body_mesh(s, tip := named(s.bodies, "Middle distal"))
    reach = np.linalg.norm(v @ quat_to_mat(tip.rotation).T + tip.position - wrist, axis=1).max()
    assert reach == pytest.approx(0.19, abs=0.003)
    moving = [b.mass for b in s.bodies.values() if b.motion == "dynamic"]
    assert len(moving) == 16 and sum(moving) == pytest.approx(0.40, rel=1e-6)
    assert "not medical" in s.notes


def test_segment_proportions():
    s = build_hand()

    def at(name):
        return s.world_frame(named(s.constraints, name))[0]
    proximal = {f: np.linalg.norm(at(f"{f} PIP") - at(f"{f} MCP")) for f in FINGERS}
    middle = {f: np.linalg.norm(at(f"{f} DIP") - at(f"{f} PIP")) for f in FINGERS}
    assert proximal["Middle"] > proximal["Ring"] > proximal["Index"] > proximal["Little"]
    for f, (_, _, (p, m, _), _, _) in FINGERS.items():
        assert proximal[f] == pytest.approx(p / 1000, abs=1e-6)
        assert middle[f] == pytest.approx(m / 1000, abs=1e-6)
        assert 0.5 < middle[f] / proximal[f] < 0.68
    assert np.linalg.norm(at("Thumb MCP") - at("Thumb CMC")) == pytest.approx(0.0462, abs=1e-6)
    double = build_hand(length=0.38)
    a, b = (np.linalg.norm(x.world_frame(named(x.constraints, "Index PIP"))[0]
                           - x.world_frame(named(x.constraints, "Index MCP"))[0]) for x in (s, double))
    assert b == pytest.approx(2 * a)


@pytest.mark.parametrize("name, kind, first, second", [
    ("Wrist", "universal", (-70, 75), (-20, 35)), ("Index MCP", "universal", (-20, 90), (-20, 20)),
    ("Little PIP", "hinge", (0, 105), None), ("Ring DIP", "hinge", (-5, 75), None),
    ("Thumb MCP", "hinge", (0, 55), None), ("Thumb IP", "hinge", (-10, 80), None)])
def test_joint_limits(name, kind, first, second):
    c = named(build_hand().constraints, name)
    assert c.type == kind and c.limited
    assert np.degrees([c.lower, c.upper]) == pytest.approx(first)
    assert c.limited2 == (second is not None)
    if second:
        assert np.degrees([c.lower2, c.upper2]) == pytest.approx(second)


def test_dip_follows_pip():
    s = build_hand()
    assert len(s.couplings) == 4 and all(k.ratio == pytest.approx(0.67) for k in s.couplings.values())


def test_left_is_a_mirror_in_every_preset():
    right, left = build_hand("right"), build_hand("left")
    for preset in HAND_PRESETS:
        apply_preset(right, preset, move=True)
        apply_preset(left, preset, move=True)
        for a, b in zip(right.bodies.values(), left.bodies.values(), strict=True):
            assert a.name == b.name and a.mass == pytest.approx(b.mass)
            va, vb = (body_mesh(s, x)[0] @ quat_to_mat(x.rotation).T + x.position for s, x in ((right, a), (left, b)))
            if a.shape == "mesh":
                assert np.allclose(va * [1, -1, 1], vb, atol=1e-9)
    for asset in left.assets.values():              # faces still point outwards
        assert trimesh.Trimesh(asset.vertices, asset.faces, process=False).volume > 0


def test_bad_arguments():
    with pytest.raises(ValueError):
        build_hand("middle")
    with pytest.raises(ValueError):
        build_hand(length=0)


# -- hand simulation --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("side, preset", [("right", p) for p in HAND_PRESETS] + [("left", "Fist"), ("left", "Pinch")])
def test_preset_is_reached_and_held(side, preset):
    s = build_hand(side)
    e = start(s)
    apply_preset(s, preset)
    assert e.update_parameters(s)
    worst = 0.0
    for _ in range(40):
        e.step(0.05)
        worst = max(worst, limit_excess(e, s))
    assert worst < 3 and not e.warnings
    speeds = []
    for _ in range(10):
        e.step(0.02)
        speeds.append(fastest(e, s))
    assert max(speeds) < 0.005                      # m/s: at rest, no jitter
    for cid, target in drive_values(s).items():
        state = e.constraint_state(cid)
        assert np.degrees([state.value, state.value2]) == pytest.approx(np.degrees(target), abs=7), s.constraints[cid].name
    if preset == "Pinch":
        assert tip_gap(e, s) < 0.004


def test_fist_repeatedly_does_not_tunnel():
    s = build_hand()
    e = start(s)
    for preset in ("Fist", "Open", "Fist"):
        use(e, s, preset, 1.5)
    posed = s.snapshot()
    for b, (p, q) in e.poses().items():
        posed.bodies[b].position, posed.bodies[b].rotation = p.tolist(), q.tolist()
    assert Overlaps(posed).deepest(0.0015) == []


def test_finger_yields_to_a_drag_and_stays():
    s = build_hand()
    e = start(s)
    e.step(0.3)
    tip = named(s.bodies, "Index distal").id
    before = e.body_state(tip).position
    e.begin_drag(tip, before)
    e.move_drag(before + [0, 0, 0.06])
    e.step(1.0)
    assert e.body_state(tip).position[2] - before[2] > 0.02
    released = e.body_state(tip).position
    e.end_drag()
    e.step(1.5)
    assert np.linalg.norm(e.body_state(tip).position - released) < 0.003


# -- exoskeleton -------------------------------------------------------------------------------------------------

def test_exo_cords_extend_a_passive_finger():
    s = build_exo_example()
    e = start(s)
    first = angles(e, s, "Index MCP")[0], angles(e, s, "Index PIP")[0]
    e.step(3)
    assisted = angles(e, s, "Index MCP")[0], angles(e, s, "Index PIP")[0]
    assert named(s.constraints, "Index MCP").drive == named(s.constraints, "Index PIP").drive == "off"
    assert first[0] - assisted[0] > 25 and first[1] - assisted[1] > 25
    use(e, s, "No assistance", 3)
    assert angles(e, s, "Index MCP")[0] > assisted[0] + 15      # droops without tension
    use(e, s, "Assisted", 3)
    assert angles(e, s, "Index MCP")[0] == pytest.approx(assisted[0], abs=3)


def test_exo_is_stable_while_curling():
    s = build_exo_example()
    for name in ("Index MCP", "Index PIP"):
        named(s.constraints, name).drive = "position"
    curl = [named(s.controls, f"{f} curl").id for f in ("Index", "Middle")]
    e = start(s)
    for value in (0.9, 0.05, 0.9):
        for c in curl:
            s.apply_control(c, value)
        assert e.update_parameters(s)
        for _ in range(15):
            e.step(0.1)
            assert max(e.constraint_state(c).error for c in s.constraints) < 0.0015
    assert fastest(e, s) < 0.01 and limit_excess(e, s) < 3 and not e.warnings
    for f in ("Index", "Middle"):
        assert angles(e, s, f"{f} MCP")[0] == pytest.approx(0.9 * 85, abs=8)


# -- all examples --------------------------------------------------------------------------------------------------

def test_gallery_listing():
    assert EXAMPLES[0].key == "playground"
    assert len(BY_KEY) == len(EXAMPLES) and {"hand", "hand_grasp", "exoskeleton", "four_bar", "cradle"} <= set(BY_KEY)
    assert all(e.title and e.description for e in EXAMPLES)


@pytest.mark.parametrize("key", BY_KEY)
def test_example_starts_assembled(key):
    s = BY_KEY[key].build()
    s.validate()
    assert s.notes and not any(b.name == "Body" for b in s.bodies.values())
    for b in s.bodies.values():
        assert body_bounds(s, b)[0][2] > -1e-6, b.name
    for c in s.constraints.values():
        assert c.name != "Constraint"
        a, b = s.world_frame(c, "a")[0], s.world_frame(c, "b")[0]
        if c.type == "slider":
            z = quat_rotate(s.world_frame(c, "a")[1], [0, 0, 1])
            assert np.linalg.norm(np.cross(b - a, z)) < 1e-6, c.name
        elif c.type not in ("spring", "distance"):
            assert np.linalg.norm(b - a) < 1e-6, c.name
    assert Overlaps(s).deepest(1e-5) == []
    copy = Scene.from_dict(s.to_dict(), s.assets)
    assert len(copy.bodies) == len(s.bodies)


@pytest.mark.parametrize("key", BY_KEY)
def test_example_runs(key):
    s = BY_KEY[key].build()
    e = start(s)
    assert e.warnings == []
    travel = 0.0
    before = {b: p for b, (p, _) in e.poses().items()}
    for i in range(25):
        e.step(0.2)
        poses = e.poses()
        assert all(np.isfinite(p).all() and np.isfinite(q).all() for p, q in poses.values())
        assert fastest(e, s) < 8
        if s.constraints:
            assert max(e.constraint_state(c).error for c in s.constraints) < 0.002
        if i < 15:
            travel = max(travel, max(np.linalg.norm(p - before[b]) for b, (p, _) in poses.items()))
    assert e.warnings == [] and e.time == pytest.approx(5, abs=0.01)
    if key != "hand":                               # the hand waits for its sliders
        assert travel > 0.02


def test_every_domino_falls():
    s = domino_run()
    e = start(s)
    e.step(4)
    for b in s.bodies.values():
        if b.name.startswith("Domino"):
            assert abs(quat_rotate(e.body_state(b.id).rotation, [0, 0, 1])[2]) < 0.9, b.name


@pytest.mark.parametrize("build, grip, thing, height", [(hand_grasp, "Grasp", "Bar", 0.02), (compliant_gripper, "Grip", "Ball to grip", 0.08)])
def test_grip_lifts_and_holds(build, grip, thing, height):
    s = build()
    e = start(s)
    body = named(s.bodies, thing).id
    z = e.body_state(body).position[2]
    use(e, s, grip, 1.5)
    use(e, s, "Lift", 2.5)
    up = e.body_state(body).position[2]
    assert up > z + height
    e.step(2)
    assert e.body_state(body).position[2] == pytest.approx(up, abs=0.004)


def test_templates_can_be_inserted_twice():
    template = build_exo_example()
    scene = Scene()
    scene.merge(template.with_new_ids())
    scene.merge(template.with_new_ids(), offset=(0, 0.4, 0))
    scene.validate()
    assert len(scene.bodies) == 2 * len(template.bodies) and len(scene.exclusions) == 2 * len(template.exclusions)
    e = start(scene)
    e.step(0.5)
    assert e.warnings == [] and np.isfinite(fastest(e, scene))
