"""The visible triangles stop each other even where the collision shapes have a gap or fill an opening."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest
import trimesh

from interacti import model
from interacti.mathx import quat_axis_angle, quat_from_z
from interacti.model import MeshAsset, Scene
from interacti.physics.engine import PhysicsEngine

ALONG_X = list(quat_from_z([1, 0, 0]))
KINDS = ["free", "slider", "hinge"]


def scene(gravity=False, ground=False):
    s = Scene()
    s.world.gravity_enabled, s.world.ground = gravity, ground
    return s


def box(size, at=(0, 0, 0)):
    m = trimesh.creation.box(np.array(size) * 1000)
    return trimesh.Trimesh(m.vertices / 1000 + at, m.faces, process=False)


def join(*meshes):
    n = np.cumsum([0] + [len(m.vertices) for m in meshes])
    return trimesh.Trimesh(np.vstack([m.vertices for m in meshes]), np.vstack([m.faces + k for m, k in zip(meshes, n)]),
                           process=False)


def mesh(s, m, position=(0, 0, 0), hulls=None, **kw):
    """`hulls` are the meshes MuJoCo collides instead; None = the convex hull of everything."""
    def arrays(x):
        return np.array(x.vertices, float), np.array(x.faces, np.int32)
    a = MeshAsset(model.new_id("mesh"), "mesh", *arrays(m), hulls=[arrays(h) for h in hulls or ()])
    s.assets[a.id] = a
    return s.add_body(model.Body(shape="mesh", size={}, asset=a.id, position=list(position), **kw)).id


def prim(s, size, position=(0, 0, 0), **kw):
    return s.add_body(model.Body(position=list(position), size=dict(zip("xyz", size)), **kw)).id


def wall(s, x=0.03, thickness=0.002, **kw):
    """A plate across the x axis whose collision shape is only a small foot far below."""
    foot = box((0.01, 0.01, 0.01), (0, 0, -0.2))
    return mesh(s, join(box((thickness, 0.1, 0.1)), foot), (x + thickness / 2, 0, 0), [foot], motion="static", **kw)


def engine(s):
    e = PhysicsEngine()
    e.load(s)
    return e


def joint(s, body, kind):
    if kind == "slider":
        c = model.Constraint(type="slider", body_b=body, rot_a=ALONG_X, rot_b=ALONG_X)
    elif kind == "hinge":       # turns about a vertical axis 0.1 m aside, so the block starts out along x
        c = model.Constraint(type="hinge", body_b=body, pos_a=[0, 0.1, 0], pos_b=[0, 0.1, 0])
    else:
        return None
    s.constraints[c.id] = c
    return c.id


def push(e, body, target, steps=150, watch=None):
    start = e.body_state(body).position
    e.begin_drag(body, start)
    e.move_drag(target)
    for _ in range(steps):
        e.step_once()
        if watch:
            watch(e)
    e.end_drag()


def front(e, body, half=0.005):
    """Largest x of a cube."""
    b = e.body_state(body)
    from interacti.mathx import quat_to_mat
    return b.position[0] + np.abs(quat_to_mat(b.rotation)[0]).sum() * half


def mover(s, shape, position=(0, 0, 0), **kw):
    size = (0.01, 0.01, 0.01)
    return prim(s, size, position, mass=0.05, **kw) if shape == "primitive" else mesh(s, box(size), position, mass=0.05, **kw)


# ---------------------------------------------------------------------- stopping
@pytest.mark.parametrize("shape", ["mesh", "primitive"])
@pytest.mark.parametrize("kind", KINDS)
def test_dragging_stops_at_a_wall_the_collision_shapes_miss(kind, shape):
    s = scene()
    w = wall(s)
    b = mover(s, shape)
    joint(s, b, kind)
    e = engine(s)
    seen = []
    push(e, b, [0.08, 0, 0], watch=lambda e: seen.append(front(e, b)))
    assert 0.0295 < max(seen) < 0.0302          # reached it and never went in
    assert {c.body_a for c in e.contacts()} | {c.body_b for c in e.contacts()} == {b, w}
    assert e.warnings == []
    x = e.body_state(b).position[0]
    push(e, b, [-0.02, 0, 0])                   # and it does not stick
    assert e.body_state(b).position[0] < x - 0.02


@pytest.mark.parametrize("off", ["scene", "body", "excluded", "connected"])
def test_switches_that_turn_collisions_off_are_respected(off):
    s = scene()
    w = wall(s, collides=off != "body")
    b = mover(s, "mesh")
    if off == "scene":
        s.collisions_enabled = False
    if off == "excluded":
        s.exclusions.append([b, w])
    if off == "connected":
        c = model.Constraint(type="slider", body_a=w, body_b=b, rot_a=ALONG_X, rot_b=ALONG_X, pos_a=[-0.031, 0, 0])
        s.constraints[c.id] = c
    e = engine(s)
    push(e, b, [0.08, 0, 0])
    assert e.body_state(b).position[0] > 0.07 and e._guard.corrections == 0


def test_collisions_can_be_switched_while_running():
    s = scene()
    wall(s)
    b = mover(s, "mesh")
    e = engine(s)
    push(e, b, [0.08, 0, 0])
    assert front(e, b) < 0.0302
    s.collisions_enabled = False
    assert e.update_parameters(s)
    push(e, b, [0.08, 0, 0])
    assert e.body_state(b).position[0] > 0.07
    s.collisions_enabled = True
    assert e.update_parameters(s)
    push(e, b, [0, 0, 0])
    assert e.body_state(b).position[0] > 0.0369      # held on the other side now


@pytest.mark.parametrize("speed", [2.0, 20.0, 60.0])
def test_fast_parts_do_not_jump_over_a_thin_wall(speed):
    s = scene()
    wall(s, thickness=0.0005)
    b = mover(s, "mesh")
    e = engine(s)
    e.d.qvel[0] = speed
    e._stale = True
    for _ in range(100):
        e.step_once()
        assert front(e, b) < 0.0302
    assert e.warnings == []


def test_two_moving_meshes_stop_each_other_and_keep_their_momentum():
    s = scene()
    foot = box((0.002, 0.002, 0.002))
    a, b = (mesh(s, join(foot, box((0.01, 0.04, 0.04))), (x, 0, 0), [foot], mass=m) for x, m in ((-0.03, 0.1), (0.03, 0.3)))
    e = engine(s)
    e.d.qvel[0], e.d.qvel[6] = 1.0, -1.0
    if e.body_state(a).linear_velocity[0] < 0:
        e.d.qvel[:] *= -1
    e._stale = True
    p = sum(s.bodies[x].mass * e.body_state(x).linear_velocity[0] for x in (a, b))
    for _ in range(80):
        e.step_once()
        assert e.body_state(b).position[0] - e.body_state(a).position[0] > 0.0098
    assert sum(s.bodies[x].mass * e.body_state(x).linear_velocity[0] for x in (a, b)) == pytest.approx(p, rel=0.02)


def test_weight_rests_and_rubs_on_a_missing_shape():
    s = scene(gravity=True)
    s.world.gravity_direction = [0.3, 0, -1]        # like a slope of 17 degrees
    foot = box((0.01, 0.01, 0.01), (0, 0, -0.2))
    mesh(s, join(box((0.4, 0.2, 0.01)), foot), (0, 0, -0.005), [foot], motion="static")
    rough = mesh(s, box((0.04, 0.04, 0.04)), (0, -0.05, 0.0201), friction=0.6)
    smooth = mesh(s, box((0.04, 0.04, 0.04)), (0, 0.05, 0.0201), friction=0.0)
    e = engine(s)
    for _ in range(150):
        e.step_once()
    assert abs(e.body_state(rough).position[0]) < 1e-3
    assert e.body_state(smooth).position[0] > 0.08      # half of 0.29 g for 0.3 s: 0.127 m if nothing catches
    for b in (rough, smooth):
        assert e.body_state(b).position[2] == pytest.approx(0.02, abs=2e-4)
        assert np.abs(e.body_state(b).angular_velocity).max() < 0.1


def test_the_ground_holds_what_the_collision_shape_leaves_out():
    s = scene(gravity=True, ground=True)
    b = mesh(s, box((0.04, 0.04, 0.04)), (0, 0, 0.05), [box((0.01, 0.01, 0.01), (0, 0, 0.01))])
    e = engine(s)
    for _ in range(300):
        e.step_once()
        assert e.body_state(b).position[2] > 0.0195
    assert e.body_state(b).position[2] == pytest.approx(0.02, abs=2e-4)


# ---------------------------------------------------------------------- not stopping
def slotted(clearance, end=0.02):
    """A plate with a slot of 10 mm + clearance along x, closed at x = `end`."""
    w = 0.005 + clearance
    return join(box((0.1, 0.02, 0.01), (0, w + 0.01, 0)), box((0.1, 0.02, 0.01), (0, -w - 0.01, 0)),
                box((0.01, 2 * w, 0.01), (end + 0.005, 0, 0)))


@pytest.mark.parametrize("kind", ["free", "slider"])
@pytest.mark.parametrize("clearance", [1e-4, 0.0, -2e-6])
def test_a_filled_slot_is_open_and_its_end_stops(clearance, kind):
    s = scene()
    mesh(s, slotted(clearance), motion="static")        # one convex hull: MuJoCo sees a solid plate
    b = mesh(s, box((0.01, 0.01, 0.02)), (-0.02, 0, 0), mass=0.01, friction=0.0)
    joint(s, b, kind)
    e = engine(s)
    seen = []
    push(e, b, [0.05, 0, 0], watch=lambda e: seen.append(e.body_state(b).position.copy()))
    seen = np.array(seen)
    assert 0.0148 < seen[:, 0].max() < 0.0152
    assert np.abs(seen[:, 1:]).max() < 5e-4
    push(e, b, [-0.03, 0, 0])
    assert e.body_state(b).position[0] == pytest.approx(-0.03, abs=2e-3)
    assert e.warnings == []


def test_parts_that_overlap_to_begin_with_come_apart_and_collide_from_then_on():
    s = scene()
    wall(s, x=0.0)
    b = mover(s, "mesh")
    e = engine(s)
    for _ in range(50):
        e.step_once()
    assert np.linalg.norm(e.body_state(b).position) < 1e-6      # not thrown out
    push(e, b, [-0.04, 0, 0])
    assert e.body_state(b).position[0] == pytest.approx(-0.04, abs=2e-3)
    push(e, b, [0.05, 0, 0])
    assert front(e, b) < 2e-4


def test_other_parts_move_on_while_one_is_held():
    s = scene()
    wall(s)
    held, free = mover(s, "mesh"), mover(s, "mesh", (0, 0.5, 0))
    e = engine(s)
    for n in e._nodes:
        e.d.qvel[n.vadr] = 3.0 if n.body == held else 0.5 if n.body == free else 0
    e._stale = True
    for _ in range(100):
        e.step_once()
    assert e._guard.corrections and front(e, held) < 0.0302
    assert e.body_state(free).position[0] == pytest.approx(0.1, abs=1e-6)


def test_sliding_over_the_seams_of_a_face_does_not_catch():
    s = scene(gravity=True)
    top = trimesh.creation.box((400, 100, 10))
    for _ in range(4):
        top = top.subdivide()
    foot = box((0.01, 0.01, 0.01), (0, 0, -0.2))
    mesh(s, join(trimesh.Trimesh(top.vertices / 1000, top.faces, process=False), foot), (0, 0, -0.005), [foot],
         motion="static", friction=0.0)
    b = mesh(s, box((0.03, 0.03, 0.03)), (-0.15, 0.003, 0.0151), friction=0.0)
    s.bodies[b].rotation = list(quat_axis_angle([0, 0, 1], 0.2))
    e = engine(s)
    e.d.qvel[0] = 1.0
    e._stale = True
    for _ in range(140):
        e.step_once()
    v = e.body_state(b)
    assert v.linear_velocity[0] == pytest.approx(1.0, abs=0.03) and abs(v.position[2] - 0.015) < 2e-4


@pytest.mark.parametrize("shape", ["primitive", "mesh"])
def test_a_missing_stop_is_as_exact_while_the_collision_shapes_touch_elsewhere(shape):
    """The floor has a collision shape and the stop on it has none; resting on the one must not soften the other."""
    s = scene(gravity=True)
    s.world.gravity_direction = [1, 0, -1]
    floor, stop = box((0.11, 0.6, 0.01), (-0.015, 0, -0.005)), box((0.01, 0.6, 0.03), (0.035, 0, 0.015))
    mesh(s, join(floor, stop), hulls=[floor], motion="static", friction=0.0, restitution=0.0)
    b = mover(s, shape, (0, 0, 0.0051), friction=0.0, restitution=0.0)
    e = engine(s)
    for direction in ([1, 0, -1], [1, 0.5, -1]):        # pressed into the corner, then also pulled along the stop
        s.world.gravity_direction = direction
        assert e.update_parameters(s)
        for _ in range(100):
            e.step_once()
        assert e.body_state(b).position[2] < 0.0051 and 0.0299 < front(e, b) < 0.03006


def test_primitives_alone_are_left_to_mujoco():
    s = scene(gravity=True, ground=True)
    for i in range(3):
        prim(s, (0.02, 0.02, 0.02), (0, 0, 0.02 + 0.03 * i))
    e = engine(s)
    for _ in range(20):
        e.step_once()
    assert not e._guard.watching and e._guard.measured == 0 and not e._guard.scene_bodies


def test_meshes_with_authored_hulls_are_checked_only_against_other_meshes():
    s = scene(ground=True)
    skin = [mesh(s, box((0.02, 0.02, 0.02)), (0.1 * i, 0, 0.1)) for i in range(2)]
    for b in skin:
        s.assets[s.bodies[b].asset].trust_hulls = True
    bar = prim(s, (0.02, 0.02, 0.02), (0.2, 0, 0.1))
    g = engine(s)._guard
    assert not g.watching and not g.scene_bodies
    part = mesh(s, box((0.02, 0.02, 0.02)), (0.3, 0, 0.1))
    g = engine(s)._guard
    pairs = {frozenset(g.scene_bodies[i].id if i >= 0 else "ground" for i in (p.a, p.b)) for p in g._pairs}
    assert pairs == {frozenset((part, x)) for x in (*skin, bar, "ground")}


def test_an_imported_mesh_is_stopped_by_authored_skin():
    s = scene()
    s.assets[s.bodies[wall(s)].asset].trust_hulls = True
    b = mover(s, "mesh")
    e = engine(s)
    push(e, b, [0.1, 0, 0])
    assert e._guard.measured and front(e, b) < 0.0302


def test_the_built_in_hand_keeps_its_designation(tmp_path):
    from interacti.io.project import load_project, save_project
    from interacti.templates.hand import build_hand
    save_project(build_hand("left").with_new_ids(), tmp_path / "hand.interacti")
    s = scene()
    s.merge(load_project(tmp_path / "hand.interacti"))
    assert s.assets and all(a.trust_hulls for a in s.assets.values())
    assert not engine(s)._guard.watching
    mesh(s, box((0.02, 0.02, 0.02)), (0, 0, 1))
    assert engine(s)._guard.watching


def test_distant_and_resting_parts_cost_no_triangle_queries():
    s = scene()
    ball = trimesh.creation.icosphere(subdivisions=5, radius=0.01)
    for i in range(6):
        mesh(s, ball, (0.05 * i, 0, 0))
    e = engine(s)
    for _ in range(20):
        e.step_once()
    assert e._guard.watching and e._guard.measured == 0 and not e._guard._surfaces
