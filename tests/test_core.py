import json

import numpy as np
import pytest

from interacti.mathx import (compose, euler_to_quat, mat_to_quat, quat_axis_angle, quat_from_z, quat_mul, quat_rotate,
                             quat_to_euler, quat_to_mat, relative)
from interacti.model import Body, Constraint, Coupling, PoseControl, Scene
from interacti.session import Session


class StubEngine:
    def __init__(self):
        self.time, self.warnings, self.loads = 0.0, [], []

    def load(self, scene, keep_state=False):
        self.scene = scene
        self.loads.append(keep_state)
        if not keep_state:
            self.time = 0.0

    def update_parameters(self, scene): return False
    def step(self, s): self.time += s
    def step_once(self): self.time += .002
    def reset(self): self.time = 0.0
    def end_drag(self): pass
    def poses(self): return {b.id: (np.array(b.position, float), np.array(b.rotation, float)) for b in self.scene.bodies.values()}


@pytest.fixture
def session(qtbot):
    return Session(StubEngine())


def pair(session, **kw):
    a = session.scene.add_body(Body(name="A", position=[0, 0, 1]))
    b = session.scene.add_body(Body(name="B", position=[.2, 0, 1]))
    c = session.scene.connect("hinge", a.id, b.id, [.1, 0, 1], quat_from_z([0, 1, 0]), **kw)
    return a, b, c


def gap(scene, c):
    (pa, qa), (pb, qb) = scene.world_frame(c, "a"), scene.world_frame(c, "b")
    return np.linalg.norm(pa - pb), quat_mul([qa[0], *-qa[1:]], qb)


def test_quaternions_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        assert np.allclose(quat_to_mat(mat_to_quat(quat_to_mat(q))), quat_to_mat(q))
        assert np.allclose(quat_to_mat(euler_to_quat(quat_to_euler(q))), quat_to_mat(q))
        axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
        assert np.allclose(quat_rotate(quat_from_z(axis), [0, 0, 1]), axis)
        p, r = relative(axis, q, *compose(axis, q, [1, 2, 3], [1, 0, 0, 0]))
        assert np.allclose(p, [1, 2, 3])
    assert np.allclose(quat_rotate(quat_from_z([0, 0, -1]), [0, 0, 1]), [0, 0, -1])


def test_undo_redo_and_dirty(session, tmp_path):
    i = session.add_primitive("box")
    assert session.dirty and session.undo_label == "Add box"
    session.undo()
    assert not session.scene.bodies and not session.dirty and not session.selected_bodies
    session.redo()
    assert i in session.scene.bodies and session.dirty
    session.save(tmp_path / "a.interacti")
    assert not session.dirty
    session.undo(); assert session.dirty
    session.redo(); assert not session.dirty


def test_merge_makes_one_step_and_save_breaks_merge(session, tmp_path):
    i = session.add_primitive("box")
    for m in (1., 2., 3.):
        with session.edit("Mass", merge="mass") as s: s.bodies[i].mass = m
    session.undo(); assert session.scene.bodies[i].mass == .5
    session.redo(); assert session.scene.bodies[i].mass == 3
    with session.edit("Mass", merge="mass") as s: s.bodies[i].mass = 4
    session.save(tmp_path / "b.interacti")
    with session.edit("Mass", merge="mass") as s: s.bodies[i].mass = 5
    assert session.dirty
    session.undo(); assert session.scene.bodies[i].mass == 4 and not session.dirty


def test_invalid_edit_rolls_back(session, qtbot):
    i = session.add_primitive("box")
    with qtbot.waitSignal(session.message) as sig:
        with session.edit("Bad") as s: s.bodies[i].mass = -1
    assert sig.args[0] == "error" and session.scene.bodies[i].mass == .5
    with pytest.raises(KeyError):
        with session.edit("Bug") as s:
            s.bodies[i].mass = 9
            raise KeyError
    assert session.scene.bodies[i].mass == .5 and session.undo_label == "Add box"


@pytest.mark.parametrize("assembly", [False, True])
def test_moving_a_part_keeps_joint_seated(session, assembly):
    a, b, c = pair(session)
    before = session.scene.world_frame(c)[0]
    session.select([b.id]); session.move_assembly = assembly
    assert session.begin_transform()
    session.update_transform("move", translation=(1, 0, 0))
    session.update_transform("move", translation=(0, .5, 0))       # totals, not increments
    session.end_transform()
    s = session.scene; c = s.constraints[c.id]
    d, q = gap(s, c)
    assert d < 1e-9 and abs(q[0]) > 1 - 1e-9
    assert np.allclose(s.bodies[b.id].position, [.2, .5, 1])
    assert np.allclose(s.world_frame(c)[0] - before, [0, .5, 0] if assembly else 0)
    assert np.allclose(s.bodies[a.id].position, [0, .5, 1] if assembly else [0, 0, 1])
    session.undo()
    assert np.allclose(session.scene.bodies[b.id].position, [.2, 0, 1])


def test_cancelled_transform_leaves_nothing(session):
    a, b, c = pair(session)
    session.select([b.id]); session.begin_transform()
    session.update_transform("rotate", rotation=quat_axis_angle([0, 0, 1], 1), pivot=(0, 0, 0))
    session.end_transform(False)
    assert session.scene.bodies[b.id].position == [.2, 0, 1] and session.undo_label is None


def test_rotating_everything_carries_world_joint(session):
    a, b, c = pair(session)
    w = session.scene.connect("hinge", None, a.id, [0, 0, 1])
    session.select([b.id]); session.move_assembly = True
    session.transform_selection(kind="rotate", rotation=quat_axis_angle([0, 0, 1], np.pi / 2), pivot=(0, 0, 0))
    for k in (c.id, w.id):
        d, q = gap(session.scene, session.scene.constraints[k])
        assert d < 1e-9 and abs(q[0]) > 1 - 1e-9
    assert np.allclose(session.scene.bodies[b.id].position, [0, .2, 1])


def test_constraint_gizmo_preserves_value_and_posing(session):
    a, b, c = pair(session)
    assert session.set_constraint_value(c.id, np.radians(30))
    c = session.scene.constraints[c.id]
    assert np.isclose(2 * np.degrees(np.arccos(abs(gap(session.scene, c)[1][0]))), 30)
    assert np.allclose(session.scene.bodies[b.id].position, [.1 + .1 * np.cos(np.pi / 6), 0, 1 - .1 * np.sin(np.pi / 6)])
    session.select([], [c.id])
    session.transform_selection(kind="move", translation=(0, 0, .02))
    c = session.scene.constraints[c.id]
    d, q = gap(session.scene, c)
    assert d < 1e-9 and np.isclose(2 * np.degrees(np.arccos(abs(q[0]))), 30)
    assert np.isclose(session.scene.world_frame(c)[0][2], 1.02)


def test_delete_cleans_references_and_duplicate(session):
    a, b, c = pair(session)
    c2 = session.scene.connect("slider", None, a.id, [0, 0, 1])
    session.add_coupling(c.id, c2.id, ratio=2)
    ctl = PoseControl(channels=[{"constraint": c.id, "axis": 0, "at0": 0, "at1": 1}])
    session.scene.controls[ctl.id] = ctl; session.scene.presets["P"] = {ctl.id: 1.0}
    session.select([a.id, b.id])
    new = session.duplicate_selection()
    assert len(new) == 2 and len(session.scene.constraints) == 4 and len(session.scene.couplings) == 2
    session.select([b.id]); session.delete_selection()
    s = session.scene
    assert c.id not in s.constraints and ctl.id not in s.controls and s.presets["P"] == {}
    assert len(s.couplings) == 1
    s.validate()


def test_control_interpolates(session):
    _, _, c = pair(session)
    ctl = PoseControl(minimum=0, maximum=2, channels=[{"constraint": c.id, "axis": 0, "at0": -1, "at1": 1}])
    session.scene.controls[ctl.id] = ctl
    session.set_control(ctl.id, 1.5)
    assert np.isclose(session.scene.constraints[c.id].target, .5)


def test_dict_round_trip_and_validation(session):
    a, b, c = pair(session)
    session.scene.couplings["x"] = Coupling(id="x", leader=c.id, follower=c.id)
    d = json.loads(json.dumps(session.scene.to_dict()))
    assert Scene.from_dict(d).to_dict() == d
    d["constraints"][0]["body_b"] = "gone"
    with pytest.raises(ValueError, match="missing body"): Scene.from_dict(d)
    with pytest.raises(ValueError, match="two different"):
        s = Scene(); s.constraints["q"] = Constraint(id="q"); s.validate()


def test_primitives_do_not_overlap(session):
    from interacti.geometry import body_bounds
    for _ in range(12): session.add_primitive("box")
    boxes = [body_bounds(session.scene, b) for b in session.scene.bodies.values()]
    for i, (l, h) in enumerate(boxes):
        assert l[2] >= -1e-9
        for l2, h2 in boxes[:i]: assert np.any(h <= l2 + 1e-9) or np.any(h2 <= l + 1e-9)


def test_transform_refused_while_running(session):
    i = session.add_primitive("box"); session.advance(.1)
    assert not session.begin_transform()
    session.stop()
    assert session.at_start and session.begin_transform()
