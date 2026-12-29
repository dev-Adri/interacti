"""Contacts whose normal the joints block must neither seize nor blow up, and real stops must keep stopping."""
import numpy as np
import pytest

from interacti import model
from interacti.mathx import quat_from_z
from interacti.model import Scene
from interacti.physics.engine import PhysicsEngine


def box(s, position, size, **kw):
    return s.add_body(model.Body(position=list(position), size=dict(zip("xyz", size)), **kw)).id


def guided(clearance, padding):
    """A 1 g block on an x slider between two fixed cheeks, with a real wall that it meets at x = 30 mm.

    `padding` adds unrelated free bodies; with many of them MuJoCo stores its Jacobian sparsely.
    """
    s = Scene()
    s.world.gravity_enabled = s.world.ground = False
    block = box(s, [0, 0, 0], [0.01, 0.01, 0.01], mass=0.001)
    for side in (-1, 1):
        box(s, [0, side * (0.01 + clearance), 0], [0.2, 0.01, 0.02], motion="static")
    box(s, [0.04, 0, 0], [0.01, 0.005, 0.02], motion="static")
    for i in range(padding):
        box(s, [0, 1 + 0.1 * i, 0], [0.02, 0.02, 0.02])
    along = list(quat_from_z([1, 0, 0]))
    rail = model.Constraint(type="slider", body_b=block, rot_a=along, rot_b=along, limited=True, lower=-0.03, upper=0.1)
    s.constraints[rail.id] = rail
    e = PhysicsEngine()
    e.load(s)
    return e, block, rail.id


@pytest.mark.parametrize("padding", [0, 12])
@pytest.mark.parametrize("clearance", [5e-7, 0.0, -1.3e-6])
def test_drag_between_faces_that_the_joint_keeps_apart(clearance, padding):
    e, block, rail = guided(clearance, padding)
    e.begin_drag(block, [0, 0, 0])
    for target, expected in ((0.02, 0.02), (0.2, 0.03), (-0.2, -0.03)):     # free travel, the wall, the joint stop
        e.move_drag([target, 0.01, 0.005])
        for _ in range(200):
            e.step_once()
            assert abs(e.constraint_state(rail).value) < 0.0302
            assert max((c.force for c in e.contacts()), default=0) < 100
        assert e.constraint_state(rail).value == pytest.approx(expected, abs=1e-4)
    assert e.warnings == []


def test_contacts_that_can_open_still_rub():
    s = Scene()
    s.world.gravity_enabled = True
    s.world.gravity_direction = [0.3, 0, -1]        # like a slope of 17 degrees; the parts would slide from 35 on
    b = box(s, [0, 0, 0.05], [0.1, 0.1, 0.1])
    e = PhysicsEngine()
    e.load(s)
    for _ in range(250):
        e.step_once()
    assert abs(e.body_state(b).position[0]) < 1e-3
