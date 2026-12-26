"""Structural and measured behaviour checks for the Roller guide example."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from interacti.io.project import load_project
from interacti.mathx import quat_conj, quat_mul, quat_rotate
from interacti.physics.engine import PhysicsEngine

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = ROOT / "examples" / "roller_guide"


def _load_generator():
    path = EXAMPLE_DIR / "generate.py"
    spec = importlib.util.spec_from_file_location("roller_guide_generate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the roller guide generator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rg = _load_generator()


def _settle(engine: PhysicsEngine, steps: int) -> None:
    for _ in range(steps):
        engine.step_once()


def _drag(engine: PhysicsEngine, body_id: str, delta, steps: int = 400, hold: int = 100, settle: int = 300):
    start = engine.poses()[body_id][0].copy()
    engine.begin_drag(body_id, start)
    for i in range(steps):
        engine.move_drag(start + np.asarray(delta, float) * (i + 1) / steps)
        engine.step_once()
    for _ in range(hold):
        engine.step_once()
    engine.end_drag()
    for _ in range(settle):
        engine.step_once()
    return engine.poses()[body_id][0] - start


def _yaw_angle(q) -> float:
    """Angle of a rotation about world +Y (all demo rotations and carriage design are about Y)."""
    return 2.0 * math.atan2(float(q[2]), float(q[0]))


def _hinge_values(engine: PhysicsEngine, scene) -> tuple[float, float]:
    ids = {c.name: c.id for c in scene.constraints.values()}
    return (
        engine.constraint_state(ids["Top-left bearing"]).value,
        engine.constraint_state(ids["Bottom-right bearing"]).value,
    )


def _marker_relative_rotation(engine: PhysicsEngine) -> np.ndarray:
    qr = engine.poses()["roller_left"][1]
    qm = engine.poses()["marker_left"][1]
    return quat_mul(quat_conj(qr), qm)


@pytest.mark.parametrize("guided, filename", [
    (False, "free_carriage.interacti"),
    (True, "guided_carriage.interacti"),
])
def test_ready_projects_match_generator(guided, filename):
    path = EXAMPLE_DIR / filename
    assert path.is_file()
    assert load_project(path).to_dict() == rg.build_scene(guided=guided).to_dict()


@pytest.mark.parametrize("guided", [False, True])
def test_structure_uses_free_hinges_rollers_rails_and_markers(guided):
    s = rg.build_scene(guided=guided)
    assert s.name.startswith("Roller guide")
    assert s.world.gravity_enabled and not s.world.ground

    rails = [b for b in s.bodies.values() if b.name in ("Bottom rail", "Top rail", "Left end", "Right end")]
    assert len(rails) == 4
    assert all(b.shape == "box" and b.motion == "static" for b in rails)
    assert all(b.friction > 0.5 for b in rails)

    rollers = [b for b in s.bodies.values() if b.name in ("Top-left roller", "Bottom-right roller")]
    assert len(rollers) == 2
    for b in rollers:
        assert b.shape == "cylinder" and b.motion == "dynamic" and b.friction > 0.5
        # Local cylinder Z (its axis) points along world +Y.
        np.testing.assert_allclose(quat_rotate(b.rotation, [0, 0, 1]), [0, 1, 0], atol=1e-9)

    hinges = [c for c in s.constraints.values() if c.type == "hinge" and c.name.endswith("bearing")]
    assert len(hinges) == 2
    for c in hinges:
        assert c.drive == "off" and not c.limited
        assert c.stiffness == 0.0 and c.damping == 0.0 and c.dry_friction == 0.0
        fa = s.world_frame(c, "a")[1]
        np.testing.assert_allclose(quat_rotate(fa, [0, 0, 1]), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(quat_rotate(s.world_frame(c, "b")[1], [0, 0, 1]), [0, 1, 0], atol=1e-9)

    assert not [c for c in s.constraints.values() if c.type in ("spring", "distance")]
    assert all(c.drive == "off" for c in s.constraints.values())

    markers = [b for b in s.bodies.values() if "marker strip" in b.name]
    assert len(markers) == 2
    fixed = [c for c in s.constraints.values() if c.type == "fixed"]
    assert len(fixed) == 2
    for marker in markers:
        assert marker.shape == "box" and not marker.collides
        roller = next(b for b in rollers if b.name.split()[0] == marker.name.split()[0])
        assert marker.color != roller.color
    fixed_pairs = {frozenset((c.body_a, c.body_b)) for c in fixed}
    for m in markers:
        assert any(m.id in pair for pair in fixed_pairs)

    sliders = [c for c in s.constraints.values() if c.type == "slider"]
    if guided:
        assert len(sliders) == 1
        slider = sliders[0]
        assert slider.body_a is None and slider.body_b == "guide_block"
        axis = quat_rotate(s.world_frame(slider, "b")[1], [0, 0, 1])
        np.testing.assert_allclose(axis, [1, 0, 0], atol=1e-9)
        yaw = next(c for c in s.constraints.values() if c.id == "yaw_lock")
        assert yaw.type == "hinge" and yaw.limited and yaw.lower == yaw.upper == 0.0
    else:
        assert sliders == []
        assert "guide_block" not in s.bodies

    # Design pose touches both rails tangentially (guided adds the documented preload).
    left = s.bodies["roller_left"]
    right = s.bodies["roller_right"]
    inset = rg.GUIDED_PRELOAD / 2 if guided else 0.0
    top_inner = rg.TOP_INNER - inset
    bottom_inner = rg.BOTTOM_INNER + inset
    assert left.position[2] + rg.ROLLER_RADIUS - top_inner == pytest.approx(inset, abs=1e-12)
    assert bottom_inner - (right.position[2] - rg.ROLLER_RADIUS) == pytest.approx(inset, abs=1e-12)
    assert left.position[2] > right.position[2]
    assert left.position[0] < right.position[0]


def test_free_carriage_rocks_drops_and_rolls_both_rollers_same_way():
    s = rg.build_scene(guided=False)
    e = PhysicsEngine()
    e.load(s)
    assert not e.warnings
    _settle(e, 1500)

    car = s.bodies["carriage"]
    pos = e.poses()[car.id][0]
    yaw = _yaw_angle(e.poses()[car.id][1])
    design_yaw = math.atan2(rg.ROLLER_DROP_Z, rg.ROLLER_SPAN_X)
    drop = rg.MID_Z - float(pos[2])
    rock = abs(design_yaw - yaw)
    assert drop > 0.015                 # measured about 25 mm
    assert rock > 0.15                  # measured about 0.24 rad (14 degrees)

    contacts = e.contacts()
    pairs = {frozenset((c.body_a, c.body_b)) for c in contacts}
    assert frozenset(("frame_bottom", "roller_left")) in pairs
    assert frozenset(("frame_bottom", "roller_right")) in pairs
    assert not any("frame_top" in pair for pair in pairs)
    assert all(0.1 < c.force < 50.0 for c in contacts)

    rel0 = _marker_relative_rotation(e)
    aL0, aR0 = _hinge_values(e, s)
    delta = _drag(e, car.id, [0.03, 0.0, 0.0])
    dx = float(delta[0])
    assert 0.02 < dx < 0.04
    assert abs(delta[1]) < 1e-4 and abs(delta[2]) < 1e-4
    aL1, aR1 = _hinge_values(e, s)
    dL, dR = aL1 - aL0, aR1 - aR0
    assert dL > 0.5 and dR > 0.5            # both bottom-rail rollers roll the same way for +X
    assert dL == pytest.approx(dx / rg.ROLLER_RADIUS, rel=0.06)
    assert dR == pytest.approx(dx / rg.ROLLER_RADIUS, rel=0.06)
    after_right = _marker_relative_rotation(e)
    assert abs(float(np.dot(rel0, after_right))) == pytest.approx(1.0, abs=1e-6)

    # Drag back left: both directions reverse.
    aL0, aR0 = aL1, aR1
    delta_left = _drag(e, car.id, [-0.03, 0.0, 0.0])
    dx_left = float(delta_left[0])
    assert dx_left < -0.02
    aL2, aR2 = _hinge_values(e, s)
    assert aL2 - aL0 < -0.5 and aR2 - aR0 < -0.5
    assert aL2 - aL0 == pytest.approx(dx_left / rg.ROLLER_RADIUS, rel=0.06)
    assert aR2 - aR0 == pytest.approx(dx_left / rg.ROLLER_RADIUS, rel=0.06)


def test_guided_carriage_has_contact_translates_flat_and_rollers_turn_oppositely():
    s = rg.build_scene(guided=True)
    e = PhysicsEngine()
    e.load(s)
    assert not e.warnings
    _settle(e, 200)

    car = s.bodies["carriage"]
    pos = e.poses()[car.id][0]
    design_yaw = math.atan2(rg.ROLLER_DROP_Z, rg.ROLLER_SPAN_X)
    assert float(pos[2]) == pytest.approx(rg.MID_Z, abs=1e-6)
    assert abs(_yaw_angle(e.poses()[car.id][1]) - design_yaw) < 0.002

    # Tiny geometric preload produces finite normal force on both rails.
    contacts = e.contacts()
    top = [c for c in contacts if {c.body_a, c.body_b} == {"frame_top", "roller_left"}]
    bottom = [c for c in contacts if {c.body_a, c.body_b} == {"frame_bottom", "roller_right"}]
    assert top and bottom
    assert all(np.isfinite(c.force) and 0.5 < c.force < 50.0 for c in contacts)
    # `normal` is the direction body_a (the rail) is pushed: up for the top rail, down for the bottom rail.
    assert np.mean([c.normal[2] for c in top]) > 0.0
    assert np.mean([c.normal[2] for c in bottom]) < 0.0

    ids = {c.name: c.id for c in s.constraints.values()}
    rel0 = _marker_relative_rotation(e)
    q_marker0 = e.poses()["marker_left"][1].copy()
    aL0, aR0 = _hinge_values(e, s)
    delta = _drag(e, car.id, [0.04, 0.0, 0.0])
    dx = float(delta[0])
    assert 0.03 < dx < 0.05
    assert abs(delta[2]) < 1e-5            # X slider holds height
    assert abs(_yaw_angle(e.poses()[car.id][1]) - design_yaw) < 0.002  # no rocking
    assert e.constraint_state(ids["X carriage guide"]).value == pytest.approx(dx, abs=0.002)

    aL1, aR1 = _hinge_values(e, s)
    dL, dR = aL1 - aL0, aR1 - aR0
    assert dL < -1.0 and dR > 1.0          # top and bottom contacts roll opposite ways for +X
    assert dL == pytest.approx(-dx / rg.ROLLER_RADIUS, rel=0.06)
    assert dR == pytest.approx(dx / rg.ROLLER_RADIUS, rel=0.06)

    # Marker strips stay fixed to their rollers and visibly turn with them.
    rel1 = _marker_relative_rotation(e)
    assert abs(float(np.dot(rel0, rel1))) == pytest.approx(1.0, abs=1e-6)
    turn = _yaw_angle(quat_mul(quat_conj(q_marker0), e.poses()["marker_left"][1]))
    assert abs(turn) > 0.5

    contacts_after = e.contacts()
    assert any({c.body_a, c.body_b} == {"frame_top", "roller_left"} for c in contacts_after)
    assert any({c.body_a, c.body_b} == {"frame_bottom", "roller_right"} for c in contacts_after)

    # Reverse drag reverses both rolling directions.
    aL0, aR0 = aL1, aR1
    delta_left = _drag(e, car.id, [-0.04, 0.0, 0.0])
    dx_left = float(delta_left[0])
    assert dx_left < -0.03
    aL2, aR2 = _hinge_values(e, s)
    assert aL2 - aL0 > 1.0 and aR2 - aR0 < -1.0
    assert aL2 - aL0 == pytest.approx(-dx_left / rg.ROLLER_RADIUS, rel=0.06)
    assert aR2 - aR0 == pytest.approx(dx_left / rg.ROLLER_RADIUS, rel=0.06)
