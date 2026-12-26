"""Acceptance: a STEP bracket and a GLB lever become a working, limited hinge that survives saving and reopening.

Uses the real importers, picking, mate tool, project files and physics, but no main window.
"""
import runpy
from pathlib import Path

import numpy as np
import pytest

from interacti.io.importers import import_file
from interacti.mathx import compose, quat_rotate
from interacti.session import Session
from interacti.ui.files import free_offset
from interacti.ui.mate import MateTool
from interacti.viewport import Viewport

EXAMPLE = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "mixed_assembly.py"))
LOWER, UPPER = np.radians([-20, 45])
HOLE = np.array([0, 0, 0.075])          # pivot in the bracket's own file coordinates
GRIP = np.array([0.08, 0, 0.006])       # middle of the grip in the lever's own (Z up) file coordinates


def click(view, tool, body, point, normal):
    """Aim the camera at a surface and click it: the ray decides what is really hit."""
    view.look_from(np.arctan2(normal[1], normal[0]), 0.3)
    view.frame([body.id])
    view.finish_animation()
    hit = view.pick(view.project(point), constraints=False)
    assert hit is not None and hit.body == body.id
    np.testing.assert_allclose(hit.point, point, atol=5e-4)
    tool.take(hit.body, hit.point, hit.normal)


def test_step_bracket_and_glb_lever_become_a_working_hinge(qtbot, tmp_path):
    session, view = Session(), Viewport()
    qtbot.addWidget(view)
    view.resize(900, 700)
    session.scene_changed.connect(lambda: view.set_scene(session.scene))
    problems = []
    session.message.connect(lambda level, text: problems.append(text) if level != "info" else None)

    # Import two independent files, each one body with its name, colour and real size
    placed = []
    for path in EXAMPLE["generate"](tmp_path):
        result = import_file(path)
        assert not result.warnings
        assert len(result.scene_part.bodies) == 1
        (body,) = result.scene_part.bodies.values()
        origin = np.array(body.position)            # where the body's frame sits in the file's coordinates
        placed.append((*session.insert_scene(result.scene_part, f"Import {path.name}",
                                             free_offset(session.scene, result.scene_part, True)), origin))
    (bracket_id, bracket_origin), (lever_id, lever_origin) = placed
    bracket, lever = session.scene.bodies[bracket_id], session.scene.bodies[lever_id]
    assert (bracket.name, lever.name) == ("Bracket", "Lever")
    np.testing.assert_allclose(bracket.color[:3], EXAMPLE["SLATE"], atol=0.01)
    np.testing.assert_allclose(lever.color[:3], EXAMPLE["AMBER"], atol=0.01)
    for body, size in ((bracket, [0.07, 0.05, 0.092]), (lever, [0.099, 0.022, 0.028])):
        np.testing.assert_allclose(np.ptp(session.scene.assets[body.asset].vertices, axis=0), size, atol=2e-4)
    with session.edit("Hold the bracket"):
        session.scene.bodies[bracket_id].motion = "static"
    bracket, lever = session.scene.bodies[bracket_id], session.scene.bodies[lever_id]
    bracket_start = list(bracket.position)
    with session.edit("Gravity on"):
        session.scene.world.gravity_enabled = True

    # Click the shaft, then the inside of the hole; the features and the hinge are found from the geometry
    tool = MateTool(session, view)
    qtbot.addWidget(tool)
    tool.begin()
    shaft_side = np.array([0, -EXAMPLE["SHAFT_DIAMETER"] / 2000, 0.022])
    click(view, tool, lever, np.array(lever.position) + shaft_side - lever_origin, np.array([0, -1.0, 0]))
    assert (tool.first.feature, tool.first.radius) == ("shaft", pytest.approx(0.0048, rel=0.01))
    pivot = np.array(bracket.position) + HOLE - bracket_origin
    click(view, tool, bracket, pivot + [0, -0.005, -0.005], np.array([0, -1.0, 0]))
    assert (tool.second.feature, tool.second.radius) == ("hole", pytest.approx(0.005, rel=0.01))
    tool.set_limits(LOWER, UPPER)
    assert tool._plan["kind"] == "hinge" and not tool._plan["problem"]
    tool.apply()
    (hinge,) = session.scene.constraints.values()
    assert (hinge.type, hinge.limited, {hinge.body_a, hinge.body_b}) == ("hinge", True, {bracket_id, lever_id})
    assert session.scene.bodies[bracket_id].position == bracket_start

    # Save, then continue in a fresh session
    session.save(tmp_path / "assembly.interacti")
    saved = session.scene.to_dict()
    session = Session()
    session.message.connect(lambda level, text: problems.append(text) if level != "info" else None)
    session.open(tmp_path / "assembly.interacti")
    assert session.scene.to_dict() == saved
    assert session.scene.world.gravity_enabled
    hinge = session.scene.constraints[hinge.id]

    def grip():
        return compose(*session.pose(lever_id), GRIP - lever_origin, [1, 0, 0, 0])[0]

    def angle():
        return session.engine.constraint_state(hinge.id).value

    def seated():
        for side in "ab":
            np.testing.assert_allclose(session.constraint_world_frame(hinge.id, side)[0], pivot, atol=2e-4)
        np.testing.assert_array_equal(session.pose(bracket_id)[0], bracket_start)

    seated()
    start, start_pose = grip(), session.pose(lever_id)
    assert start[2] == pytest.approx(pivot[2], abs=1e-4)        # the arm starts level
    assert angle() == pytest.approx(0, abs=1e-6)

    # Gravity: the grip falls, and the limit on that side stops it above the ground
    axis = quat_rotate(session.scene.world_frame(hinge)[1], [0, 0, 1])
    assert abs(axis[1]) == pytest.approx(1, abs=1e-3)
    down = np.sign(axis @ np.cross(start - pivot, [0, 0, -1]))
    limit = UPPER if down > 0 else LOWER
    session.advance(0.05)
    assert grip()[2] < start[2] - 0.002
    assert 0 < angle() * down < abs(limit)
    for _ in range(40):
        session.advance(0.1)
        assert LOWER - 0.03 < angle() < UPPER + 0.03
        seated()
    assert angle() == pytest.approx(limit, abs=0.02)
    settled = grip()
    session.advance(0.5)
    np.testing.assert_allclose(grip(), settled, atol=1e-4)

    # Reset restores the start exactly; without gravity nothing moves
    session.reset()
    assert session.at_start
    np.testing.assert_allclose(grip(), start, atol=1e-9)
    with session.edit("Gravity off"):
        session.scene.world.gravity_enabled = False
    session.advance(1.0)
    np.testing.assert_allclose(grip(), start, atol=1e-6)

    # ... and gravity can be switched back on for another run
    session.reset()
    with session.edit("Gravity on"):
        session.scene.world.gravity_enabled = True
    session.advance(0.2)
    assert grip()[2] < start[2] - 0.01
    session.reset()
    for now, then in zip(session.pose(lever_id), start_pose):
        np.testing.assert_allclose(now, then, atol=1e-9)
    assert problems == []
