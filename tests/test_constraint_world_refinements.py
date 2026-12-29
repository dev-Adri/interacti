"""Focused tests for World joint warnings, preselected first-surface picks and Select tool behavior."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from interacti.model import Body, Scene
from interacti.ui import theme
from interacti.ui.main_window import MainWindow
from interacti.viewport.widget import Tool


@pytest.fixture
def win(qtbot, tmp_path):
    theme.apply_theme(QApplication.instance(), "dark")
    w = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    w.resize(1100, 720)
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    w.show()
    w.viewport.animation_ms = 0
    qtbot.wait(1)
    w.flush()
    yield w
    w.session.pause()


def settle(qtbot, win):
    qtbot.wait(1)
    win.flush()


def make_scene(win, *bodies):
    scene = Scene()
    ids = [scene.add_body(b).id for b in bodies]
    win.session.replace_scene(scene)
    win.viewport.finish_animation()
    win.flush()
    return ids


def box(name="Box", x=0.0, motion="dynamic"):
    return Body(name=name, motion=motion, position=[x, 0, 0.5], size={"x": 0.1, "y": 0.1, "z": 0.1})


def test_static_world_hinge_warns_and_make_dynamic_and_create_is_one_undo_step(qtbot, win):
    (body,) = make_scene(win, box(motion="static"))
    point = np.array([0.02, -0.05, 0.54])
    normal = np.array([0.0, -1.0, 0.0])
    tool = win.constraint_tool
    win.begin_constraint("hinge")
    win.viewport.surface_picked.emit(body, point, normal)
    settle(qtbot, win)
    assert tool.dynamic_warning.isVisible() and "static" in tool.dynamic_warning.text().lower()
    tool.world_button.click()
    settle(qtbot, win)
    assert tool.step == 3 and tool.make_dynamic_button.isVisible()
    assert tool.make_dynamic_button.text() == "Make dynamic and create"
    assert "dynamic" in tool.dynamic_warning.text().lower()
    assert win.session.scene.bodies[body].motion == "static"

    tool.make_dynamic_button.click()
    settle(qtbot, win)
    scene = win.session.scene
    assert scene.bodies[body].motion == "dynamic"
    assert len(scene.constraints) == 1
    assert win.session.undo_label == "Add hinge"
    win.session.undo()
    assert len(win.session.scene.constraints) == 0
    assert win.session.scene.bodies[body].motion == "static"


def test_static_world_cancel_makes_no_changes(qtbot, win):
    (body,) = make_scene(win, box(motion="static"))
    tool = win.constraint_tool
    win.begin_constraint("slider")
    win.viewport.surface_picked.emit(body, [0, 0, 0.55], [0, 0, 1])
    settle(qtbot, win)
    tool.world_button.click()
    settle(qtbot, win)
    assert tool.make_dynamic_button.isVisible()
    tool.cancel_button.click()
    settle(qtbot, win)
    assert win.session.scene.bodies[body].motion == "static"
    assert not win.session.scene.constraints
    assert not win.session.dirty


def test_preselected_first_part_click_sets_surface_and_survives_world_click(qtbot, win):
    (body,) = make_scene(win, box())
    point = np.array([-0.018, 0.035, 0.55])
    normal = np.array([0.0, 0.0, 1.0])
    tool = win.constraint_tool
    win.session.select([body])
    win.begin_constraint("slider")
    settle(qtbot, win)
    assert tool.step == 2 and tool.first.point is None

    win.viewport.surface_picked.emit(body, point, normal)
    settle(qtbot, win)
    assert tool.step == 2
    assert np.allclose(tool.first.point, point)
    assert np.allclose(tool.clicked.point, point)

    tool.world_button.click()
    settle(qtbot, win)
    assert tool.step == 3 and tool.second.body is None
    assert np.allclose(tool.anchor_point(), point)


def test_spring_world_click_keeps_explicit_second_point(qtbot, win):
    a, _b = make_scene(win, box("A", 0.0), box("B", 0.3))
    pa = np.array([0.0, 0.0, 0.55])
    pw = np.array([0.1, 0.1, 0.7])
    tool = win.constraint_tool
    win.begin_constraint("spring")
    win.viewport.surface_picked.emit(a, pa, [0, 0, 1])
    settle(qtbot, win)
    win.viewport.surface_picked.emit(None, pw, [0, 0, 1])
    settle(qtbot, win)
    assert tool.step == 3 and tool.second.body is None
    assert np.allclose(tool.second.point, pw)
    assert np.allclose(tool._end("a"), pa)
    assert np.allclose(tool._end("b"), pw)


def test_explicit_select_keeps_select_when_joint_selected_but_new_selection_shows_arrows(qtbot, win):
    scene = Scene()
    a = scene.add_body(box("A", 0.0)).id
    b = scene.add_body(box("B", 0.3)).id
    joint = scene.connect("fixed", a, b, [0.1, 0, 0.5]).id
    win.session.replace_scene(scene)
    win.flush()
    win.session.select([], [joint])
    settle(qtbot, win)
    assert win.tool is Tool.MOVE

    win.set_tool(Tool.SELECT)
    settle(qtbot, win)
    assert win.tool is Tool.SELECT and win.viewport.tool is Tool.SELECT

    win.session.select()
    win.session.select([], [joint])
    settle(qtbot, win)
    assert win.tool is Tool.MOVE
