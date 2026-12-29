"""Focused GUI tests: one-part joints to the World and Move arrows for a selected connector."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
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
    settle(qtbot, w)
    yield w
    w.session.pause()


def settle(qtbot, w):
    qtbot.wait(1)
    w.flush()


def one_box(w):
    scene = Scene()
    body = scene.add_body(Body(name="Box", position=[0, 0, 0.5], size={"x": 0.1, "y": 0.1, "z": 0.1}))
    w.session.replace_scene(scene)
    w.viewport.finish_animation()
    w.flush()
    return body.id


def test_hinge_to_world_is_prominent_and_preserves_clicked_surface_point(qtbot, win):
    body = one_box(win)
    point = np.array([0.023, -0.05, 0.537])
    normal = np.array([0.0, -1.0, 0.0])
    tool = win.constraint_tool
    win.begin_constraint("hinge")
    assert tool.step == 1

    win.viewport.surface_picked.emit(body, point, normal)
    settle(qtbot, win)
    assert tool.step == 2 and tool.first.body == body
    assert tool.world_button.isVisible()
    assert tool.world_button.text() == "Hinge to world"
    assert tool.world_hint.isVisible() and "no second part" in tool.world_hint.text().lower()
    assert "no second part" in tool.prompt.text().lower()

    tool.world_button.click()
    settle(qtbot, win)
    assert tool.step == 3 and tool.second.body is None
    assert np.allclose(tool.anchor_point(), point, atol=1e-12)
    draft = tool.build()
    assert (draft.body_a, draft.body_b) == (body, None)       # World, not a ground contact
    assert np.allclose(win.session.scene.world_frame(draft)[0], point, atol=1e-12)

    tool.create_button.click()
    settle(qtbot, win)
    (c,) = win.session.scene.constraints.values()
    assert (c.type, c.body_a, c.body_b) == ("hinge", body, None)
    assert np.allclose(win.session.scene.world_frame(c)[0], point, atol=1e-12)
    win.session.advance(0.1)
    assert win.session.engine.constraint_state(c.id).error < 2e-3


def test_preselected_slider_to_world_accepts_exact_surface_placement(qtbot, win):
    body = one_box(win)
    point = np.array([-0.018, 0.035, 0.55])
    normal = np.array([0.0, 0.0, 1.0])
    tool = win.constraint_tool
    win.session.select([body])
    win.begin_constraint("slider")
    settle(qtbot, win)
    assert tool.step == 2 and tool.first.body == body and tool.first.point is None
    assert tool.world_button.isVisible() and tool.world_button.text() == "Slider to world"
    assert "no second part" in tool.world_hint.text().lower()

    tool.world_button.click()
    settle(qtbot, win)
    assert tool.step == 3 and tool.second.body is None
    assert np.allclose(tool.anchor_point(), [0, 0, 0.5], atol=1e-12)   # starts on the part centre

    win.viewport.surface_picked.emit(body, point, normal)
    settle(qtbot, win)
    assert np.allclose(tool.anchor_point(), point, atol=1e-12)
    draft = tool.build()
    assert (draft.body_a, draft.body_b) == (body, None)
    assert np.allclose(win.session.scene.world_frame(draft)[0], point, atol=1e-12)

    tool.create_button.click()
    settle(qtbot, win)
    (c,) = win.session.scene.constraints.values()
    assert (c.type, c.body_a, c.body_b) == ("slider", body, None)
    assert np.allclose(win.session.scene.world_frame(c)[0], point, atol=1e-12)


def at(win, world):
    return win.viewport.project(np.array(world, float)).toPoint()


def drag(qtbot, win, start: QPoint, end: QPoint):
    v = win.viewport
    QTest.mouseMove(v, start)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    for k in range(1, 9):
        QTest.mouseMove(v, start + (end - start) * k / 8)
        qtbot.wait(1)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    settle(qtbot, win)


def test_selecting_one_connector_shows_move_arrows_and_drags_joint(qtbot, win):
    scene = Scene()
    post = scene.add_body(Body(name="Post", motion="static", position=[0, 0, 0.25],
                               size={"x": 0.06, "y": 0.06, "z": 0.5}))
    arm = scene.add_body(Body(name="Arm", position=[0.18, 0, 0.4],
                              size={"x": 0.28, "y": 0.05, "z": 0.05}))
    joint = scene.connect("hinge", post.id, arm.id, [0.06, -0.025, 0.4]).id
    win.session.replace_scene(scene)
    win.viewport.animation_ms = 0
    win.viewport.view("iso")
    win.frame()
    win.viewport.finish_animation()
    settle(qtbot, win)

    win.set_tool(Tool.SELECT)
    win.session.select([], [joint])
    settle(qtbot, win)
    assert win.tool is Tool.MOVE
    assert win.viewport.tool is Tool.MOVE and win.viewport.gizmo.tool is Tool.MOVE
    assert win.viewport.gizmo.frame is not None
    assert win.viewport.gizmo.handles[:3] == ("x", "y", "z")

    start = np.array(win.session.scene.world_frame(win.session.scene.constraints[joint])[0])
    v = win.viewport
    a, b = at(win, start), at(win, start + [0, 0, 0.1])
    unit = np.array([b.x() - a.x(), b.y() - a.y()], float)
    unit /= np.linalg.norm(unit)
    grab = a + QPoint(*(unit * 60).astype(int).tolist())
    drag(qtbot, win, grab, grab + QPoint(*(unit * 50).astype(int).tolist()))
    moved = np.array(win.session.scene.world_frame(win.session.scene.constraints[joint])[0]) - start
    assert moved[2] > 0.01 and np.allclose(moved[:2], 0, atol=1e-6)
    assert v is win.viewport

    # Explicit Rotate is preserved when selecting a connector.
    win.set_tool(Tool.ROTATE)
    win.session.select()
    win.session.select([], [joint])
    settle(qtbot, win)
    assert win.tool is Tool.ROTATE and win.viewport.gizmo.tool is Tool.ROTATE
    assert win.viewport.gizmo.frame is not None

    # Simulation keeps the Select tool and shows no arrows while time is running.
    win.session.select()
    win.set_tool(Tool.SELECT)
    win.acts["simulate"].trigger()
    win.session.select([], [joint])
    settle(qtbot, win)
    assert win.tool is Tool.SELECT and win.viewport.gizmo.frame is None
    win.acts["simulate"].trigger()
    settle(qtbot, win)
