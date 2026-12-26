"""Mate parts inside the real main window, driven through its buttons, menus, keys and mouse clicks."""
import runpy
import socket
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

from interacti.io.importers import import_file
from interacti.model import Body, Scene
from interacti.ui.files import free_offset
from interacti.ui.main_window import MainWindow
from interacti.ui.theme import apply_theme
from interacti.viewport import Tool

EXAMPLE = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "mixed_assembly.py"))
Z = np.array([0, 0, 1.0])


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    def blocked(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    w = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    w.show()
    w.flush()
    return w


@pytest.fixture
def boxes(win):
    scene = Scene()
    win.ids = [scene.add_body(Body(name=n, position=[x, 0, 0.5])).id for n, x in (("Box", 0), ("Lid", 0.3), ("Other", 0.6))]
    win.session.replace_scene(scene)
    win.flush()
    return win


def pick(w, i):
    """Click the top of a box."""
    b = w.session.scene.bodies[w.ids[i]]
    w.viewport.surface_picked.emit(b.id, np.array(b.position) + [0, 0, 0.05], Z)


def click(qtbot, w, body, point, normal):
    """Look at a surface and click it with the mouse."""
    v = w.viewport
    v.look_from(np.arctan2(normal[1], normal[0]), 0.3)
    v.frame([body.id])
    v.finish_animation()
    at = v.project(point)
    hit = v.pick(at, constraints=False)
    assert hit is not None and hit.body == body.id
    qtbot.mouseClick(v, Qt.LeftButton, pos=at.toPoint())
    w.flush()


def test_example_from_toolbar_to_working_hinge(win, qtbot, tmp_path):
    """The steps of examples/README.md."""
    w, s = win, win.session
    placed = []
    for path in EXAMPLE["generate"](tmp_path):
        part = import_file(path).scene_part
        (origin,) = [np.array(b.position) for b in part.bodies.values()]
        placed.append((*s.insert_scene(part, "Import", free_offset(s.scene, part, True)), origin))
    (bracket, bracket_origin), (lever, lever_origin) = placed
    s.select([bracket])
    w.acts["static"].trigger()
    w.acts["gravity"].trigger()
    w.flush()
    assert s.scene.world.gravity_enabled
    before = s.scene.to_dict()

    qtbot.mouseClick(w.top_bar.mate, Qt.LeftButton)
    assert w.mate.isVisible() and w.mate.prompt.text() in w.hint.text()
    body = s.scene.bodies[lever]
    side = np.array([0, -EXAMPLE["SHAFT_DIAMETER"] / 2000, 0.022])
    click(qtbot, w, body, body.position + side - lever_origin, np.array([0, -1.0, 0]))
    body = s.scene.bodies[bracket]
    pivot = np.array(body.position) + [0, 0, 0.075] - bracket_origin
    click(qtbot, w, body, pivot + [0, -0.005, -0.005], np.array([0, -1.0, 0]))        # just inside the hole
    v = w.viewport
    assert [w.mate.feature_choice[k].currentText() for k in "ab"] == ["Shaft Ø 9.6 mm", "Hole Ø 10 mm"]
    assert s.scene.to_dict() == before                      # only a preview so far, and flush() keeps it
    target = w.mate.posed(s.engine.poses())[lever][0]
    np.testing.assert_allclose(v.bodies.positions[v.bodies.index[lever]], target)
    assert np.linalg.norm(target - s.scene.bodies[lever].position) > 0.01

    w.mate.set_limits(*np.radians([-20, 45]))
    qtbot.mouseClick(w.mate.apply_button, Qt.LeftButton)
    w.flush()
    (c,) = s.scene.constraints.values()
    assert c.type == "hinge" and w.tabs.currentWidget() is w.inspector and v.tool is w.tool
    np.testing.assert_allclose(s.scene.bodies[lever].position, target, atol=1e-9)
    s.advance(3.0)
    assert abs(np.degrees(s.engine.constraint_state(c.id).value)) == pytest.approx(45, abs=1)
    s.reset()
    s.undo()
    assert s.scene.to_dict() == before


def test_every_entry_point(boxes):
    w, act = boxes, boxes.acts["mate"]
    insert = next(a.menu() for a in w.menu_bar.actions() if a.text() == "&Insert")
    assert act in insert.actions()
    assert "Mate parts" in [a.text() for a in w.connect_menu.actions()]
    assert "mate" in w.act_groups["Build"]                  # listed under Keyboard shortcuts
    for n in (1, 2):
        w.session.select(w.ids[:n])
        assert act in w.body_menu().actions()
    others = [k.toString() for name, a in w.acts.items() if name != "mate" for k in a.shortcuts()]
    assert act.shortcut().toString() and act.shortcut().toString() not in others
    act.trigger()
    assert w.mate.active


def test_toolbar_fits_the_smallest_window(win, qtbot):
    app = QApplication.instance()
    before = app.styleSheet(), app.font(), app.palette()
    try:
        apply_theme(app, "dark")            # the theme decides how wide buttons are
        check_toolbar(win, qtbot)
    finally:
        app.setStyleSheet(before[0])
        app.setFont(before[1])
        app.setPalette(before[2])


def check_toolbar(win, qtbot):
    b = win.top_bar
    win.resize(1440, 860)
    qtbot.waitUntil(lambda: b.mate.text() == "Mate")
    win.resize(win.minimumSize())
    qtbot.waitUntil(lambda: b.width() == win.minimumWidth())
    qtbot.waitUntil(lambda: b.minimumSizeHint().width() <= b.width())
    assert b.mate.isVisible()
    win.resize(1440, 860)
    qtbot.waitUntil(lambda: b.mate.text() == "Mate")


def test_enter_applies_and_escape_cancels(boxes, qtbot):
    w, s = boxes, boxes.session
    w.acts["mate"].trigger()
    assert w.confirm_keys.isEnabled()
    pick(w, 0)
    w.acts["escape"].trigger()
    w.flush()
    assert not w.mate.active and not w.confirm_keys.isEnabled() and w.viewport.tool is w.tool and not s.dirty
    w.acts["mate"].trigger()
    pick(w, 0)
    pick(w, 1)
    w.confirm_keys.trigger()
    assert not w.mate.active and s.undo_label == "Align Box to Lid"


def test_mate_puts_the_ai_chat_away(boxes):
    w = boxes
    w.session.select(w.ids[:2])
    w.acts["ai_join"].trigger()
    d = w.ai_join.dialog
    assert d.isVisible()
    d.pick_requested.emit()
    assert w.ai_join.picking
    w.acts["mate"].trigger()
    assert w.mate.active and not d.isVisible() and not w.ai_join.picking and not w.ai_join.choosing
    assert w.viewport.tool is Tool.PICK
    pick(w, 0)
    assert w.mate.step == 2                                 # the click went to the mate tool


def test_mate_stops_choosing_parts_for_ai(boxes):
    w = boxes
    w.session.select()
    w.acts["ai_join"].trigger()
    assert w.ai_join.choosing
    w.acts["mate"].trigger()
    pick(w, 0)
    pick(w, 1)                                              # selects both parts, which must not open the chat
    assert w.mate.step == 3 and w.ai_join.dialog is None


def test_ai_opening_late_does_not_disturb_mating(boxes, qtbot):
    w = boxes
    w.session.select()
    w.acts["ai_join"].trigger()
    w.session.select(w.ids[:1])
    w.session.select(w.ids[1:2])                            # the chat opens on the next event loop turn
    w.acts["mate"].trigger()
    qtbot.wait(20)
    assert w.mate.active and (w.ai_join.dialog is None or not w.ai_join.dialog.isVisible())


@pytest.mark.parametrize("start", [
    lambda w: w.acts["ai_join"].trigger(), lambda w: w.begin_constraint("hinge"), lambda w: w.begin_reanchor(w.joint),
    lambda w: w.set_tool(Tool.ROTATE), lambda w: w.session.replace_scene(Scene())],
    ids=["ai", "joint", "reanchor", "tool", "open"])
def test_starting_something_else_ends_mating(boxes, start):
    w = boxes
    with w.session.edit("Join") as s:
        w.joint = s.connect("fixed", w.ids[1], w.ids[2], [0, 0, 0]).id
    w.acts["mate"].trigger()
    pick(w, 0)
    start(w)
    w.flush()
    assert not w.mate.active and not w.mate.isVisible()
    assert w.confirm_keys.isEnabled() == w.constraint_tool.active


def test_mate_ends_joint_creation(boxes):
    w = boxes
    w.begin_constraint("hinge")
    w.acts["mate"].trigger()
    assert w.mate.active and not w.constraint_tool.active and w.confirm_keys.isEnabled()
    pick(w, 0)
    assert w.constraint_tool.first is None or w.mate.step == 2
