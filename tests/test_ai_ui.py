"""The AI chat inside the real main window. No request leaves the process."""
import json
import socket

import numpy as np
import pytest
from PySide6.QtCore import QSettings

from interacti.ai import client
from interacti.model import Body, Scene
from interacti.ui.main_window import MainWindow
from interacti.viewport.widget import Tool

HINGE = {"type": "hinge", "name": "Lid hinge", "anchor_a": {"feature": "A.face1", "point_mm": None}, "anchor_b": None,
         "axis": {"feature": None, "vector": {"x": 0, "y": 1, "z": 0}}, "secondary_axis": None, "unit": "deg",
         "limits": {"lower": 0, "upper": 110}, "limits2": None, "rest": None, "rest2": None, "damping": 0.1, "stiffness": 0,
         "dry_friction": 0, "drive": None, "collide_connected": False, "assumptions": []}


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    def blocked(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    w = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    scene = Scene()
    w.ids = [scene.add_body(Body(name=n, position=[x, 0, 0.5])).id for n, x in (("Box", 0), ("Lid", 0.1), ("Other", 0.4))]
    w.session.replace_scene(scene)
    w.show()
    w.flush()
    return w


def toasts(w):
    return " ".join(t.text for t in w.workspace.toasts)


def propose(qtbot, w, proposal=HINGE):
    d = w.ai_join.dialog
    d.settings = type(d.settings)(online=True, key="k" * 20)
    text = json.dumps({"kind": "propose", "message": "ok", "questions": [], "proposal": proposal})
    d._send_function = lambda *a: client.Completion(text, "m", 1)
    d.input.setPlainText("hinge")
    d.send_button.click()
    d._review.send_button.click()
    qtbot.waitUntil(lambda: d._job is None and d._constraint is not None)
    return d


def test_every_entry_point(win):
    s, act = win.session, win.acts["ai_join"]
    s.select(win.ids[:2])
    assert act in win.body_menu().actions()
    s.select(win.ids[:1])
    assert act in win.body_menu().actions()
    s.select(win.ids)
    assert act not in win.body_menu().actions()
    insert = next(a.menu() for a in win.menu_bar.actions() if a.text() == "&Insert")
    assert act in insert.actions()
    assert "Join with AI…" in [a.text() for a in win.connect_menu.actions()]


def test_apply_is_one_undo_step(qtbot, win):
    s = win.session
    s.select(win.ids[:2])
    win.acts["ai_join"].trigger()
    d = propose(qtbot, win)
    assert win.viewport._draft is d._constraint and not s.scene.constraints
    d.apply_button.click()
    if d.isVisible():                               # physics note shown first
        d.apply_button.click()
    [c] = s.scene.constraints.values()
    assert (c.name, c.type, {c.body_a, c.body_b}) == ("Lid hinge", "hinge", set(win.ids[:2]))
    assert win.viewport._draft is None and s.selected_constraints == [c.id] and win.tabs.currentWidget() is win.inspector
    s.advance(0.05)
    assert s.engine.constraint_state(c.id).error < 0.005
    s.reset()
    s.undo()
    assert not s.scene.constraints and s.undo_label is None
    s.redo()
    assert len(s.scene.constraints) == 1


def test_missing_selection_is_guided_by_plain_clicks(qtbot, win):
    win.session.select()
    win.acts["ai_join"].trigger()
    assert "two parts" in toasts(win) and "first" in win.hint.text() and win.ai_join.dialog is None
    win._clicked("bodies", win.ids[0], False)
    assert "second" in win.hint.text()
    win._clicked("bodies", win.ids[1], False)
    qtbot.waitUntil(lambda: win.ai_join.dialog is not None)
    d = win.ai_join.dialog
    assert (d.body_a, d.body_b) == tuple(win.ids[:2]) == tuple(win.session.selected_bodies) and not win.ai_join.choosing


def test_guided_selection_with_ctrl_click_and_escape(qtbot, win):
    win.session.select(win.ids[:1])
    win.acts["ai_join"].trigger()
    win.escape()
    assert not win.ai_join.choosing and win.session.selected_bodies == win.ids[:1]
    win.acts["ai_join"].trigger()
    win._clicked("bodies", win.ids[2], True)
    qtbot.waitUntil(lambda: win.ai_join.dialog is not None)
    assert win.ai_join.dialog.body_b == win.ids[2]


def test_three_selected_or_too_few_parts(win):
    win.session.select(win.ids)
    win.acts["ai_join"].trigger()
    assert win.ai_join.choosing and not win.session.selected_bodies
    win.set_tool(Tool.ROTATE)
    assert not win.ai_join.choosing
    win.session.replace_scene(Scene())
    win.acts["ai_join"].trigger()
    assert "needs two parts" in toasts(win) and not win.ai_join.choosing


def test_starting_during_a_simulation_turns_it_off_and_uses_that_pose(win):
    s = win.session
    s.select(win.ids[:2])
    s.advance(0.1)
    fallen = s.pose(win.ids[0])[0]
    assert fallen[2] < 0.5
    win.acts["ai_join"].trigger()
    assert not s.simulating and win.ai_join.dialog.isVisible() and "off for editing" in toasts(win)
    np.testing.assert_allclose(s.scene.bodies[win.ids[0]].position, fallen, atol=1e-9)


def test_surface_pick_round_trip(qtbot, win):
    win.session.select(win.ids[:2])
    win.acts["ai_join"].trigger()
    d = win.ai_join.dialog
    d.pick_button.click()
    assert win.viewport.tool is Tool.PICK and not d.isVisible() and "Click a point" in win.hint.text()
    win.viewport.surface_picked.emit(win.ids[2], np.zeros(3), np.array([0, 0, 1.0]))
    assert win.ai_join.picking and not d._picks
    win.viewport.surface_picked.emit(win.ids[0], np.array([0, 0, 0.55]), np.array([0, 0, 1.0]))
    assert d.isVisible() and win.viewport.tool is win.tool and "pick1" in d.input.toPlainText()
    np.testing.assert_allclose(d.context().features["pick1"].point, [0, 0, 0.55])
    d.pick_button.click()
    win.escape()
    assert d.isVisible() and len(d._picks) == 1 and win.viewport.tool is win.tool
    assert win.session.selected_bodies == win.ids[:2]


def test_manual_joint_tool_and_chat_do_not_fight(qtbot, win):
    win.session.select(win.ids[:2])
    win.acts["ai_join"].trigger()
    d = propose(qtbot, win)
    d.pick_button.click()
    win.begin_constraint("hinge")
    assert not d.isVisible() and not win.ai_join.picking and win.constraint_tool.active
    assert win.viewport.tool is Tool.PICK
    win.session.select(win.ids[:2])
    win.acts["ai_join"].trigger()
    assert not win.constraint_tool.active and win.ai_join.dialog is d and d.isVisible()   # same chat again
    assert d._constraint is not None and win.viewport._draft is d._constraint
    d.reject()
    assert win.viewport._draft is None


def test_apply_is_blocked_while_simulating(qtbot, win):
    win.session.select(win.ids[:2])
    win.acts["ai_join"].trigger()
    d = propose(qtbot, win)
    win.session.advance(0.05)
    d.apply_button.click()
    assert d.isVisible() and "simulation off" in d.notes.text() and not win.session.scene.constraints


def test_deleting_a_part_or_opening_a_file_closes_the_chat(win):
    for change in (lambda: win.session.delete_selection(), lambda: win.session.replace_scene(Scene())):
        win.session.select(list(win.session.scene.bodies)[:2])
        win.acts["ai_join"].trigger()
        d = win.ai_join.dialog
        change()
        assert win.ai_join.dialog is None and not d.isVisible() and win.viewport._draft is None
        if win.session._undo:
            win.session.undo()


def test_closing_the_window_closes_the_chat(win):
    win.session.select(win.ids[:2])
    win.acts["ai_join"].trigger()
    win._closing = True
    win.close()
    assert not win.ai_join.dialog.isVisible()
