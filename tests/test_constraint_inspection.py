"""Inspecting constraints by double click, and live limit editing between the Inspector and 3D view."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_from_z
from interacti.model import Body, Scene
from interacti.ui import theme
from interacti.ui.main_window import MainWindow

LMB = Qt.MouseButton.LeftButton


def scene_with_hinge(cid="hinge"):
    sc = Scene()
    sc.add_body(Body(id="base", name="Base", motion="static", position=[-0.15, 0, 0.05]))
    sc.add_body(Body(id="arm", name="Arm", position=[0.15, 0, 0.05]))
    c = sc.connect("hinge", "base", "arm", (0, 0, 0.05), quat_from_z([0, -1, 0]), id=cid, name="Elbow",
                   limited=True, lower=-0.5, upper=0.5)
    return sc, c.id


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
    w.viewport.grab_image()


def load(qtbot, w, sc):
    w.session.replace_scene(sc)
    w.viewport.finish_animation()
    w.frame()
    settle(qtbot, w)


def close_inspector(w):
    w.acts["panel_properties"].setChecked(False)
    assert w.docks["properties"].isHidden()


def at(w, world):
    return w.viewport.project(np.array(world, float)).toPoint()


def handle(w, cid, which):
    w.viewport._refresh_glyphs()
    return next(h for h in w.viewport.constraint_layer.handles
                if h["cid"] == cid and h["kind"] == "angular_end" and h.get("which") == which)


def move(v, p, button=Qt.MouseButton.NoButton, mods=Qt.KeyboardModifier.NoModifier):
    e = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(p), QPointF(v.mapToGlobal(p)),
                    Qt.MouseButton.NoButton, button, mods)
    QApplication.sendEvent(v, e)


def test_viewport_double_click_opens_inspector_even_when_closed_or_other_tab(qtbot, win, monkeypatch):
    sc, cid = scene_with_hinge()
    load(qtbot, win, sc)
    close_inspector(win)
    win.tabs.setCurrentWidget(win.pose)
    win.session.select()
    settle(qtbot, win)

    def no_menu(*_args, **_kwargs):
        raise AssertionError("double click must not open a popup menu")

    monkeypatch.setattr(win, "constraint_menu", no_menu)
    monkeypatch.setattr(win, "body_menu", no_menu)
    monkeypatch.setattr(win, "empty_menu", no_menu)

    p = at(win, [0, 0, 0.05])
    assert win.viewport.rect().contains(p)
    QTest.mouseDClick(win.viewport, LMB, Qt.KeyboardModifier.NoModifier, p)
    settle(qtbot, win)

    assert win.session.selected_constraints == [cid] and not win.session.selected_bodies
    assert win.inspector.kind == "constraint"
    assert not win.docks["properties"].isHidden() and win.acts["panel_properties"].isChecked()
    assert win.tabs.currentWidget() is win.inspector
    assert QApplication.activePopupWidget() is None


def test_tree_double_click_and_enter_open_inspector(qtbot, win):
    sc, cid = scene_with_hinge()
    load(qtbot, win, sc)
    close_inspector(win)
    win.tabs.setCurrentWidget(win.world)
    win.session.select()
    settle(qtbot, win)

    item = win.tree.item("constraint", cid)
    assert item is not None
    win.tree.tree.scrollToItem(item)
    rect = win.tree.tree.visualItemRect(item)
    QTest.mouseDClick(win.tree.tree.viewport(), LMB, Qt.KeyboardModifier.NoModifier, rect.center())
    settle(qtbot, win)

    assert win.session.selected_constraints == [cid] and not win.session.selected_bodies
    assert win.inspector.kind == "constraint"
    assert not win.docks["properties"].isHidden() and win.acts["panel_properties"].isChecked()
    assert win.tabs.currentWidget() is win.inspector
    assert win.tree.tree.state() != win.tree.tree.State.EditingState if hasattr(win.tree.tree, "State") else True

    # Enter on the focused tree item activates it as well.
    close_inspector(win)
    win.tabs.setCurrentWidget(win.pose)
    win.session.select()
    settle(qtbot, win)
    win.tree.tree.setCurrentItem(item)
    win.tree.tree.setFocus()
    QTest.keyClick(win.tree.tree, Qt.Key.Key_Return)
    settle(qtbot, win)
    assert win.session.selected_constraints == [cid]
    assert win.tabs.currentWidget() is win.inspector and not win.docks["properties"].isHidden()


def test_viewport_limit_edit_uses_fast_session_update_and_undo(qtbot, win, monkeypatch):
    sc, cid = scene_with_hinge()
    load(qtbot, win, sc)
    win.session.select([], [cid])
    settle(qtbot, win)

    builds, loads, changes, limit_events = [], [], [], []
    orig_scene = win.viewport.set_scene
    monkeypatch.setattr(win.viewport, "set_scene", lambda scene: (builds.append(1), orig_scene(scene))[1])
    orig_load = win.session.engine.load
    monkeypatch.setattr(win.session.engine, "load", lambda *a, **k: (loads.append(1), orig_load(*a, **k))[1])
    win.session.scene_changed.connect(lambda: changes.append(1))
    win.session.limits_changed.connect(lambda i: limit_events.append(i))

    win.viewport._apply_limit_edit(cid, -0.2, 0.4, False)
    settle(qtbot, win)

    c = win.session.scene.constraints[cid]
    assert (c.lower, c.upper) == pytest.approx((-0.2, 0.4))
    assert limit_events == [cid]
    assert builds == [] and loads == [] and changes == []
    assert win.session.undo_label == "Limits"
    assert handle(win, cid, "hi")["angle"] == pytest.approx(0.4)
    assert win.inspector.range.range() == pytest.approx((-0.2, 0.4))

    win.session.undo()
    settle(qtbot, win)
    c = win.session.scene.constraints[cid]
    assert (c.lower, c.upper) == pytest.approx((-0.5, 0.5))


def test_inspector_limit_edit_updates_viewport_without_scene_reload(qtbot, win, monkeypatch):
    sc, cid = scene_with_hinge()
    load(qtbot, win, sc)
    win.session.select([], [cid])
    settle(qtbot, win)
    win.inspector.refresh()
    assert win.inspector.kind == "constraint" and win.inspector._limit_cid == cid

    builds, rebuilds, loads, changes = [], [], [], []
    orig_scene = win.viewport.set_scene
    monkeypatch.setattr(win.viewport, "set_scene", lambda scene: (builds.append(1), orig_scene(scene))[1])
    orig_rebuild = win.inspector._rebuild
    monkeypatch.setattr(win.inspector, "_rebuild", lambda: (rebuilds.append(1), orig_rebuild())[1])
    orig_load = win.session.engine.load
    monkeypatch.setattr(win.session.engine, "load", lambda *a, **k: (loads.append(1), orig_load(*a, **k))[1])
    win.session.scene_changed.connect(lambda: changes.append(1))

    win.inspector.range.rangeEdited.emit(-0.25, 0.35)
    settle(qtbot, win)

    c = win.session.scene.constraints[cid]
    assert (c.lower, c.upper) == pytest.approx((-0.25, 0.35))
    assert win.inspector.range.range() == pytest.approx((-0.25, 0.35))
    assert handle(win, cid, "hi")["angle"] == pytest.approx(0.35)
    assert builds == [] and rebuilds == [] and loads == [] and changes == []


def test_dragging_a_limit_handle_in_the_gui_is_live_and_undoable(qtbot, win):
    sc, cid = scene_with_hinge()
    load(qtbot, win, sc)
    win.session.select([], [cid])
    settle(qtbot, win)

    h = handle(win, cid, "hi")
    a = at(win, h["world"])
    target = h["origin"] + (h["u"] * np.cos(0.2) + h["v"] * np.sin(0.2)) * h["radius"]
    b = at(win, target)
    QTest.mousePress(win.viewport, LMB, Qt.KeyboardModifier.NoModifier, a)
    for i in range(1, 4):
        move(win.viewport, QPointF(a) + (QPointF(b) - QPointF(a)) * i / 3, LMB)
    QTest.mouseRelease(win.viewport, LMB, Qt.KeyboardModifier.NoModifier, b)
    settle(qtbot, win)

    c = win.session.scene.constraints[cid]
    assert c.upper == pytest.approx(0.2, abs=0.05)
    assert c.lower == pytest.approx(-0.5)
    assert win.inspector.range.upper_edit.value() == pytest.approx(c.upper)
    assert win.session.undo_label == "Limits"
    win.session.undo()
    assert win.session.scene.constraints[cid].upper == pytest.approx(0.5)


def test_stale_constraint_ids_are_ignored_after_scene_replacement(qtbot, win):
    sc, old = scene_with_hinge("old")
    load(qtbot, win, sc)
    win.session.select([], [old])
    settle(qtbot, win)

    new_scene, new_id = scene_with_hinge("new")
    load(qtbot, win, new_scene)
    new_before = (new_scene.constraints[new_id].lower, new_scene.constraints[new_id].upper)

    win.viewport.constraint_activated.emit(old)
    win.viewport.limits_edited.emit(old, -0.1, 0.2, False)
    win.tree.activated.emit("constraint", old)
    settle(qtbot, win)

    assert new_scene.constraints[new_id].lower == new_before[0]
    assert new_scene.constraints[new_id].upper == new_before[1]
    assert old not in win.session.scene.constraints
    assert win.session.selected_constraints in ([], [new_id])
