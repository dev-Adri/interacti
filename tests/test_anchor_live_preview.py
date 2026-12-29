"""Opt-in live typing preview for connector anchor XYZ fields."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_from_z
from interacti.model import Body, Scene
from interacti.session import Session
from interacti.ui import theme
from interacti.ui.inspector import InspectorPanel


@pytest.fixture
def rig(qtbot):
    s = Session()
    sc = Scene()
    a = sc.add_body(Body(name="Base", motion="static", position=[0, 0, .5]))
    b = sc.add_body(Body(name="Arm", position=[.15, 0, .5]))
    h = sc.connect("hinge", a.id, b.id, [.07, 0, .5], quat_from_z([0, 1, 0]), name="Elbow")
    s.replace_scene(sc)
    s.anchor_id = h.id
    theme.apply_theme(QApplication.instance(), "dark")
    p = InspectorPanel(s)
    qtbot.addWidget(p)
    p.resize(320, 800)
    p.show()
    s.select([], [h.id])
    p.refresh()
    return s, p


def anchor_field(p, i=0):
    return p.anchors["both"].fields[i].field


def anchor_pos(s):
    return s.scene.world_frame(s.scene.constraints[s.anchor_id], "a")[0]


def type_into(field, text):
    field.setFocus()
    field.selectAll()
    QTest.keyClicks(field, text)


def test_valid_typing_previews_live_and_commits_one_undo(qtbot, rig):
    s, p = rig
    f = anchor_field(p)
    type_into(f, "90")
    assert np.allclose(anchor_pos(s), [.09, 0, .5])
    assert f.text() == "90" and f.cursorPosition() == 2
    assert f.isModified()
    QTest.keyClick(f, Qt.Key_Return)
    assert not f.isModified()
    assert np.allclose(anchor_pos(s), [.09, 0, .5])
    assert s.undo_label == "Move anchor"
    s.undo()
    assert np.allclose(anchor_pos(s), [.07, 0, .5])
    assert s.undo_label is None


def test_incomplete_decimal_and_expression_preserve_text_and_caret(qtbot, rig):
    s, p = rig
    f = anchor_field(p)
    type_into(f, "80.")
    assert f.text() == "80." and f.cursorPosition() == 3
    assert np.allclose(anchor_pos(s), [.08, 0, .5])
    type_into(f, "2*")
    assert f.text() == "2*"
    assert np.allclose(anchor_pos(s), [.002, 0, .5])      # last valid preview kept
    QTest.keyClicks(f, "10")
    assert f.text() == "2*10" and f.cursorPosition() == 4
    assert np.allclose(anchor_pos(s), [.02, 0, .5])
    QTest.keyClick(f, Qt.Key_Return)
    assert np.allclose(anchor_pos(s), [.02, 0, .5])


def test_escape_cancels_preview_and_restores_text_without_undo(qtbot, rig):
    s, p = rig
    f = anchor_field(p)
    type_into(f, "95")
    assert np.allclose(anchor_pos(s), [.095, 0, .5])
    QTest.keyClick(f, Qt.Key_Escape)
    assert np.allclose(anchor_pos(s), [.07, 0, .5])
    assert f.text() == "70"
    assert s.undo_label is None and not s.dirty


def test_invalid_text_reverts_on_finish_without_undo(qtbot, rig):
    s, p = rig
    f = anchor_field(p)
    type_into(f, "90")
    assert np.allclose(anchor_pos(s), [.09, 0, .5])
    QTest.keyClicks(f, "+")
    assert f.text() == "90+"
    QTest.keyClick(f, Qt.Key_Return)
    assert np.allclose(anchor_pos(s), [.07, 0, .5])
    assert f.text() == "70"
    assert s.undo_label is None and not s.dirty


def test_typed_units_stay_visible_while_editing(qtbot, rig):
    s, p = rig
    f = anchor_field(p)
    type_into(f, "25 mm")
    assert f.text() == "25 mm" and f.cursorPosition() == 5
    assert np.allclose(anchor_pos(s), [.025, 0, .5])
