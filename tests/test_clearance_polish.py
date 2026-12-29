"""Inspect clearance: readable names and texts, and a card that can be moved aside."""
import copy

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from interacti.model import Body, MeshAsset
from interacti.ui.clearance import TOUCHING, UNDECIDED, contact_text
from interacti.ui.overlay import MARGIN
from test_inspection_ui import Result, geometry, move, overlay, start, win  # noqa: F401 (fixtures)

LONG = "hand_exo_v2_prototype_linkage-Body"
GRIP = QPoint(120, 24)


def add_meshes(w, *names):
    v = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    with w.session.edit("Add") as s:
        for n, name in enumerate(names):
            s.assets[name] = MeshAsset(name, name, v, f, source="linkage.stl")
            s.add_body(Body(id=name, name=name, shape="mesh", asset=name, position=[2 + n, 0, 0.5]))


def drag(c, by, grip=GRIP):
    QTest.mousePress(c, Qt.LeftButton, Qt.NoModifier, grip)
    QTest.mouseMove(c, grip + by)
    QTest.mouseRelease(c, Qt.LeftButton, Qt.NoModifier, grip)


# -- names -------------------------------------------------------------------------------------------------
def test_long_names_keep_their_ends_and_have_tooltips(win, qtbot):
    add_meshes(win, LONG, LONG + " 2")
    c = start(qtbot, win, LONG, LONG + " 2")
    qtbot.wait(20)
    a, b = (c.combos[s].shown_text() for s in "ab")
    assert a != b and a.endswith("Body") and b.endswith("Body 2") and "…" in a and "…" in b
    for side, name in (("a", LONG), ("b", LONG + " 2")):
        combo = c.combos[side]
        assert combo.currentText() == combo.toolTip() == name
        assert combo.itemData(combo.currentIndex(), Qt.ToolTipRole) == name
        assert combo.view().textElideMode() == Qt.ElideMiddle


def test_short_names_are_not_shortened_and_tooltips_follow_the_choice(win, qtbot):
    c = start(qtbot, win)
    qtbot.wait(20)
    assert c.combos["b"].shown_text() == "Lid"
    c.choose("b", "Other")
    assert c.combos["b"].toolTip() == "Other"


# -- texts ----------------------------------------------------------------------------------------------------
def test_two_meshes_get_a_short_cad_note(win, qtbot):
    add_meshes(win, LONG, LONG + " 2")
    c = start(qtbot, win, LONG, LONG + " 2")
    qtbot.waitUntil(lambda: bool(c.cad_note.text()))
    assert "both parts" in c.cad_note.text() and LONG not in c.cad_note.text() and len(c.cad_note.text()) < 60


def test_one_mesh_is_still_named(win, qtbot):
    add_meshes(win, "Scan")
    c = start(qtbot, win, "Box", "Scan")
    qtbot.waitUntil(lambda: "Scan" in c.cad_note.text())


@pytest.mark.parametrize("note, exact, shown", [
    ("The surfaces meet. Overlap could not be told from touching with these meshes.", False, (UNDECIDED, "")),
    ("The surfaces meet. Overlap cannot be ruled out: the mesh of 'A' is not closed.", False,
     (UNDECIDED, "Overlap cannot be ruled out: the mesh of 'A' is not closed.")),
    ("The surfaces touch.", False, (TOUCHING, "")),
    ("", False, (UNDECIDED, "")),
    ("", True, (TOUCHING, "")),
    ("The parts meet, but whether they overlap could not be determined.", True, (UNDECIDED, "")),
])
def test_contact_is_explained_once(note, exact, shown):
    assert contact_text(note, exact) == shown


def test_contact_note_is_hidden_when_it_adds_nothing(win, geometry, qtbot):
    geometry.answer = Result("contact", 0.0, note="The surfaces meet. Overlap could not be told from touching with these meshes.")
    c = start(qtbot, win, state="contact")
    assert c.detail.text() == UNDECIDED and not c.note.isVisible()


def test_button_says_that_the_exact_check_is_done(win, geometry, qtbot):
    geometry.has_cad, geometry.exact = True, Result("contact", 0.0)
    c = start(qtbot, win)
    qtbot.waitUntil(c.exact_button.isEnabled)
    assert c.exact_button.text() == "Exact CAD check"
    c.exact_button.click()
    qtbot.waitUntil(lambda: c.state == "contact")
    assert c.exact_button.text() == "Exact CAD check done" and not c.exact_button.isEnabled()
    assert c.detail.text() == TOUCHING
    move(win, "Lid", 0.5)
    qtbot.waitUntil(c.exact_button.isEnabled)
    assert c.exact_button.text() == "Exact CAD check"


# -- moving the card ----------------------------------------------------------------------------------------------
def test_header_drag_moves_only_the_card(win, qtbot):
    c = start(qtbot, win)
    qtbot.wait(20)
    camera, picked = copy.deepcopy(vars(win.viewport.camera)), list(win.session.selected_bodies)
    drag(c, QPoint(150, 60))
    assert c.pos() == QPoint(MARGIN + 150, MARGIN + 60)
    after = vars(win.viewport.camera)
    assert all(np.array_equal(after[k], v) for k, v in camera.items() if isinstance(v, (int, float, np.ndarray)))
    assert list(win.session.selected_bodies) == picked and overlay(win) is not None


def test_place_survives_refreshes_and_reopening(win, geometry, qtbot):
    c = start(qtbot, win)
    drag(c, QPoint(150, 60))
    place = c.pos()
    assert place != QPoint(MARGIN, MARGIN)
    geometry.answer = Result("contact", 0.0, note="A longer explanation that needs another line.")
    move(win, "Lid", 0.05)
    qtbot.waitUntil(lambda: c.state == "contact")
    win.workspace.arrange()
    qtbot.wait(50)
    assert c.pos() == place
    c.close_card()
    start(qtbot, win, state="contact")
    qtbot.wait(20)
    assert c.pos() == place


def test_card_stays_within_the_view(win, qtbot):
    c = start(qtbot, win)

    def inside():
        return win.workspace.rect().adjusted(MARGIN, MARGIN, -MARGIN, -MARGIN).contains(c.geometry())
    drag(c, QPoint(5000, 5000))
    assert inside() and c.x() > MARGIN
    win.resize(win.width() - 100, win.height() - 60)
    qtbot.wait(50)
    assert inside()
    drag(c, QPoint(-5000, -5000))
    assert c.pos() == QPoint(MARGIN, MARGIN)


def test_only_the_header_drags_and_a_double_click_docks(win, qtbot):
    c = start(qtbot, win)
    qtbot.wait(20)
    drag(c, QPoint(80, 40), c.detail.geometry().center())
    assert c.pos() == QPoint(MARGIN, MARGIN) and c.spot is None
    drag(c, QPoint(100, 40))
    assert c.spot is not None
    QTest.mouseDClick(c, Qt.LeftButton, Qt.NoModifier, GRIP)
    assert c.pos() == QPoint(MARGIN, MARGIN) and c.spot is None


def test_paused_banner_keeps_clear_of_a_moved_card(win, qtbot):
    win.resize(1440, 900)
    c = start(qtbot, win)
    win.session.play()
    win.session.pause()
    pill = win.workspace.pill
    qtbot.waitUntil(pill.isVisible)
    for x in (0, 30, 5000):
        c._place(QPoint(MARGIN + x, MARGIN))
        assert win.workspace.rect().contains(pill.geometry())
        assert not pill.geometry().intersects(c.geometry())
