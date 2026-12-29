"""Inspect clearance: the card, its background checks and the viewport overlay.

Most tests replace the two geometry modules, so that timing and results are under control. The last ones use the real mesh check.
"""
import sys
import threading
import time
import types
from dataclasses import dataclass

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt

from interacti.model import Body, MeshAsset, Scene
from interacti.ui.main_window import MainWindow

TRIANGLE = ((0.0, 0.0, 0.5), (0.1, 0.0, 0.5), (0.0, 0.1, 0.5))
UI = threading.get_ident()


@dataclass
class Result:
    status: str
    distance: float
    point_a: tuple | None = None
    point_b: tuple | None = None
    triangles_a: tuple = ()
    triangles_b: tuple = ()
    note: str = ""


class Geometry:
    """Stands in for both modules. Bodies are 0.1 m wide along X; `answer` overrides the result."""

    def __init__(self):
        self.calls, self.cad_calls = [], []
        self.threads = set()
        self.answer = self.exact = None
        self.has_cad = False
        self.gate, self.cad_gate = threading.Event(), threading.Event()
        self.gate.set()
        self.cad_gate.set()
        self.active = self.most_active = 0

    def check(self, scene, a, b):
        self.threads.add(threading.get_ident())
        self.active += 1
        self.most_active = max(self.most_active, self.active)
        self.calls.append((scene, a, b))
        assert self.gate.wait(10)
        self.active -= 1
        if isinstance(self.answer, Exception):
            raise self.answer
        if self.answer:
            return self.answer
        gap = b.position[0] - a.position[0] - 0.1
        if gap <= 0:
            return Result("contact", 0.0, triangles_a=(TRIANGLE,), triangles_b=(TRIANGLE,))
        z = a.position[2]
        return Result("clear", gap, (a.position[0] + 0.05, 0, z), (b.position[0] - 0.05, 0, z))

    def available(self, scene, a, b):
        self.threads.add(threading.get_ident())
        return self.has_cad

    def cad_check(self, scene, a, b):
        self.threads.add(threading.get_ident())
        self.cad_calls.append((scene, a, b))
        assert self.cad_gate.wait(10)
        if isinstance(self.exact, Exception):
            raise self.exact
        return self.exact


@pytest.fixture
def geometry(monkeypatch):
    g = Geometry()
    mesh, cad = types.ModuleType("interacti.inspection"), types.ModuleType("interacti.cad_inspection")
    mesh.MeshInspector = lambda: types.SimpleNamespace(check=g.check)
    cad.available, cad.check = g.available, g.cad_check
    monkeypatch.setitem(sys.modules, mesh.__name__, mesh)
    monkeypatch.setitem(sys.modules, cad.__name__, cad)
    yield g
    g.gate.set()
    g.cad_gate.set()


def make_window(qtbot, tmp_path):
    w = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    scene = Scene()
    for name, x in (("Box", 0), ("Lid", 0.3), ("Other", 0.9)):
        scene.add_body(Body(id=name, name=name, position=[x, 0, 0.5]))
    scene.world.gravity_enabled = False
    w.session.replace_scene(scene)
    w.show()
    w.flush()
    return w


@pytest.fixture
def win(geometry, qtbot, tmp_path):
    return make_window(qtbot, tmp_path)


def start(qtbot, w, *ids, state="clear"):
    w.session.select(ids or ["Box", "Lid"])
    w.acts["inspect_clearance"].trigger()
    qtbot.waitUntil(lambda: w.clearance.state == state)
    return w.clearance


def move(w, body, x):
    with w.session.edit("Move") as s:
        s.bodies[body].position = [x, 0, 0.5]


def overlay(w):
    return dict(w.viewport.annotation_batches()).get("inspection")


# -- finding and starting it --------------------------------------------------------------------------
def test_offered_in_the_view_menu_part_menu_and_view_bar(win):
    act = win.acts["inspect_clearance"]
    assert act.text() == "Inspect clearance…"
    view = next(a.menu() for a in win.menu_bar.actions() if a.text() == "&View")
    assert act in view.actions()
    win.session.select(["Box", "Lid"])
    assert act in win.body_menu().actions()
    assert any(act in b.actions() or b.defaultAction() is act
               for b in win.workspace.view_bar.findChildren(type(win.warn)))


def test_nothing_is_checked_until_it_is_opened(win, geometry, qtbot):
    move(win, "Lid", 0.5)
    qtbot.wait(150)
    assert not geometry.calls and not win.clearance.isVisible() and overlay(win) is None


def test_two_selected_parts_are_filled_in(win, qtbot):
    c = start(qtbot, win, "Lid", "Other")
    assert c.isVisible() and c.chosen() == ("Lid", "Other")


def test_one_selected_part_asks_for_the_other(win, geometry, qtbot):
    c = start(qtbot, win, "Lid", state="idle")
    assert c.chosen() == ("Lid", None) and not geometry.calls
    c.choose("b", "Other")
    qtbot.waitUntil(lambda: c.state == "clear")
    assert geometry.calls[-1][2].id == "Other"


def test_choosing_the_other_part_again_swaps_them(win, qtbot):
    c = start(qtbot, win)
    c.choose("a", "Lid")
    assert c.chosen() == ("Lid", "Box")


def test_card_grows_together_with_its_text(win, geometry, qtbot):
    from PySide6.QtWidgets import QApplication
    from interacti.ui.theme import apply_theme
    apply_theme(QApplication.instance(), "dark")
    c, seen = win.clearance, []

    def fits():
        c.layout().activate()
        return all(w.height() >= w.minimumSizeHint().height() and c.rect().contains(w.geometry())
                   for w in (*c.combos.values(), c.minimum, c.detail, c.exact_button))
    # Connected after the card itself, so this runs right after it has shown the result, before Qt lays anything out.
    c._mesh_lane.finished.connect(lambda *_: seen.append(fits()))
    geometry.answer = Result("contact", 0.0, note="A note that needs more than one line in a card of this width. " * 2)
    start(qtbot, win, state="contact")
    assert seen == [True]
    qtbot.wait(100)
    assert fits()


def test_part_icons_follow_the_theme(win, qtbot):
    from PySide6.QtWidgets import QApplication
    from interacti.ui.theme import apply_theme, icon
    apply_theme(QApplication.instance(), "dark")
    c = start(qtbot, win)
    apply_theme(QApplication.instance(), "light")
    try:
        assert c.combos["a"].itemIcon(0).cacheKey() == icon("box").cacheKey() and c.chosen() == ("Box", "Lid")
    finally:
        apply_theme(QApplication.instance(), "dark")


# -- results ----------------------------------------------------------------------------------------------
def test_clear_shows_distance_line_and_no_triangles(win, qtbot):
    c = start(qtbot, win)
    assert c.headline.text() == "Clear" and "200.000 mm" in c.detail.text()
    batch = overlay(win)
    assert len(batch.lines) == 1 and not len(batch.sheer)
    assert np.allclose(batch.lines[0, :6], [0.05, 0, 0.5, 0.25, 0, 0.5])


def test_minimum_clearance_warns_without_checking_again(win, geometry, qtbot):
    c = start(qtbot, win)
    n = len(geometry.calls)
    c.minimum.setValue(250)
    assert c.state == "low" and c.headline.text() == "Too close" and "250" in c.detail.text()
    c.minimum.setValue(200)
    assert c.state == "clear"                   # exactly the minimum is enough
    assert len(geometry.calls) == n and c.minimum.suffix().strip() == "mm"


def test_distance_is_never_rounded_up_to_the_minimum(win, geometry, qtbot):
    geometry.answer = Result("clear", 0.0009999, (0, 0, 0), (0, 0, 0.0009999))
    c = start(qtbot, win, state="low")
    assert "0.999 mm" in c.detail.text()


def test_contact_does_not_claim_an_overlap(win, geometry, qtbot):
    geometry.answer = Result("contact", 0.0, triangles_a=(TRIANGLE,), triangles_b=(TRIANGLE,), note="Mesh note.")
    c = start(qtbot, win, state="contact")
    assert c.headline.text() == "Contact" and "touch or overlap" in c.detail.text() and "Mesh note." in c.note.text()
    red = overlay(win).sheer
    assert len(red) == 6 and (red[:, 6] > 0.8).all() and (red[:, 7:9] < 0.4).all()


def test_overlap_and_errors_are_named(win, geometry, qtbot):
    geometry.answer = Result("overlap", 0.0)
    c = start(qtbot, win, state="overlap")
    assert c.headline.text() == "Overlap"
    geometry.answer = ValueError("Lid has no surface.")
    move(win, "Lid", 0.4)
    qtbot.waitUntil(lambda: c.state == "error")
    assert "Lid has no surface." in c.detail.text() and overlay(win) is None


# -- following the scene ---------------------------------------------------------------------------------
def test_follows_a_gizmo_drag_before_it_is_committed(win, geometry, qtbot):
    c = start(qtbot, win)
    win.session.select(["Lid"])
    assert win.session.begin_transform()
    win.session.update_transform("move", translation=(-0.25, 0, 0))
    qtbot.waitUntil(lambda: c.state == "contact")
    win.session.end_transform(False)
    qtbot.waitUntil(lambda: c.state == "clear")


def test_follows_the_simulation_with_live_poses(win, geometry, qtbot):
    c = start(qtbot, win)
    win.session.play()
    pose = [np.array([0.2, 0, 0.5]), np.array([1.0, 0, 0, 0])]
    win.session.engine.poses = lambda: {"Box": ([0, 0, 0.5], [1, 0, 0, 0]), "Lid": tuple(pose), "Other": tuple(pose)}
    qtbot.waitUntil(lambda: "100.000 mm" in c.detail.text())
    assert win.session.scene.bodies["Lid"].position[0] == 0.3      # the document is untouched
    win.session.pause()


def test_worker_gets_private_copies_off_the_ui_thread(win, geometry, qtbot):
    start(qtbot, win)
    scene, a, b = geometry.calls[-1]
    live = win.session.scene
    assert scene is not live and a is not live.bodies["Box"] and a.position is not live.bodies["Box"].position
    assert set(scene.bodies) == {"Box", "Lid"} and scene.bodies["Lid"] is b
    assert geometry.threads and UI not in geometry.threads


def test_slow_checks_do_not_pile_up_and_old_results_are_marked(win, geometry, qtbot):
    c = start(qtbot, win)
    n = len(geometry.calls)
    geometry.gate.clear()
    began = time.perf_counter()
    for i in range(30):
        move(win, "Lid", 0.31 + i * 0.01)
        qtbot.wait(5)
    assert time.perf_counter() - began < 5
    assert len(geometry.calls) == n + 1
    qtbot.waitUntil(lambda: c.state == "stale", timeout=2000)
    assert "Updating" in c.headline.text() and overlay(win) is None
    geometry.gate.set()
    qtbot.waitUntil(lambda: "500.000 mm" in c.detail.text() and c.state == "clear")
    assert len(geometry.calls) <= n + 3 and geometry.most_active == 1


def test_idle_scene_is_not_checked_again(win, geometry, qtbot):
    start(qtbot, win)
    n = len(geometry.calls)
    for _ in range(5):
        win.session.frame.emit()
        qtbot.wait(30)
    assert len(geometry.calls) == n


def test_result_for_a_previous_pair_is_dropped(win, geometry, qtbot):
    geometry.gate.clear()
    c = start(qtbot, win, state="checking")
    qtbot.waitUntil(lambda: len(geometry.calls) == 1)
    c.choose("b", "Other")
    geometry.gate.set()
    qtbot.waitUntil(lambda: c.state == "clear")
    assert "800.000 mm" in c.detail.text()


# -- ending ---------------------------------------------------------------------------------------------------
def test_deleting_or_renaming_a_part(win, qtbot):
    c = start(qtbot, win)
    with win.session.edit("Rename") as s:
        s.bodies["Lid"].name = "Cover"
    assert c.combos["b"].currentText() == "Cover" and c.chosen() == ("Box", "Lid")
    win.session.select(["Lid"])
    win.session.delete_selection()
    assert c.chosen() == ("Box", None) and c.state == "idle" and overlay(win) is None


def test_close_clears_overlay_and_ignores_late_results(win, geometry, qtbot):
    c = start(qtbot, win)
    geometry.gate.clear()
    move(win, "Lid", 0.5)
    qtbot.waitUntil(lambda: geometry.active == 1)
    win.session.select()
    win.escape()
    assert not c.isVisible() and overlay(win) is None
    geometry.gate.set()
    qtbot.wait(100)
    assert overlay(win) is None and c.state == "idle"


def test_escape_first_clears_the_selection(win, qtbot):
    c = start(qtbot, win)
    win.escape()
    assert c.isVisible() and not win.session.selected_bodies
    win.escape()
    assert not c.isVisible()


def test_other_cards_and_new_scenes_close_it(win, qtbot):
    c = start(qtbot, win)
    win.begin_mate()
    assert not c.isVisible() and win.mate.active
    start(qtbot, win)
    assert not win.mate.active
    win.session.replace_scene(Scene())
    assert not c.active


def test_window_can_close_during_a_check(win, geometry, qtbot):
    start(qtbot, win)
    geometry.gate.clear()
    move(win, "Lid", 0.5)
    qtbot.waitUntil(lambda: geometry.active == 1)
    win._closing = True
    win.close()
    geometry.gate.set()
    qtbot.wait(100)
    assert not win.clearance.active


# -- exact CAD check ----------------------------------------------------------------------------------------------
def test_exact_check_runs_only_on_demand_and_until_a_part_moves(win, geometry, qtbot):
    geometry.has_cad, geometry.exact = True, Result("overlap", 0.0, triangles_a=(TRIANGLE,))
    c = start(qtbot, win)
    qtbot.waitUntil(c.exact_button.isEnabled)
    assert not geometry.cad_calls and "mesh" in c.source.text().lower()
    qtbot.mouseClick(c.exact_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: c.state == "overlap")
    assert "Exact CAD" in c.source.text() and len(overlay(win).sheer) == 3
    move(win, "Lid", 0.5)
    qtbot.waitUntil(lambda: c.state == "clear")
    assert "mesh" in c.source.text().lower() and len(geometry.cad_calls) == 1


def test_live_check_continues_during_an_exact_check_that_becomes_outdated(win, geometry, qtbot):
    geometry.has_cad, geometry.exact = True, Result("overlap", 0.0)
    geometry.cad_gate.clear()
    c = start(qtbot, win)
    qtbot.waitUntil(c.exact_button.isEnabled)
    c.exact_button.click()
    assert not c.exact_button.isEnabled()
    move(win, "Lid", 0.5)
    qtbot.waitUntil(lambda: "400.000 mm" in c.detail.text())
    geometry.cad_gate.set()
    qtbot.waitUntil(c.exact_button.isEnabled)
    assert c.state == "clear" and "moved" in c.cad_note.text()


def test_exact_check_failure_keeps_the_live_result(win, geometry, qtbot):
    geometry.has_cad, geometry.exact = True, ValueError("CAD kernel failed.")
    c = start(qtbot, win)
    qtbot.waitUntil(c.exact_button.isEnabled)
    c.exact_button.click()
    qtbot.waitUntil(lambda: "CAD kernel failed." in c.cad_note.text())
    assert c.state == "clear" and c.exact_button.isEnabled()


def test_inconclusive_exact_check_does_not_hide_a_proven_overlap(win, geometry, qtbot):
    geometry.has_cad, geometry.answer = True, Result("overlap", 0.0)
    geometry.exact = Result("contact", 0.0, note="Not determined.")
    c = start(qtbot, win, state="overlap")
    qtbot.waitUntil(c.exact_button.isEnabled)
    c.exact_button.click()
    qtbot.waitUntil(lambda: "Not determined." in c.cad_note.text())
    assert c.state == "overlap" and "mesh" in c.source.text().lower()


def test_exact_check_needs_the_simulation_to_stand_still(win, geometry, qtbot):
    geometry.has_cad = True
    c = start(qtbot, win)
    qtbot.waitUntil(c.exact_button.isEnabled)
    win.session.play()
    assert not c.exact_button.isEnabled() and "Pause" in c.cad_note.text()
    win.session.pause()
    assert c.exact_button.isEnabled()


def test_old_cad_import_explains_that_it_must_be_imported_again(win, geometry, qtbot):
    v = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    with win.session.edit("Add") as s:
        s.assets["m"] = MeshAsset("m", "Bracket", v, f, source="bracket.STEP")
        s.add_body(Body(id="old", name="Bracket", shape="mesh", asset="m", position=[0.6, 0, 0.5]))
    c = start(qtbot, win, "Box", "old")
    qtbot.waitUntil(lambda: "Import" in c.cad_note.text())
    assert "Bracket" in c.cad_note.text() and "again" in c.cad_note.text() and not c.exact_button.isEnabled()


# -- with the real modules --------------------------------------------------------------------------------------------
def test_real_mesh_check_and_painting(qtbot, tmp_path):
    pytest.importorskip("interacti.inspection")
    w = make_window(qtbot, tmp_path)
    c = start(qtbot, w)
    assert "200.000 mm" in c.detail.text()
    assert not w.viewport.grab_image().isNull()
    move(w, "Lid", 0.05)
    qtbot.waitUntil(lambda: c.state in ("contact", "overlap"))
    assert len(overlay(w).sheer)
    assert not w.viewport.grab_image().isNull()
