"""Whole-application workflows through real mouse and keyboard events. Screenshots go to artifacts/gui (git-ignored)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_from_z, quat_rotate
from interacti.model import Body, Scene
from interacti.templates.examples import EXAMPLES
from interacti.ui import theme
from interacti.ui.main_window import MainWindow
from interacti.ui.screenshot import compose_screenshot
from interacti.viewport.widget import Tool

ROOT = Path(__file__).parent.parent
SHOTS = ROOT / "artifacts" / "gui"


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *e: errors.append(e))
    theme.apply_theme(QApplication.instance(), "dark")
    w = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    w.resize(1366, 768)
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    w.show()
    settle(qtbot, w)
    yield w
    w.session.pause()
    assert not errors


def settle(qtbot, w, ms=0):
    qtbot.wait(ms or 1)
    w.flush()
    w.viewport.grab_image()         # makes sure the camera knows its size


def shot(qtbot, w, name):
    settle(qtbot, w)
    SHOTS.mkdir(parents=True, exist_ok=True)
    image = compose_screenshot(w)
    assert image.save(str(SHOTS / f"{name}.png"))
    return image


def at(w, world) -> QPoint:
    return w.viewport.project(np.array(world, float)).toPoint()


def click(qtbot, w, world, mod=Qt.NoModifier):
    p = at(w, world)
    assert w.viewport.rect().contains(p)
    QTest.mouseMove(w.viewport, p)
    QTest.mouseClick(w.viewport, Qt.LeftButton, mod, p)
    settle(qtbot, w)


def drag(qtbot, w, start: QPoint, end: QPoint, button=Qt.LeftButton, release=True):
    v = w.viewport
    QTest.mouseMove(v, start)
    QTest.mousePress(v, button, Qt.NoModifier, start)
    for k in range(1, 9):
        QTest.mouseMove(v, start + (end - start) * k / 8)
        qtbot.wait(1)
    if release:
        QTest.mouseRelease(v, button, Qt.NoModifier, end)
    settle(qtbot, w)


def key(qtbot, w, k, mod=Qt.NoModifier):
    QTest.keyClick(w.viewport, k, mod)
    settle(qtbot, w)


def two_blocks(qtbot, w):
    s = Scene()
    post = s.add_body(Body(name="Post", motion="static", position=[0, 0, .25], size={"x": .06, "y": .06, "z": .5}))
    arm = s.add_body(Body(name="Arm", position=[.18, 0, .4], size={"x": .28, "y": .05, "z": .05}, color=[.9, .55, .3, 1]))
    w.session.replace_scene(s)
    w.frame()
    qtbot.wait(450)                 # camera transition
    settle(qtbot, w)
    return post.id, arm.id


def test_empty_start_and_adding_parts(qtbot, win):
    assert win.welcome.isVisible() and not win.session.scene.bodies
    shot(qtbot, win, "empty")
    for shape in ("box", "sphere", "cylinder", "capsule", "cone"):
        win.acts[f"add_{shape}"].trigger()
    settle(qtbot, win)
    assert [b.shape for b in win.session.scene.bodies.values()] == ["box", "sphere", "cylinder", "capsule", "cone"]
    assert not win.welcome.isVisible() and "5 parts" in win.count.text()
    key(qtbot, win, Qt.Key_Z, Qt.ControlModifier)
    assert len(win.session.scene.bodies) == 4
    key(qtbot, win, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert len(win.session.scene.bodies) == 5
    key(qtbot, win, Qt.Key_Delete)
    assert len(win.session.scene.bodies) == 4 or not win.session.selected_bodies


def test_switch_pause_step_reset_by_keyboard(qtbot, win):
    win.acts["add_box"].trigger()
    i = win.session.selected_bodies[0]
    with win.session.edit("Lift") as s:
        s.bodies[i].position = [0, 0, 1]
    win.viewport.setFocus()
    assert not win.session.scene.world.gravity_enabled      # a new scene starts without it
    key(qtbot, win, Qt.Key_G, Qt.ShiftModifier)
    assert win.session.scene.world.gravity_enabled
    key(qtbot, win, Qt.Key_Space)
    assert win.session.playing
    qtbot.waitUntil(lambda: win.session.pose(i)[0][2] < .9, timeout=3000)
    key(qtbot, win, Qt.Key_Space, Qt.ShiftModifier)
    assert win.session.simulating and not win.session.playing
    t = win.session.engine.time
    key(qtbot, win, Qt.Key_Period)
    assert win.session.engine.time == pytest.approx(t + win.session.scene.world.timestep)
    key(qtbot, win, Qt.Key_Home)
    assert win.session.at_start and win.session.pose(i)[0][2] == pytest.approx(1)


def test_guided_hinge_by_clicking_then_playing(qtbot, win):
    post, arm = two_blocks(qtbot, win)
    win.begin_constraint("hinge")
    tool = win.constraint_tool
    assert tool.active and tool.step == 1
    click(qtbot, win, [0, -.03, .3])                # front face of the post
    assert tool.step == 2 and tool.first.body == post
    click(qtbot, win, [.06, -.025, .4])             # front face of the arm, near the post
    assert tool.step == 3 and tool.second.body == arm
    tool.axis_choice.changed.emit("y")
    tool.limited.setChecked(True)
    tool.lower.setValue(-10)
    tool.upper.setValue(35)
    assert tool.build().upper == pytest.approx(np.radians(35))
    shot(qtbot, win, "guided_hinge")
    key(qtbot, win, Qt.Key_Return)
    (c,) = win.session.scene.constraints.values()
    assert (c.type, c.body_a, c.body_b, c.limited) == ("hinge", post, arm, True)
    assert win.session.selected_constraints == [c.id] and win.inspector.kind == "constraint"
    assert np.allclose(win.session.scene.world_frame(c)[0], [.06, -.025, .4], atol=.004)
    win.session.advance(3)
    value = np.degrees(win.session.engine.constraint_state(c.id).value)
    assert value == pytest.approx(35, abs=2)        # fell onto its limit
    shot(qtbot, win, "hinge_at_limit")


@pytest.mark.parametrize("kind", ["fixed", "hinge", "slider", "ball", "universal", "spring", "distance"])
def test_two_selected_parts_then_connect_then_play(qtbot, win, kind):
    post, arm = two_blocks(qtbot, win)
    click(qtbot, win, [0, -.03, .3])
    click(qtbot, win, [.25, -.025, .4], Qt.ControlModifier)
    assert win.session.selected_bodies == [post, arm]
    before = [win.session.pose(i) for i in (post, arm)]
    win.begin_constraint(kind)
    assert win.constraint_tool.step == 3            # straight to "adjust"
    key(qtbot, win, Qt.Key_Return)
    (c,) = win.session.scene.constraints.values()
    assert c.type == kind and {c.body_a, c.body_b} == {post, arm}
    for i, (p, q) in zip((post, arm), before):      # nothing jumped
        assert np.allclose(win.session.pose(i)[0], p, atol=1e-6) and np.allclose(win.session.pose(i)[1], q, atol=1e-6)
    win.session.advance(.004)
    assert np.linalg.norm(win.session.pose(arm)[0] - before[1][0]) < 1e-3
    win.acts["pause"].trigger()
    qtbot.waitUntil(lambda: win.session.engine.time > .5, timeout=4000)
    win.acts["pause"].trigger()
    state = win.session.engine.constraint_state(c.id)
    if kind not in ("spring", "distance"):
        assert state.error < 2e-3
    assert np.isfinite(win.session.pose(arm)[0]).all() and not win.session.engine.warnings
    if kind == "fixed":
        assert np.allclose(win.session.pose(arm)[0], before[1][0], atol=2e-3)


def test_connect_to_world_and_escape(qtbot, win):
    _, arm = two_blocks(qtbot, win)
    win.begin_constraint("ball")
    key(qtbot, win, Qt.Key_Escape)
    assert not win.constraint_tool.active and not win.session.scene.constraints
    win.session.select([arm])
    win.begin_constraint("hinge")
    win.constraint_tool.world_button.click()
    win.constraint_tool.create_button.click()
    (c,) = win.session.scene.constraints.values()
    assert (c.body_a, c.body_b) == (arm, None)
    win.session.advance(1)
    assert win.session.engine.constraint_state(c.id).error < 1e-3


def test_gizmo_drag_moves_selection_and_undoes(qtbot, win):
    post, arm = two_blocks(qtbot, win)
    win.acts["move"].trigger()
    click(qtbot, win, [.25, -.025, .4])
    assert win.session.selected_bodies == [arm]
    v, start = win.viewport, np.array(win.session.scene.bodies[arm].position)
    # walk along the projected Z axis until the handle reacts
    a, b = at(win, start), at(win, start + [0, 0, .1])
    unit = np.array([b.x() - a.x(), b.y() - a.y()], float)
    unit /= np.linalg.norm(unit)
    grab = a + QPoint(*(unit * 60).astype(int).tolist())
    drag(qtbot, win, grab, grab + QPoint(*(unit * 50).astype(int).tolist()))
    moved = np.array(win.session.scene.bodies[arm].position) - start
    assert moved[2] > .01 and np.allclose(moved[:2], 0, atol=1e-6)
    key(qtbot, win, Qt.Key_Z, Qt.ControlModifier)
    assert np.allclose(win.session.scene.bodies[arm].position, start)
    assert v is win.viewport


def test_dragging_a_part_live(qtbot, win):
    s = Scene()
    s.world.gravity_enabled = False
    ball = s.add_body(Body(name="Ball", shape="sphere", size={"radius": .05}, position=[0, 0, .3]))
    win.session.replace_scene(s)
    win.frame()
    qtbot.wait(450)
    settle(qtbot, win)
    win.acts["simulate"].trigger()
    p = at(win, [0, 0, .3])
    drag(qtbot, win, p, p + QPoint(120, 0), release=False)
    assert win.session.engine.drag_line is not None
    line = win.session.engine.drag_line
    grabbed = np.array(line[0])
    qtbot.waitUntil(lambda: np.linalg.norm(np.subtract(*win.session.engine.drag_line)) < .004, timeout=4000)   # caught up
    assert np.linalg.norm(win.session.engine.drag_line[0] - grabbed) > .01
    QTest.mouseRelease(win.viewport, Qt.LeftButton, Qt.NoModifier, p + QPoint(120, 0))
    settle(qtbot, win)
    assert win.session.engine.drag_line is None
    assert np.linalg.norm(win.session.pose(ball.id)[0] - [0, 0, .3]) > .005


def test_tree_and_view_share_the_selection(qtbot, win):
    post, arm = two_blocks(qtbot, win)
    click(qtbot, win, [.25, -.025, .4])
    assert win.tree.item("body", arm).isSelected()
    win.tree.item("body", arm).setSelected(False)
    win.tree.item("body", post).setSelected(True)
    qtbot.waitUntil(lambda: win.session.selected_bodies == [post])


def test_save_open_and_title(qtbot, win, tmp_path):
    post, arm = two_blocks(qtbot, win)
    win.session.add_constraint(win.session.scene.snapshot().connect("hinge", post, arm, [.03, 0, .4], limited=True, upper=.5))
    saved = win.session.scene.to_dict()
    assert win.files._save(tmp_path / "arm.interacti") and not win.isWindowModified()
    win.session.new()
    assert win.files.open(str(tmp_path / "arm.interacti"), ask=False)
    settle(qtbot, win)
    assert win.session.scene.to_dict() == saved and "arm" in win.windowTitle()
    win.session.advance(.5)
    assert not win.session.engine.warnings


def test_import_in_background_and_join(qtbot, win):
    files = sorted((ROOT / "examples" / "imports").iterdir())
    assert {f.suffix.lower() for f in files} & {".step", ".stp"} and {f.suffix.lower() for f in files} & {".glb"}
    for f in files:
        before = len(win.session.scene.bodies)
        win.files.run_import([f], {})
        qtbot.waitUntil(lambda: len(win.session.scene.bodies) > before, timeout=20000)
    qtbot.wait(450)
    win.activateWindow()            # offscreen, a closing progress dialog leaves no window active
    qtbot.wait(20)
    ids = list(win.session.scene.bodies)
    win.session.select(ids[:2])
    win.begin_constraint("hinge")
    key(qtbot, win, Qt.Key_Return)
    assert len(win.session.scene.constraints) == 1
    shot(qtbot, win, "imported")
    win.session.advance(1)
    assert all(np.isfinite(p).all() for p, _ in win.session.engine.poses().values())


def test_modes_themes_and_small_windows(qtbot, win):
    win.files.open_example(ask=False)
    qtbot.wait(450)
    win.session.select([list(win.session.scene.bodies)[0]])
    win.session.advance(1)
    for mode in ("simple", "balanced", "engineering"):
        win.top_bar.mode.changed.emit(mode)
        assert win.mode == mode
        shot(qtbot, win, f"general_{mode}")
    assert win.motion.isVisible()
    win.set_theme("light")
    win.resize(1280, 720)
    shot(qtbot, win, "general_light_1280")
    win.set_theme("dark")
    assert win.width() == 1280 and win.height() == 720      # nothing forces the window to be larger
    win.resize(1920, 1080)
    shot(qtbot, win, "general_1920")


def test_hand_poses_from_the_panel(qtbot, win):
    win.files.insert_hand()
    qtbot.wait(450)
    win.tabs.setCurrentWidget(win.pose)
    settle(qtbot, win)
    assert {"Open", "Fist", "Pinch"} <= set(win.pose.preset_chips)
    win.pose.preset_chips["Fist"].click()
    assert win.session.playing
    win.session.pause()
    win.session.advance(2)
    joint = next(c for c in win.session.scene.constraints.values() if c.name == "Index PIP")
    value = np.degrees(win.session.engine.constraint_state(joint.id).value)
    assert 60 < value < 108
    shot(qtbot, win, "hand_fist")
    curl = next(i for i, c in win.session.scene.controls.items() if "index" in c.name.lower())
    row = win.pose.sliders[curl]
    win.activateWindow()
    row.slider.setFocus(Qt.TabFocusReason)
    QTest.keyClick(row.slider, Qt.Key_Home)
    win.session.pause()
    win.session.advance(2)
    assert np.degrees(win.session.engine.constraint_state(joint.id).value) < 20
    shot(qtbot, win, "hand_point")


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: e.key)
def test_examples_open_and_run(qtbot, win, example):
    assert win.files.open_example(example.key, ask=False) is not False
    qtbot.wait(450)
    win.session.advance(1.5)
    assert not win.session.engine.warnings
    image = shot(qtbot, win, f"example_{example.key}")
    assert isinstance(image, QImage) and image.width() == 1366


def test_typing_does_not_trigger_shortcuts(qtbot, win):
    two_blocks(qtbot, win)
    win.tree.filter.setFocus() if hasattr(win.tree, "filter") else None
    field = win.focusWidget()
    QTest.keyClicks(field, "g .")
    assert win.session.at_start and not win.session.playing


def test_screenshot_command_line(tmp_path):
    out = tmp_path / "shot.png"
    r = subprocess.run([str(ROOT / "run.sh"), "--example", "four_bar", "--screenshot", str(out), "--seconds", "1"],
                       capture_output=True, text=True, timeout=50)
    assert r.returncode == 0, r.stderr
    assert QImage(str(out)).width() == 1366


def test_axis_maths_used_by_the_view():
    assert np.allclose(quat_rotate(quat_from_z([0, 1, 0]), [0, 0, 1]), [0, 1, 0]) and Tool.PICK
