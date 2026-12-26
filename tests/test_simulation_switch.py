"""The Simulation switch, the reference pose and everything that depends on them, in the real main window."""
import json
import zipfile

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from interacti.io.project import ProjectError, load_project
from interacti.mathx import quat_from_z
from interacti.model import Body, Scene
from interacti.session import Session
from interacti.templates.examples import EXAMPLES
from interacti.ui import theme
from interacti.ui.main_window import MainWindow
from interacti.ui.motion_panel import MotionPanel
from interacti.viewport.widget import Tool


@pytest.fixture
def win(qtbot, tmp_path):
    app = QApplication.instance()
    before = app.styleSheet(), app.font(), app.palette()
    theme.apply_theme(app, "dark")
    w = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    w.resize(1366, 768)
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    w.show()
    w.flush()
    yield w
    w.session.pause()
    app.setStyleSheet(before[0])
    app.setFont(before[1])
    app.setPalette(before[2])


def swing(gravity=True):
    """A post, an arm hinged to it, and a loose ball."""
    s = Scene()
    s.world.gravity_enabled = gravity
    post = s.add_body(Body(id="post", name="Post", motion="static", position=[0, 0, .5]))
    arm = s.add_body(Body(id="arm", name="Arm", position=[.2, 0, .5], size={"x": .2, "y": .04, "z": .04}))
    s.add_body(Body(id="ball", name="Ball", shape="sphere", size={"radius": .05}, position=[.6, 0, .4]))
    s.connect("hinge", post.id, arm.id, [.08, 0, .5], quat_from_z([0, 1, 0]), id="pin", name="Pin")
    return s


def key(w, k, mod=Qt.NoModifier):
    w.viewport.setFocus()
    QTest.keyClick(w.viewport, k, mod)
    w.flush()


def poses(s):
    return {i: (np.array(p), np.array(q)) for i, (p, q) in s.engine.poses().items()}


def scene_poses(s):
    return {i: s.scene.body_frame(i) for i in s.scene.bodies}


def assert_same(a, b, atol=1e-9):
    assert a.keys() == b.keys()
    for i in a:
        np.testing.assert_allclose(a[i][0], b[i][0], atol=atol)
        assert abs(np.dot(a[i][1], b[i][1])) == pytest.approx(1, abs=1e-9)


def toasts(w):
    return " ".join(t.text for t in w.workspace.toasts)


# -- the switch --------------------------------------------------------------------------------------------
def test_one_switch_by_mouse_key_and_menu(qtbot, win):
    s, switch = win.session, win.top_bar.simulation
    s.replace_scene(swing())
    menu = next(a.menu() for a in win.menu_bar.actions() if a.text() == "&Simulation")
    assert menu.actions()[0] is win.acts["simulate"]
    for turn in (lambda: qtbot.mouseClick(switch, Qt.LeftButton), lambda: key(win, Qt.Key_Space), win.acts["simulate"].trigger):
        for on in (True, False):
            turn()
            assert (s.simulating, s.playing, switch.isChecked(), win.acts["simulate"].isChecked()) == (on,) * 4
            assert win.viewport.physics_drag == on and ("off" in win.hint.text()) == on
    assert not any(b.text() == "Play" for b in win.findChildren(QPushButton))


def test_off_means_time_stands_still_and_parts_are_editable(qtbot, win):
    s = win.session
    s.replace_scene(swing())
    before = poses(s)
    qtbot.wait(60)
    assert s.engine.time == 0
    assert_same(before, poses(s))
    s.select(["ball"])
    win.set_tool(Tool.MOVE)
    win.flush()
    assert win.viewport.gizmo.frame is not None and s.begin_transform()
    s.end_transform(False)
    win.acts["simulate"].trigger()
    win.flush()
    assert win.viewport.gizmo.frame is None and not s.begin_transform() and not win.acts["drop"].isEnabled()


def test_off_keeps_the_pose_at_rest_and_on_does_not_snap(qtbot, win):
    s = win.session
    s.replace_scene(swing())
    win.acts["simulate"].trigger()
    qtbot.waitUntil(lambda: s.engine.time > .15, timeout=4000)
    s.pause()                                               # so that the pose can be compared
    now = poses(s)
    assert np.linalg.norm(s.engine.body_state("ball").linear_velocity) > .5
    win.acts["simulate"].trigger()
    assert not s.simulating and s.engine.time == 0
    assert_same(now, scene_poses(s))
    assert_same(now, poses(s))
    for i in s.scene.bodies:
        assert s.engine.body_state(i).speed == pytest.approx(0, abs=1e-12)
    s.select(["ball"])
    assert s.begin_transform()                              # editable at once
    s.end_transform(False)
    s.step()                                                # on again: only gravity acts, from rest
    for i, (p, _) in poses(s).items():
        assert np.linalg.norm(p - now[i][0]) < 1e-4


def test_a_run_is_one_undo_step(win):
    s = win.session
    s.replace_scene(swing())
    start = scene_poses(s)
    s.advance(.3)
    key(win, Qt.Key_Space)
    end = scene_poses(s)
    assert s.undo_label == "Simulation" and s.dirty and "simulation" in win.acts["undo"].text()
    key(win, Qt.Key_Z, Qt.ControlModifier)
    assert_same(start, scene_poses(s))
    assert_same(start, poses(s))
    assert not s.dirty and not s.scene.reference
    key(win, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert_same(end, scene_poses(s))
    key(win, Qt.Key_Space)
    key(win, Qt.Key_Space) if s.at_start else s.reset()     # nothing simulated yet: turning off adds no step
    assert s.scene.bodies.keys() == start.keys()


def test_switching_on_and_off_without_time_changes_nothing(win):
    s = win.session
    s.replace_scene(swing())
    s.set_simulating(True)
    s.set_simulating(False)
    assert not s.dirty and s.undo_label is None


def test_undo_during_a_run(win):
    s = win.session
    s.replace_scene(swing())
    start = scene_poses(s)
    s.advance(.2)
    win.acts["gravity"].trigger()
    now = poses(s)
    s.undo()                                                # the edit goes, the run goes on
    assert s.simulating and s.scene.world.gravity_enabled and s.undo_label == "Simulation"
    assert_same(now, poses(s), atol=1e-7)
    assert s.redo_label == "Gravity off"
    s.undo()                                                # then the run itself
    assert not s.simulating
    assert_same(start, poses(s))
    s.redo()
    assert_same(now, poses(s), atol=1e-7)


def test_older_redo_steps_wait_until_the_run_is_over(win):
    s = win.session
    s.replace_scene(swing())
    s.select(["ball"])
    s.transform_selection(kind="move", translation=(0, .5, 0))
    s.undo()
    s.advance(.1)
    assert s.redo_label is None and not win.acts["redo"].isEnabled()
    s.redo()
    assert s.simulating and s.scene.bodies["ball"].position[1] == 0
    s.reset()
    assert s.redo_label == "Transform"


def test_gears_and_motors_do_not_snap_back_after_several_turns(win):
    s = Scene()
    s.world.gravity_enabled = False
    for i, x in (("big", 0), ("small", .5)):
        s.add_body(Body(id=i, name=i, position=[x, 0, .5]))
        s.connect("hinge", None, i, [x, 0, .5], id=f"{i}_pin", name=i)
    s.constraints["big_pin"].drive, s.constraints["big_pin"].target = "velocity", 8.0
    win.session.replace_scene(s)
    win.session.add_coupling("big_pin", "small_pin", ratio=.5)
    win.session.advance(1.0)
    assert win.session.engine.constraint_state("big_pin").value > 2 * np.pi
    win.session.stop()
    now = poses(win.session)
    with win.session.edit("Motor off") as scene:
        scene.constraints["big_pin"].drive = "off"
    win.session.advance(.1)
    assert_same(now, poses(win.session), atol=1e-3)


# -- reference pose --------------------------------------------------------------------------------------
def test_reset_returns_to_the_original_after_many_runs(win):
    s = win.session
    s.replace_scene(swing())
    start = scene_poses(s)
    assert not win.acts["reset"].isEnabled()
    for _ in range(3):
        s.advance(.15)
        key(win, Qt.Key_Space)
    s.select(["ball"])
    s.transform_selection(kind="move", translation=(0, 1, 0))       # moving a part does not redefine the reference
    with s.edit("Heavier") as scene:
        scene.bodies["ball"].mass = 3
    moved = scene_poses(s)
    assert win.acts["reset"].isEnabled()
    key(win, Qt.Key_Home)
    assert_same(start, scene_poses(s))
    assert_same(start, poses(s))
    assert s.scene.bodies["ball"].mass == 3 and not win.acts["reset"].isEnabled()
    s.undo()
    assert_same(moved, scene_poses(s))


def test_reset_during_the_first_run_leaves_the_document_alone(win):
    s = win.session
    s.replace_scene(swing())
    start = scene_poses(s)
    s.play()
    s.advance(.2)
    key(win, Qt.Key_Home)
    assert not s.simulating and not s.dirty and s.undo_label is None
    assert_same(start, poses(s))


def test_reference_survives_saving_and_opening(win, tmp_path):
    s = win.session
    s.replace_scene(swing())
    start = scene_poses(s)
    s.advance(.2)
    s.stop()
    end = scene_poses(s)
    s.save(tmp_path / "a.interacti")
    s.new()
    s.open(tmp_path / "a.interacti")
    assert_same(end, scene_poses(s))
    s.advance(.1)
    s.reset()
    assert_same(start, scene_poses(s))


def test_saving_the_current_pose_as_reference(win):
    s = win.session
    s.replace_scene(swing())
    s.advance(.2)
    win.acts["save_pose"].trigger()                         # also possible during a run, which goes on
    assert s.simulating
    kept = poses(s)
    s.advance(.2)
    key(win, Qt.Key_Home)
    assert_same(kept, scene_poses(s))
    s.select(["ball"])
    s.transform_selection(kind="move", translation=(0, 1, 0))
    key(win, Qt.Key_Home, Qt.ShiftModifier)
    assert not win.acts["save_pose"].isEnabled() and not win.acts["reset"].isEnabled()
    s.advance(.2)
    s.reset()
    assert s.scene.bodies["ball"].position[1] == pytest.approx(1)


def test_reset_keeps_parts_added_and_removed_since(win):
    s = win.session
    s.replace_scene(swing())
    start = scene_poses(s)
    s.advance(.2)
    s.stop()
    new = win.add_primitive("box")
    placed = list(s.scene.bodies[new].position)
    s.select(["ball"])
    s.delete_selection()
    s.reset()
    assert new in s.scene.bodies and "ball" not in s.scene.bodies and "ball" not in s.scene.reference
    np.testing.assert_allclose(s.scene.bodies[new].position, placed)
    np.testing.assert_allclose(s.scene.bodies["arm"].position, start["arm"][0])
    s.advance(.1)                                           # its own reference is where it stood before its first run
    s.stop()
    s.reset()
    np.testing.assert_allclose(s.scene.bodies[new].position, placed)


def test_reset_respects_joints_made_since(win):
    s = win.session
    s.replace_scene(swing(gravity=False))
    s.advance(.01)
    s.stop()
    s.select(["ball"])
    s.transform_selection(kind="move", translation=(-.2, 0, .3))
    joined = s.scene.snapshot().connect("fixed", "arm", "ball", [.35, 0, .6], id="weld", name="Weld")
    s.add_constraint(joined)
    s.reset()
    c = s.scene.constraints["weld"]
    np.testing.assert_allclose(s.scene.world_frame(c, "a")[0], s.scene.world_frame(c, "b")[0], atol=1e-6)
    np.testing.assert_allclose(s.scene.bodies["arm"].position, [.2, 0, .5], atol=1e-6)
    assert "fit the present joints" in toasts(win) and not s.can_reset
    assert_same(scene_poses(s), poses(s), atol=1e-6)


def test_examples_always_lead_back_to_their_original(win):
    win.files.open_example("four_bar", ask=False)
    s = win.session
    start = scene_poses(s)
    assert s.scene.world.gravity_enabled and not s.can_reset
    assert s.scene.bodies.keys() <= s.scene.reference.keys()     # the example is its own reference before any edit
    s.select(list(s.scene.bodies))
    s.transform_selection(kind="move", translation=(0, 0, .1))  # moving the assembly keeps its joints seated
    assert s.can_reset
    s.reset()
    assert_same(start, scene_poses(s))


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: e.key)
def test_every_example_can_be_stopped_and_continued(qtbot, example):
    s, notes = Session(), []
    s.message.connect(lambda level, text: notes.append(text))
    scene = example.build()
    scene.save_reference()
    s.replace_scene(scene)
    start = scene_poses(s)
    s.advance(.4)
    now = poses(s)
    s.stop()
    assert_same(now, poses(s), atol=1e-6)
    s.step()
    for i, (p, _) in poses(s).items():
        assert np.linalg.norm(p - now[i][0]) < 2e-3
    s.reset()
    assert_same(start, scene_poses(s))
    assert not [n for n in notes if "line up" in n or "unstable" in n]


# -- pause, step, speed ----------------------------------------------------------------------------------
def test_pause_is_not_off(qtbot, win):
    s, pill = win.session, win.workspace.pill
    s.replace_scene(swing())
    assert not win.acts["pause"].isEnabled()
    key(win, Qt.Key_Space)
    s.advance(.1)
    key(win, Qt.Key_Space, Qt.ShiftModifier)
    t = s.engine.time
    assert s.paused and s.simulating and pill.isVisible() and "paused" in pill.text.text().lower()
    assert win.top_bar.simulation.isChecked() and win.top_bar.simulation.paused
    assert not s.begin_transform() and not s.dirty          # still simulating: nothing was written to the scene
    qtbot.wait(40)
    assert s.engine.time == t
    buttons = {b.text(): b for b in pill.findChildren(QPushButton)}
    buttons["Continue"].click()
    assert s.playing and not pill.isVisible()
    s.pause()
    buttons["Turn off"].click()
    assert not s.simulating and not pill.isVisible() and s.undo_label == "Simulation"


def test_step_from_off_starts_paused(win):
    s = win.session
    s.replace_scene(swing())
    key(win, Qt.Key_Period)
    assert s.paused and s.engine.time == pytest.approx(s.scene.world.timestep)
    key(win, Qt.Key_Period)
    assert s.engine.time == pytest.approx(2 * s.scene.world.timestep)


def test_time_controls_are_in_the_menu_and_in_engineering_mode(win):
    b, s = win.top_bar, win.session
    for mode in ("simple", "balanced", "engineering"):
        win.set_mode(mode)
        assert all(w.isVisible() == (mode == "engineering") for w in b.time_tools)
        assert b.simulation.isVisible() and b.reset.isVisible() and b.gravity.isVisible() and b.collisions.isVisible()
        assert {win.acts["pause"], win.acts["step"]} <= set(win.time_menu.actions())
    win.speed_acts[.25].trigger()
    assert s.speed == .25 and b.speed.currentData() == .25
    s.set_speed(1.0)
    assert win.speed_acts[1.0].isChecked() and not win.speed_acts[.25].isChecked()


def test_motion_recording_outlives_the_run(qtbot, win):
    s = win.session
    s.replace_scene(swing())
    p = MotionPanel(s)
    qtbot.addWidget(p)
    p.show()
    s.select(["ball"])
    for _ in range(5):
        s.advance(.02)
    s.stop()
    trace = p.traces["body", "ball", "z"]
    assert len(trace.t) == 6 and trace.t[-1] == pytest.approx(.1)
    s.advance(.02)
    assert len(trace.t) == 1 or trace.t[-1] == pytest.approx(.02)


# -- gravity, collisions, contacts ------------------------------------------------------------------------
def test_new_scenes_have_no_gravity_and_float(win):
    s = win.session
    assert not s.scene.world.gravity_enabled and not win.acts["gravity"].isChecked()
    i = win.add_primitive("box")
    with s.edit("Lift") as scene:
        scene.bodies[i].position = [0, 0, 1]
    s.play()
    s.advance(.3)
    assert s.pose(i)[0][2] == pytest.approx(1) and "Gravity is off" in win.hint.text()
    key(win, Qt.Key_G, Qt.ShiftModifier)                    # independent of the switch, and live
    s.advance(.3)
    win.flush()
    assert s.simulating and s.pose(i)[0][2] < .9 and "Gravity is off" not in win.hint.text()
    s.new()
    assert not s.scene.world.gravity_enabled


def test_collisions_toggle_everywhere(qtbot, win, tmp_path):
    s, b = win.session, win.top_bar.collisions
    s.replace_scene(swing())
    assert b.isChecked()
    qtbot.mouseClick(b, Qt.LeftButton)
    assert not s.scene.collisions_enabled and s.undo_label == "Collisions off"
    s.advance(1.0)
    assert s.pose("ball")[0][2] < -.5                       # through the ground
    s.reset()
    s.save(tmp_path / "c.interacti")
    s.new()
    assert s.scene.collisions_enabled
    s.open(tmp_path / "c.interacti")
    win.flush()
    assert not s.scene.collisions_enabled and not b.isChecked()
    win.tabs.setCurrentWidget(win.world)
    win.world.refresh()
    win.world.collisions_row.widget.click()
    win.flush()
    assert s.scene.collisions_enabled and b.isChecked()
    s.advance(1.0)
    assert s.pose("ball")[0][2] > .03


def test_contacts_and_forces_are_shown_separately(win):
    s, v = win.session, win.viewport
    s.replace_scene(swing())
    s.advance(1.5)
    menu = next(a.menu() for a in win.menu_bar.actions() if a.text() == "&Simulation")
    win.set_mode("simple")
    for k in ("contacts", "forces"):
        assert win.acts[f"show_{k}"] in menu.actions() and win.acts[f"show_{k}"].isVisible()

    def drawn():
        win.flush()
        batch = dict(v.annotation_batches()).get("contacts")
        return None if batch is None else (batch.parts[1, 5, 0] > 0, batch.parts[0, 5, 0] > 0)    # spot, arrow
    assert drawn() is None
    win.acts["show_forces"].trigger()
    assert drawn() == (False, True)
    win.acts["show_contacts"].trigger()
    assert drawn() == (True, True)
    win.acts["show_forces"].trigger()
    assert drawn() == (True, False)


# -- commands during a run ----------------------------------------------------------------------------------
@pytest.mark.parametrize("start", ["mate", "joint", "reanchor", "add", "duplicate", "insert"])
def test_commands_that_need_still_parts_turn_the_simulation_off(win, start):
    s = win.session
    s.replace_scene(swing())
    s.select(["ball"])
    s.play()
    s.advance(.15)
    s.pause()
    now = poses(s)
    s.play()
    s.pause()
    {"mate": win.begin_mate, "joint": lambda: win.begin_constraint("hinge"), "reanchor": lambda: win.begin_reanchor("pin"),
     "add": lambda: win.add_primitive("box"), "duplicate": win.acts["duplicate"].trigger,
     "insert": lambda: win.files.insert_example("cradle")}[start]()
    assert not s.simulating and not win.top_bar.simulation.isChecked() and "off for editing" in toasts(win)
    assert_same(now, {i: p for i, p in scene_poses(s).items() if i in now})
    if start in ("mate", "joint", "reanchor"):
        tool = win.mate if start == "mate" else win.constraint_tool
        assert tool.active
        win.acts["simulate"].trigger()                      # and the switch puts the tool away
        assert not tool.active and s.playing


def test_posing_turns_it_on_but_respects_a_pause(win):
    s = win.session
    scene = swing()
    scene.constraints["pin"].drive = "position"
    s.replace_scene(scene)
    win.pose.refresh()
    row = win.pose.joint_sliders["pin", 0]
    row.valueEdited.emit(.3)
    assert s.playing
    s.pause()
    row.valueEdited.emit(.5)
    assert s.paused and s.scene.constraints["pin"].target == .5
    s.stop()
    win.pose.auto_play = False
    row.valueEdited.emit(.1)
    assert not s.simulating


def test_a_part_made_static_during_a_run_stays_there(win):
    s = win.session
    s.replace_scene(swing())
    s.advance(.2)
    here = s.pose("ball")[0]
    s.select(["ball"])
    win.toggle_static()
    s.advance(.2)
    np.testing.assert_allclose(s.pose("ball")[0], here, atol=1e-9)
    s.stop()
    np.testing.assert_allclose(s.scene.bodies["ball"].position, here, atol=1e-9)


def test_saving_during_a_run_stores_what_is_on_the_screen(win, tmp_path):
    s = win.session
    s.replace_scene(swing())
    s.play()
    s.advance(.2)
    s.pause()
    now = poses(s)
    assert win.files._save(tmp_path / "run.interacti")
    assert not s.simulating and not s.dirty and "now off" in toasts(win)
    stored = load_project(tmp_path / "run.interacti")
    assert_same(now, {i: stored.body_frame(i) for i in stored.bodies})


def test_opening_another_scene_ends_the_run(win):
    s = win.session
    s.replace_scene(swing())
    s.play()
    s.advance(.1)
    s.new()
    win.flush()
    assert not s.simulating and not s.dirty and not win.top_bar.simulation.isChecked() and s.undo_label is None


def test_inspector_offers_to_turn_off(win):
    s = win.session
    s.replace_scene(swing())
    s.select(["ball"])
    s.play()
    s.advance(.1)
    win.inspector.refresh()
    assert not win.inspector.banner.isHidden() and not win.inspector.position.isEnabled()
    next(b for b in win.inspector.banner.buttons if b.text() == "Turn off").click()
    win.inspector.refresh()
    assert win.inspector.banner.isHidden() and win.inspector.position.isEnabled() and not s.simulating


# -- files and layout -----------------------------------------------------------------------------------------
def test_older_projects_open_and_bad_references_are_refused(tmp_path):
    s = Session()
    s.replace_scene(swing())
    s.save(tmp_path / "a.interacti")
    with zipfile.ZipFile(tmp_path / "a.interacti") as z:
        doc = json.loads(z.read("project.json"))

    def write(**values):
        d = json.loads(json.dumps(doc))
        for k in ("reference", "collisions_enabled"):
            del d["scene"][k]
        d["scene"].update(values)
        with zipfile.ZipFile(tmp_path / "b.interacti", "w") as z:
            z.writestr("project.json", json.dumps(d))
        return tmp_path / "b.interacti"
    old = load_project(write())
    assert old.collisions_enabled and old.reference == {} and old.world.gravity_enabled
    assert load_project(write(reference={"gone": [[0, 0, 0], [1, 0, 0, 0]]})).reference == {}
    for bad in ({"reference": []}, {"reference": {"ball": [[0, 0], [1, 0, 0, 0]]}}, {"reference": {"ball": [[0, 0, "x"], [1, 0, 0, 0]]}},
                {"reference": {"ball": [[0, 0, 0], [0, 0, 0, 0]]}}, {"reference": {"ball": 3}}, {"collisions_enabled": 1}):
        with pytest.raises(ProjectError):
            load_project(write(**bad))


@pytest.mark.parametrize("mode", ["simple", "balanced", "engineering"])
def test_toolbar_never_overlaps(qtbot, win, mode):
    win.set_mode(mode)
    b = win.top_bar
    for width in (960, 1100, 1280, 1440):
        win.resize(width, 700)
        qtbot.waitUntil(lambda: b.width() == width)
        QApplication.processEvents()
        assert b._fits() and b.simulation.isVisible()
        edges = [(w.x(), w.x() + w.width()) for w in b._groups]
        assert all(a[1] <= c[0] for a, c in zip(edges, edges[1:])) and edges[-1][1] <= width
