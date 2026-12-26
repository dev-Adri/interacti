"""Inspector, pose, world and motion panels against a real session and engine."""
import csv
import math

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from interacti.mathx import quat_from_z, quat_rotate
from interacti.model import Body, Scene
from interacti.session import Session
from interacti.ui import theme
from interacti.ui.inspector import InspectorPanel
from interacti.ui.motion_panel import MAX_TRACES, MotionPanel
from interacti.ui.pose_panel import PosePanel
from interacti.ui.widgets import QuantityEdit, parse_quantity, unit_words
from interacti.ui.world_panel import WorldPanel


@pytest.fixture
def rig(qtbot):
    s = Session()
    sc = Scene()
    a = sc.add_body(Body(name="Base", motion="static", position=[0, 0, .5]))
    b = sc.add_body(Body(name="Arm", position=[.15, 0, .5]))
    c = sc.add_body(Body(name="Tip", position=[.3, 0, .5]))
    h = sc.connect("hinge", a.id, b.id, [.07, 0, .5], quat_from_z([0, 1, 0]), name="Elbow", limited=True, lower=-.5, upper=1.0,
                   drive="position", drive_gain=200, drive_max=20)
    k = sc.connect("slider", b.id, c.id, [.22, 0, .5], quat_from_z([1, 0, 0]), name="Rail", limited=True, lower=0, upper=.05)
    s.replace_scene(sc)
    s.ids = [a.id, b.id, c.id]
    s.hinge, s.rail = h.id, k.id
    return s


def show(qtbot, panel, w=320, h=800):
    theme.apply_theme(QApplication.instance(), "dark")
    qtbot.addWidget(panel)
    panel.resize(w, h)
    panel.show()
    return panel


def con(s, i): return s.scene.constraints[i]


@pytest.mark.parametrize("text,kind,si", [
    ("12mm", "length", .012), ("0.5 in", "length", .0127), ("2*(3+1) cm", "length", .08), ("30deg", "angle", math.pi / 6),
    ("1 kg", "mass", 1), ("250 g", "mass", .25), ("pi rad", "angle", None), ("__import__('os')", "length", None), ("", "length", None)])
def test_units_are_parsed_safely(text, kind, si):
    if si is None:
        with pytest.raises(ValueError):
            parse_quantity(text, 1.0, unit_words(kind))
    else:
        assert parse_quantity(text, 1.0, unit_words(kind)) == pytest.approx(si)


def test_typing_a_limit_in_degrees(qtbot, rig):
    p = show(qtbot, InspectorPanel(rig))
    rig.select([], [rig.hinge])
    fields = [q for q in p.findChildren(QuantityEdit) if q.kind == "angle" and q.value() == pytest.approx(1.0)]
    f = fields[0].field
    f.setFocus()
    f.selectAll()
    QTest.keyClicks(f, "80")
    QTest.keyClick(f, Qt.Key_Return)
    assert np.degrees(con(rig, rig.hinge).upper) == pytest.approx(80)
    rig.undo()
    assert con(rig, rig.hinge).upper == pytest.approx(1.0) and fields[0].value() == pytest.approx(1.0)


def test_every_selection_builds_in_every_mode_and_theme(qtbot, rig):
    p = show(qtbot, InspectorPanel(rig))
    for name in ("dark", "light"):
        theme.apply_theme(QApplication.instance(), name)
        for mode in ("simple", "balanced", "engineering"):
            p.set_mode(mode)
            for sel, kind in ((([], []), "nothing"), (([rig.ids[1]], []), "body"), ((rig.ids[:2], []), "bodies"),
                              (([], [rig.hinge]), "constraint"), (([], [rig.hinge, rig.rail]), "constraints")):
                rig.select(*sel)
                assert p.kind == kind and not p.grab().isNull()
                assert p.holder.minimumSizeHint().width() <= 320
                assert p.holder.height() >= p.holder.minimumSizeHint().height() - 1     # scrolls instead of squashing


def test_panel_follows_a_scene_that_fills_up(qtbot):
    s = Session()
    p = show(qtbot, InspectorPanel(s))
    s.add_primitive("box")
    s.select()
    texts = " ".join(w.text() for w in p.findChildren(QLabel))
    assert "Nothing selected" in texts and "An empty scene" not in texts


# -- pose -----------------------------------------------------------------------------------------------
def test_joint_target_slider_moves_the_joint(qtbot, rig):
    p = show(qtbot, PosePanel(rig))
    row = p.joint_sliders[rig.hinge, 0]
    assert (rig.rail, 0) not in p.joint_sliders             # not driven
    row.valueEdited.emit(.6)
    assert rig.playing and con(rig, rig.hinge).target == pytest.approx(.6)
    rig.pause()
    rig.advance(2)
    assert rig.engine.constraint_state(rig.hinge).value == pytest.approx(.6, abs=.05)


def test_new_slider_presets_and_undo(qtbot, rig):
    p = show(qtbot, PosePanel(rig))
    p.auto_play = False
    rig.select([], [rig.hinge, rig.rail])
    p.control_name.setText("Reach")
    QTest.keyClick(p.control_name, Qt.Key_Return)
    (ctl,) = rig.scene.controls.values()
    assert ctl.name == "Reach" and len(ctl.channels) == 2 and con(rig, rig.rail).drive == "position"
    assert ctl.value == pytest.approx(1 / 3)                # keeps the current target of the first joint
    p.sliders[ctl.id].valueEdited.emit(1.0)
    assert con(rig, rig.hinge).target == pytest.approx(1.0) and con(rig, rig.rail).target == pytest.approx(.05)
    p.save_preset("Far")
    p.sliders[ctl.id].valueEdited.emit(0.0)
    p.preset_chips["Far"].click()
    assert rig.scene.controls[ctl.id].value == 1 and p.sliders[ctl.id].value() == pytest.approx(1)
    assert not rig.playing
    p.delete_preset("Far")
    assert not rig.scene.presets
    p.delete_control(ctl.id)
    assert not rig.scene.controls
    rig.undo()
    assert ctl.id in rig.scene.controls and ctl.id in p.sliders


# -- world ----------------------------------------------------------------------------------------------
def test_gravity_ground_units_and_notes(qtbot, rig):
    p = show(qtbot, WorldPanel(rig))
    p.planets["Moon"].click()
    assert rig.scene.world.gravity == 1.62 and p.planets["Moon"].isChecked() and not p.planets["Earth"].isChecked()
    p.planets["Zero-g"].click()
    assert not rig.scene.world.gravity_enabled and p.planets["Zero-g"].isChecked()
    p.gravity_row.widget.click()
    assert rig.scene.world.gravity_enabled and rig.scene.world.gravity == 1.62
    p.units.picked.emit("in")
    assert rig.scene.world.length_unit == "in"
    p.notes.setFocus()
    QTest.keyClicks(p.notes, "Swing test")
    p.notes.flush()
    assert rig.scene.notes == "Swing test" and rig.undo_label == "Edit notes"
    p.set_mode("engineering")
    p.timestep.valueEdited.emit(.001)
    assert rig.scene.world.timestep == .001
    p.direction.valueEdited.emit([0, 0, 0], 0)              # refused, not stored
    assert rig.scene.world.gravity_direction == [0, 0, -1]
    p.speed.valueEdited.emit(.25)
    assert rig.speed == .25


# -- motion ----------------------------------------------------------------------------------------------
def test_plots_follow_pin_and_export(qtbot, rig, tmp_path):
    p = show(qtbot, MotionPanel(rig), 900, 200)
    rig.select([], [rig.hinge])
    key = ("joint", rig.hinge, "value")
    assert list(p.traces) == [key]
    p.set_pinned(key, True)
    rig.select([rig.ids[1]])
    qtbot.wait(5)
    assert list(p.traces) == [key, *(("body", rig.ids[1], q) for q in "xyz")]
    for _ in range(30):
        rig.advance(.02)
    assert len(p.traces[key].t) == 31 and p.traces[key].t[-1] == pytest.approx(.6)
    assert not p.grab().isNull()
    p.export_csv(tmp_path / "m.csv")
    rows = list(csv.DictReader(open(tmp_path / "m.csv", encoding="utf-8")))
    assert len(rows) == 31 and float(rows[-1]["Elbow [°]"]) == pytest.approx(
        np.degrees(rig.engine.constraint_state(rig.hinge).value), abs=1e-6)
    assert float(rows[0]["Arm Z [mm]"]) == pytest.approx(500)
    rig.reset()
    assert len(p.traces[key].t) == 1                        # time went back: a new recording
    rig.select(rig.ids)
    assert len(p.traces) == MAX_TRACES and p.full.isVisible()
    rig.select([rig.ids[2]])
    with rig.edit("Remove") as s:
        s.remove_body(rig.ids[2])
    assert all(k[1] != rig.ids[2] for k in p.traces)


def test_edits_keep_the_joint_seated(qtbot, rig):
    p = show(qtbot, InspectorPanel(rig))
    rig.select([rig.ids[1]])
    p.set_mode("engineering")
    z = next(q for q in p.findChildren(QuantityEdit) if q.kind == "length" and q.value() == pytest.approx(.5))
    z.valueEdited.emit(.6)
    s, c = rig.scene, con(rig, rig.hinge)
    assert np.allclose(s.world_frame(c, "a")[0], s.world_frame(c, "b")[0])
    assert np.allclose(quat_rotate(s.world_frame(c)[1], [0, 0, 1]), [0, 1, 0])
