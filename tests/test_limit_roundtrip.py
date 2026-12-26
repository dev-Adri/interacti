"""Independent integration review of 3D limit-handle edits in the real MainWindow.

Covers the full path from a projected 3D viewport handle drag through the Session, Inspector,
compiled MuJoCo joint range, undo/redo and Escape cancellation with Simulation OFF and ON.
Also measures the real full-window Inspector angular Dial latency on the exoskeleton example
and writes review artefacts under the git-ignored .scratch/roundtrip directory.
"""
from __future__ import annotations

import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_from_z
from interacti.model import Body, Scene
from interacti.ui import theme
from interacti.ui.main_window import MainWindow
from interacti.ui.screenshot import compose_screenshot

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / ".scratch" / "roundtrip"


def settle(win, rounds=4):
    app = QApplication.instance()
    for _ in range(rounds):
        app.processEvents()
        win.flush()
    win.viewport.grab_image()


def rig_scene():
    sc = Scene()
    sc.world.gravity_enabled = False
    a = sc.add_body(Body(id="base", name="Base", motion="static", position=[0, 0, 0.5]))
    b = sc.add_body(Body(id="arm", name="Arm", position=[0.2, 0, 0.5]))
    c = sc.connect("hinge", a.id, b.id, [0.1, 0, 0.5], quat_from_z([0, 1, 0]), id="elbow", name="Elbow",
                   limited=True, lower=-0.5, upper=0.5)
    return sc, c.id


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *e: errors.append(e))
    theme.apply_theme(QApplication.instance(), "dark")
    w = MainWindow(settings=QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    w.resize(1366, 768)
    w.viewport.animation_ms = 0
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    w.show()
    settle(w)
    yield w
    w.session.pause()
    w._closing = True
    w.close()
    QApplication.instance().processEvents()
    assert not errors


def prepare_rig(win, simulation_on):
    sc, cid = rig_scene()
    s = win.session
    s.replace_scene(sc)
    win.frame()
    settle(win)
    s.select([], [cid])
    win._inspect_constraint(cid)
    settle(win)
    if simulation_on:
        win.acts["simulate"].trigger()
        assert s.simulating
        win.acts["pause"].trigger()
        assert s.simulating and s.paused
        s.advance(0.05)
        settle(win)
    else:
        assert not s.simulating
    return cid


def joint_range(win, cid):
    s = win.session
    link = s.engine._links[cid]
    j = link.joints[0]
    return np.array(s.engine.m.jnt_range[j], float), bool(s.engine.m.jnt_limited[j])


def angular_handle(win, cid, which):
    v = win.viewport
    v._refresh_glyphs()
    for h in v.constraint_layer.handles:
        if h["cid"] == cid and h["kind"] == "angular_end" and h["axis"] == 0 and h.get("which") == which:
            return h
    raise AssertionError(f"no angular handle {which!r} for {cid}")


def endpoint_points(win, cid, which, target_angle):
    v = win.viewport
    h = angular_handle(win, cid, which)
    target_world = h["origin"] + (h["u"] * math.cos(target_angle) + h["v"] * math.sin(target_angle)) * h["radius"]
    start = v.project(np.asarray(h["world"], float)).toPoint()
    end = v.project(np.asarray(target_world, float)).toPoint()
    assert v.rect().contains(start) and v.rect().contains(end), (start, end, v.rect())
    return start, end


def move_between(widget, a, b, i, steps):
    t = i / steps
    return QPoint(round(a.x() + (b.x() - a.x()) * t), round(a.y() + (b.y() - a.y()) * t))


@pytest.mark.parametrize("simulation_on", [False, True], ids=["sim-off", "sim-on"])
def test_real_viewport_hinge_drag_session_inspector_engine_undo_redo(win, simulation_on):
    cid = prepare_rig(win, simulation_on)
    s, v = win.session, win.viewport
    app = QApplication.instance()
    clock = s.engine.time
    c0 = s.scene.constraints[cid]
    initial = (float(c0.lower), float(c0.upper))
    assert initial == (-0.5, 0.5)
    rng0, limited0 = joint_range(win, cid)
    assert np.allclose(rng0, initial) and limited0

    records, limit_events, scene_events, history_events = [], [], [], []
    v.limits_edited.connect(lambda c_id, lo, hi, second: records.append((c_id, float(lo), float(hi), bool(second))))
    s.limits_changed.connect(lambda c_id: limit_events.append(c_id))
    s.scene_changed.connect(lambda: scene_events.append(1))
    s.history_changed.connect(lambda: history_events.append(1))
    loads = []
    orig_load = s.engine.load
    s.engine.load = lambda *a, **k: (loads.append(1), orig_load(*a, **k))[1]

    start, end = endpoint_points(win, cid, "hi", 0.2)
    QTest.mouseMove(v, start)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    steps = 6
    for i in range(1, steps + 1):
        QTest.mouseMove(v, move_between(v, start, end, i, steps))
        app.processEvents()
        c = s.scene.constraints[cid]
        rng, limited = joint_range(win, cid)
        # Every intermediate move is committed to the Session and live compiled model without rebuilding.
        assert np.allclose(rng, [c.lower, c.upper]) and limited
        assert s.engine.time == pytest.approx(clock)
        assert s.undo_label == "Limits"
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    settle(win)

    c = s.scene.constraints[cid]
    assert c.lower == pytest.approx(-0.5)
    assert c.upper == pytest.approx(0.2, abs=0.03)
    assert 0.0 < c.upper < 0.5
    assert s.scene.constraints[cid] is c
    # The viewport must edit through the Session, not leave the session on a stale scene object.
    assert v.scene is s.scene

    assert records and records[-1][0] == cid and records[-1][3] is False
    assert records[-1][2] == pytest.approx(c.upper)
    assert limit_events and set(limit_events) == {cid}
    assert history_events
    assert scene_events == []                 # fast path: no full scene refresh per drag event
    assert loads == []                        # no MuJoCo model rebuild while dragging
    assert s.engine.time == pytest.approx(clock)
    assert s.dirty and s.undo_label == "Limits" and s.redo_label is None

    rng, limited = joint_range(win, cid)
    assert limited and np.allclose(rng, [c.lower, c.upper])
    assert win.inspector.kind == "constraint" and win.inspector._limit_cid == cid
    assert win.inspector.range.lower_edit.value() == pytest.approx(c.lower)
    assert win.inspector.range.upper_edit.value() == pytest.approx(c.upper)
    assert win.inspector.range.range() == pytest.approx((c.lower, c.upper))

    dragged = (c.lower, c.upper)
    # A single drag is one undo step, through the real window action.
    win.acts["undo"].trigger()
    settle(win)
    cu = s.scene.constraints[cid]
    assert (cu.lower, cu.upper) == pytest.approx(initial)
    rng, limited = joint_range(win, cid)
    assert limited and np.allclose(rng, initial)
    assert win.inspector.range.lower_edit.value() == pytest.approx(initial[0])
    assert win.inspector.range.upper_edit.value() == pytest.approx(initial[1])
    assert win.inspector.range.range() == pytest.approx(initial)
    assert s.engine.time == pytest.approx(clock)
    assert s.simulating is simulation_on and s.paused is simulation_on
    assert not s.dirty
    assert s.redo_label == "Limits"
    assert s.undo_label == ("Simulation" if simulation_on else None)

    win.acts["redo"].trigger()
    settle(win)
    cr = s.scene.constraints[cid]
    assert (cr.lower, cr.upper) == pytest.approx(dragged)
    rng, limited = joint_range(win, cid)
    assert limited and np.allclose(rng, dragged)
    assert win.inspector.range.upper_edit.value() == pytest.approx(dragged[1])
    assert win.inspector.range.range() == pytest.approx(dragged)
    assert s.engine.time == pytest.approx(clock)
    assert s.simulating is simulation_on and s.paused is simulation_on
    assert s.dirty and s.undo_label == "Limits" and s.redo_label is None


@pytest.mark.parametrize("simulation_on", [False, True], ids=["sim-off", "sim-on"])
def test_real_viewport_limit_escape_cancel_has_no_session_side_effects(win, simulation_on):
    cid = prepare_rig(win, simulation_on)
    s, v = win.session, win.viewport
    app = QApplication.instance()
    clock = s.engine.time
    c = s.scene.constraints[cid]
    initial = (float(c.lower), float(c.upper))
    initial_range, _ = joint_range(win, cid)
    undo_before, redo_before, dirty_before = s.undo_label, s.redo_label, s.dirty
    assert not dirty_before

    start, end = endpoint_points(win, cid, "hi", -0.2)
    QTest.mouseMove(v, start)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    for i in range(1, 3):
        QTest.mouseMove(v, move_between(v, start, end, i, 6))
        app.processEvents()
    mid = s.scene.constraints[cid]
    assert mid.upper != pytest.approx(initial[1])
    assert s.engine.time == pytest.approx(clock)

    QTest.keyClick(v, Qt.Key.Key_Escape)
    app.processEvents()
    # The first Escape restores the pre-drag state everywhere.
    restored = s.scene.constraints[cid]
    assert (restored.lower, restored.upper) == pytest.approx(initial)
    rng, limited = joint_range(win, cid)
    assert limited and np.allclose(rng, initial_range)
    assert win.inspector.range.range() == pytest.approx(initial)
    assert win.inspector.range.lower_edit.value() == pytest.approx(initial[0])
    assert win.inspector.range.upper_edit.value() == pytest.approx(initial[1])

    # More mouse motion and release after cancel must not revive the drag.
    QTest.mouseMove(v, move_between(v, start, end, 4, 6))
    app.processEvents()
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    settle(win)
    assert (s.scene.constraints[cid].lower, s.scene.constraints[cid].upper) == pytest.approx(initial)
    assert np.allclose(joint_range(win, cid)[0], initial_range)
    assert win.inspector.range.range() == pytest.approx(initial)
    # Cancelling a drag must not leave a phantom undo step or dirty flag behind.
    assert s.undo_label == undo_before
    assert s.redo_label == redo_before
    assert s.dirty is dirty_before
    assert s.engine.time == pytest.approx(clock)


def test_full_window_inspector_angular_dial_latency_and_composed_screenshot(win):
    OUT.mkdir(parents=True, exist_ok=True)
    s, v = win.session, win.viewport
    app = QApplication.instance()
    assert win.files.open_example("exoskeleton", ask=False) is not False
    settle(win)
    cid = next(c.id for c in s.scene.constraints.values() if c.name == "Index PIP" and c.type == "hinge")
    s.select([], [cid])
    win._inspect_constraint(cid)
    settle(win)

    assert win.inspector.kind == "constraint" and win.inspector._limit_cid == cid
    dial = win.inspector.range.dial
    assert win.inspector.range.view() is dial
    assert dial.isVisible() and dial.accessibleName() == "Angle limits dial"
    c = s.scene.constraints[cid]
    initial = (float(c.lower), float(c.upper))
    initial_deg = [math.degrees(x) for x in initial]
    assert initial_deg == pytest.approx([0.0, 105.0], abs=1e-6)

    upper_handle = dial.handle_pos("upper")
    start = upper_handle.toPoint()
    assert dial.rect().contains(start)
    assert dial.handle_at(upper_handle) == "upper"
    angle0 = math.degrees(math.atan2(start.x() - dial.center.x(), -(start.y() - dial.center.y())))
    loads = []
    orig_load = s.engine.load
    s.engine.load = lambda *a, **k: (loads.append(1), orig_load(*a, **k))[1]

    QTest.mousePress(dial, Qt.LeftButton, Qt.NoModifier, start)
    durations = []
    total0 = time.perf_counter()
    for i in range(1, 31):
        target = dial.point(angle0 + i, dial.radius).toPoint()
        t0 = time.perf_counter()
        QTest.mouseMove(dial, target)
        app.processEvents()
        durations.append((time.perf_counter() - t0) * 1000.0)
    total_ms = (time.perf_counter() - total0) * 1000.0
    QTest.mouseRelease(dial, Qt.LeftButton, Qt.NoModifier, dial.point(angle0 + 30, dial.radius).toPoint())
    settle(win)

    c = s.scene.constraints[cid]
    final_deg = [math.degrees(c.lower), math.degrees(c.upper)]
    assert final_deg == pytest.approx([0.0, 135.0], abs=1.0)
    assert not loads
    assert s.undo_label == "Limits" and s.dirty
    rng, limited = joint_range(win, cid)
    assert limited and np.allclose(rng, [c.lower, c.upper])
    assert win.inspector.range.range() == pytest.approx((c.lower, c.upper))
    assert win.inspector.range.upper_edit.value() == pytest.approx(c.upper)
    assert total_ms < 1000.0

    report = [
        f"window={win.width()}x{win.height()} platform={app.platformName()}",
        f"scene=exoskeleton constraint={cid} Index PIP",
        f"initial_deg={initial_deg} final_deg={final_deg}",
        f"events=30 loads={len(loads)} total_ms={total_ms:.3f}",
        f"mean_ms={statistics.mean(durations):.3f} median_ms={statistics.median(durations):.3f} "
        f"min_ms={min(durations):.3f} max_ms={max(durations):.3f}",
        "per_event_ms=" + ",".join(f"{d:.3f}" for d in durations),
    ]
    (OUT / "latency.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    # Frame the selected hinge so its 3D handles are large and clearly visible beside the dial.
    win.frame_selection()
    settle(win)
    assert angular_handle(win, cid, "hi") is not None
    image = compose_screenshot(win)
    assert image.width() == win.width() and image.height() == win.height()
    assert image.save(str(OUT / "limits.png"))
