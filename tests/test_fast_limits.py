"""Fast limit editing: no engine rebuild or scene refresh per drag movement, live ON and undoable OFF."""
import time

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_from_z
from interacti.model import Body, Scene
from interacti.session import Session
from interacti.templates.exo import build_exo_example
from interacti.ui import theme
from interacti.ui.inspector import InspectorPanel


def rig_scene():
    sc = Scene()
    a = sc.add_body(Body(name="Base", motion="static", position=[0, 0, 1]))
    b = sc.add_body(Body(name="Arm", position=[0.2, 0, 1]))
    h = sc.connect("hinge", a.id, b.id, [0.1, 0, 1], quat_from_z([0, 1, 0]), name="Elbow",
                   limited=True, lower=-0.5, upper=0.5)
    return sc, h.id


def test_fast_limits_emits_limits_changed_not_scene_changed_off():
    s = Session()
    sc, cid = rig_scene()
    s.replace_scene(sc)
    s.select([sc.bodies.keys().__iter__().__next__()], [cid])
    scene_changes, history, limit_events = [], [], []
    s.scene_changed.connect(lambda: scene_changes.append(1))
    s.history_changed.connect(lambda: history.append(1))
    s.limits_changed.connect(lambda i: limit_events.append(i))

    for v in (-0.4, -0.3, 0.2):
        s.set_limits(cid, v, 0.6)
    assert scene_changes == []
    assert limit_events == [cid, cid, cid]
    assert len(history) == 3
    assert s.scene.constraints[cid].lower == pytest.approx(0.2)
    assert s.scene.constraints[cid].upper == pytest.approx(0.6)
    assert s.selected_constraints == [cid]                   # selection is kept
    assert s.undo_label == "Limits"
    s.undo()
    assert s.scene.constraints[cid].lower == pytest.approx(-0.5)
    assert s.scene.constraints[cid].upper == pytest.approx(0.5)
    s.redo()
    assert s.scene.constraints[cid].lower == pytest.approx(0.2)
    assert s.scene.constraints[cid].upper == pytest.approx(0.6)


def test_fast_limits_live_on_preserves_clock_and_applies_to_engine():
    s = Session()
    sc, cid = rig_scene()
    sc.world.gravity_enabled = True
    s.replace_scene(sc)
    s.play()
    s.advance(0.05)
    clock = s.engine.time
    loads = []
    orig_load = s.engine.load
    s.engine.load = lambda *a, **k: (loads.append(1), orig_load(*a, **k))[1]
    scene_changes = []
    s.scene_changed.connect(lambda: scene_changes.append(1))

    s.set_limits(cid, -0.1, 0.15)
    assert s.engine.time == pytest.approx(clock)
    assert loads == [] and scene_changes == []
    assert s.engine.m.jnt_range[s.engine._links[cid].joints[0]] == pytest.approx([-0.1, 0.15])
    s.advance(0.4)
    st = s.engine.constraint_state(cid)
    assert st.value <= 0.15 + 1e-3
    assert st.value >= -0.1 - 1e-3


def test_set_limits_direct_api_merges_and_updates_inspector_in_place(qtbot):
    s = Session()
    sc, cid = rig_scene()
    s.replace_scene(sc)
    s.select([], [cid])
    p = InspectorPanel(s)
    theme.apply_theme(QApplication.instance(), "dark")
    qtbot.addWidget(p)
    p.resize(320, 800)
    p.show()
    p.refresh()
    assert p._limit_cid == cid
    builds = []
    orig_rebuild = p._rebuild
    p._rebuild = lambda: (builds.append(1), orig_rebuild())[1]

    s.set_limits(cid, -0.25, 0.4)
    assert builds == []
    assert p.range.lower_edit.value() == pytest.approx(-0.25)
    assert p.range.upper_edit.value() == pytest.approx(0.4)
    assert p.range.range() == pytest.approx((-0.25, 0.4))
    assert s.selected_constraints == [cid]


def test_inspector_mouse_drag_in_exo_is_fast_and_does_not_recompile(qtbot):
    s = Session()
    s.replace_scene(build_exo_example())
    c = next(c for c in s.scene.constraints.values() if c.type == "hinge" and c.limited)
    s.select([], [c.id])
    p = InspectorPanel(s)
    theme.apply_theme(QApplication.instance(), "dark")
    qtbot.addWidget(p)
    p.resize(320, 800)
    p.show()
    p.refresh()
    view = p.range.view()
    app = QApplication.instance()
    app.processEvents()
    point = None
    for y in range(0, view.height(), 3):
        for x in range(0, view.width(), 3):
            if view.handle_at(QPointF(x, y)) == "upper":
                point = QPoint(x, y)
                break
        if point is not None:
            break
    assert point is not None
    loads, scene_changes, limit_events = [], [], []
    orig_load = s.engine.load
    s.engine.load = lambda *a, **k: (loads.append(1), orig_load(*a, **k))[1]
    s.scene_changed.connect(lambda: scene_changes.append(1))
    s.limits_changed.connect(lambda i: limit_events.append(i))
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, point)
    started = time.perf_counter()
    for i in range(30):
        QTest.mouseMove(view, QPoint(max(1, point.x() + i * 2), point.y()))
        app.processEvents()
    elapsed = time.perf_counter() - started
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, QPoint(max(1, point.x() + 60), point.y()))
    assert loads == []
    assert scene_changes == []
    assert limit_events
    assert elapsed < 1.0
    # The numeric fields reflect the last dragged value rather than going stale.
    assert p.range.lower_edit.value() == pytest.approx(s.scene.constraints[c.id].lower)
    assert p.range.upper_edit.value() == pytest.approx(s.scene.constraints[c.id].upper)
