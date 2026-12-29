"""Off-mode gizmo transforms stay live without rebuilding the physics engine or scene meshes per pointer move."""
import time

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from interacti.model import Body
from interacti.templates.hand import build_hand
from interacti.ui import theme
from interacti.ui.main_window import MainWindow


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


def test_off_assembly_transform_is_live_fast_and_undoable(qtbot, win, monkeypatch):
    session = win.session
    scene = build_hand()
    cone = scene.add_body(Body(name="Cone", shape="cone", size={"radius": .04, "length": .12},
                               position=[.3, .1, .3]))
    session.replace_scene(scene)
    session.move_assembly = True
    session.select(list(session.scene.bodies))
    win.acts["move"].trigger()
    win.flush()
    original = {i: np.array(b.position) for i, b in session.scene.bodies.items()}
    hand_body = next(i for i, b in session.scene.bodies.items() if b.name == "Index distal")
    joint = next(c for c in session.scene.constraints.values() if c.body_a and c.body_b)

    loads, scene_sets, rebuilds = [], [], []
    orig_load, orig_scene, orig_rebuild = session.engine.load, win.viewport.set_scene, win.inspector._rebuild
    monkeypatch.setattr(session.engine, "load", lambda *a, **k: (loads.append(1), orig_load(*a, **k))[1])
    monkeypatch.setattr(win.viewport, "set_scene", lambda *a, **k: (scene_sets.append(1), orig_scene(*a, **k))[1])
    monkeypatch.setattr(win.inspector, "_rebuild", lambda: (rebuilds.append(1), orig_rebuild())[1])

    assert session.begin_transform()
    started = time.perf_counter()
    for i in range(20):
        dx = 0.002 * (i + 1)
        session.update_transform("move", translation=(dx, 0, 0))
        win.flush()
        app = QApplication.instance()
        app.processEvents()
        # The viewport bodies and constraint glyphs follow the scene during the drag.
        np.testing.assert_allclose(win.viewport.bodies.positions[win.viewport.bodies.index[hand_body]],
                                   original[hand_body] + [dx, 0, 0])
        assert win.viewport.scene is session.scene
        win.viewport._refresh_glyphs()
        assert win.viewport.constraint_layer.items
        k = win.viewport.constraint_layer.items.index(joint)
        np.testing.assert_allclose(win.viewport.constraint_layer.origin[k],
                                   session.scene.world_frame(joint)[0])
    elapsed = time.perf_counter() - started

    assert loads == [] and scene_sets == [] and rebuilds == []
    assert elapsed < 0.5                             # was > 1 s before removing per-move engine reloads
    assert session.undo_label in (None, "Move")      # not committed yet
    session.end_transform()
    win.flush()
    assert len(loads) == 1                           # one sync when the drag finishes
    assert len(scene_sets) == 1                      # one final scene refresh, not one per move
    assert session.undo_label == "Transform"
    for i, (p, q) in session.engine.poses().items():
        np.testing.assert_allclose(p, session.scene.bodies[i].position)
    np.testing.assert_allclose(session.scene.bodies[hand_body].position, original[hand_body] + [.04, 0, 0])

    # Undo/redo restores and reapplies the moved assembly.
    session.undo()
    np.testing.assert_allclose(session.scene.bodies[hand_body].position, original[hand_body])
    session.redo()
    np.testing.assert_allclose(session.scene.bodies[hand_body].position, original[hand_body] + [.04, 0, 0])

    # The inspector's position field follows a single-part drag live, without rebuilding its panel.
    session.select([cone.id])
    win.flush()
    pixel_before = np.array(session.scene.bodies[cone.id].position)
    assert session.begin_transform()
    session.update_transform("move", translation=(.01, .02, 0))
    win.flush()
    np.testing.assert_allclose(win.inspector.position.value(), pixel_before + [.01, .02, 0])
    session.end_transform()
    win.flush()

    # Turning simulation on afterwards uses the synced scene and works with collisions enabled.
    assert session.scene.collisions_enabled
    session.advance(0.05)
    session.stop()
    assert not session.simulating and session.engine.time == 0
