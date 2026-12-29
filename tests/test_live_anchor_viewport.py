"""Regression test: live anchor preview must refresh viewport constraint glyphs."""
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from interacti.mathx import quat_from_z
from interacti.model import Body, Scene
from interacti.session import Session
from interacti.ui.inspector import InspectorPanel
from interacti.viewport import Viewport


def test_typed_anchor_preview_moves_viewport_glyph_and_escape_restores(qtbot):
    s = Session()
    sc = Scene()
    a = sc.add_body(Body(name="Base", motion="static", position=[0, 0, .5]))
    b = sc.add_body(Body(name="Arm", position=[.15, 0, .5]))
    h = sc.connect("hinge", a.id, b.id, [.07, 0, .5], quat_from_z([0, 1, 0]), name="Elbow")
    s.replace_scene(sc)

    p = InspectorPanel(s)
    qtbot.addWidget(p)
    p.resize(320, 800)
    p.show()

    v = Viewport()
    qtbot.addWidget(v)
    v.resize(640, 480)
    v.set_scene(s.scene)
    s.transform_changed.connect(lambda: v.update_scene(s.scene))
    s.scene_changed.connect(lambda: v.set_scene(s.scene))

    s.select([], [h.id])
    p.refresh()
    v.set_selection(s.selected_bodies, s.selected_constraints)
    v._refresh_glyphs()
    assert np.allclose(v.constraint_layer.origin[0], [.07, 0, .5])

    f = p.anchors["both"].fields[0].field
    f.setFocus()
    f.selectAll()
    QTest.keyClicks(f, "90")
    assert np.allclose(s.scene.world_frame(s.scene.constraints[h.id], "a")[0], [.09, 0, .5])
    v._refresh_glyphs()
    assert np.allclose(v.constraint_layer.origin[0], [.09, 0, .5])

    QTest.keyClick(f, Qt.Key.Key_Escape)
    assert np.allclose(s.scene.world_frame(s.scene.constraints[h.id], "a")[0], [.07, 0, .5])
    v._refresh_glyphs()
    assert np.allclose(v.constraint_layer.origin[0], [.07, 0, .5])
