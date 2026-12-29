"""True 2D axis face views and automatic orthographic projection in the viewport."""
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.model import Body, Scene
from interacti.viewport import Viewport, configure_surface_format

LMB, RMB = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
NONE, SHIFT = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier

FACES = {
    "front": ([0, -1, 0], [1, 0, 0]),
    "back": ([0, 1, 0], [-1, 0, 0]),
    "left": ([-1, 0, 0], [0, -1, 0]),
    "right": ([1, 0, 0], [0, 1, 0]),
    "top": ([0, 0, 1], [1, 0, 0]),
    "bottom": ([0, 0, -1], [1, 0, 0]),
}


@pytest.fixture(scope="session")
def qapp():
    configure_surface_format()
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def view(qtbot):
    def build():
        s = Scene()
        s.add_body(Body(id="a", name="A", position=[-0.15, 0, 0.05]))
        s.add_body(Body(id="b", name="B", position=[0.15, 0, 0.05], motion="static"))
        v = Viewport()
        v.animation_ms = 0
        qtbot.addWidget(v)
        v.resize(800, 600)
        v.set_scene(s)
        v.show()
        v.frame()
        v.grab_image()
        return v
    return build


def drag(v, a, b, button=RMB, mods=NONE):
    QTest.mousePress(v, button, mods, a)
    for i in range(1, 5):
        q = (QPointF(a) + (QPointF(b) - QPointF(a)) * i / 4).toPoint()
        e = QMouseEvent(QEvent.Type.MouseMove, QPointF(q), QPointF(v.mapToGlobal(q)),
                        Qt.MouseButton.NoButton, button, mods)
        QApplication.sendEvent(v, e)
    QTest.mouseRelease(v, button, mods, b)


@pytest.mark.parametrize("name,back,right", [(k, *v) for k, v in FACES.items()])
def test_all_six_view_presets_are_exact_axis_ortho(view, name, back, right):
    v = view()
    assert v.camera.perspective
    v.view(name)
    assert not v.camera.perspective
    assert np.array_equal(v.camera.back, np.array(back, float))
    assert np.array_equal(v.camera.right, np.array(right, float))
    # The face view remains orthographic through picking.
    p = np.array([-0.15, 0, 0.05])
    hit = v.pick(v.project(p))
    assert hit is not None and hit.body in {"a", "b"} and not hit.ground


def test_actual_cube_face_click_is_axis_ortho_and_orbit_restores_pref(view):
    v = view()
    v.view("iso")
    assert v.camera.perspective
    top = v.cube._flat(v.camera, [[0, 0, 1]])[0]
    QTest.mouseClick(v, LMB, NONE, QPoint(*top.astype(int)))
    assert not v.camera.perspective
    assert np.array_equal(v.camera.back, np.array([0.0, 0.0, 1.0]))
    assert np.array_equal(v.camera.right, np.array([1.0, 0.0, 0.0]))
    yaw = v.camera.yaw
    drag(v, QPoint(300, 300), QPoint(360, 320))
    assert v.camera.perspective           # previous perspective preference restored on orbit
    assert v.camera.yaw != yaw


def test_switching_faces_keeps_ortho_and_never_overwrites_preference(view):
    v = view()
    for name in ("front", "right", "back", "left", "top", "bottom"):
        v.view(name)
        assert not v.camera.perspective
        assert np.array_equal(v.camera.back, np.array(FACES[name][0], float))
    v.view("iso")
    assert v.camera.perspective            # preference was still True
    v.view("front")
    assert not v.camera.perspective
    drag(v, QPoint(300, 300), QPoint(330, 300))
    assert v.camera.perspective


def test_iso_and_cube_corner_restore_perspective_preference(view):
    v = view()
    v.view("front")
    assert not v.camera.perspective
    v.view("iso")
    assert v.camera.perspective
    v.view("front")
    yaw = v.camera.yaw
    corner = v.cube._flat(v.camera, [[-1, -1, 1]])[0]
    assert v.cube.hit(v.camera, *corner) == (-1, -1, 1)
    QTest.mouseClick(v, LMB, NONE, QPoint(*corner.astype(int)))
    assert v.camera.perspective
    assert v.camera.yaw != yaw


def test_explicit_set_perspective_false_is_preserved(view):
    v = view()
    v.set_perspective(False)
    v.view("front")
    assert not v.camera.perspective
    drag(v, QPoint(300, 300), QPoint(340, 310))
    assert not v.camera.perspective
    v.view("iso")
    assert not v.camera.perspective
    v.view("top")
    corner = v.cube._flat(v.camera, [[1, -1, 1]])[0]
    QTest.mouseClick(v, LMB, NONE, QPoint(*corner.astype(int)))
    assert not v.camera.perspective


@pytest.mark.parametrize("name", ["front", "top"])
def test_ortho_scale_is_independent_of_depth(view, name):
    v = view()
    v.view(name)
    back = v.camera.back
    right = v.camera.right
    p = np.array([0.02, 0.03, 0.1])
    a, b = p - back * 4.0, p + back * 4.0
    sa = v.project(a + right * 0.1).x() - v.project(a).x()
    sb = v.project(b + right * 0.1).x() - v.project(b).x()
    assert sa == pytest.approx(sb, abs=1e-9)
    wpp = v.camera.world_per_pixel(np.vstack([a, b]))
    assert wpp[0] == pytest.approx(wpp[1], abs=1e-12)
    assert abs(sa) == pytest.approx(0.1 / wpp[0], rel=1e-9)


def test_ortho_pan_zoom_and_frame_align(view):
    v = view()
    v.view("front")
    wpp = v.camera.world_per_pixel(v.camera.target[None])[0]
    target = v.camera.target.copy()

    # Shift-drag pan moves the scene by exactly the drag delta in both axes.
    p = np.array([-0.15, 0, 0.05])
    before = v.project(p)
    drag(v, QPoint(300, 300), QPoint(360, 330), RMB, SHIFT)
    after = v.project(p)
    assert abs((after.x() - before.x()) - 60) < 0.5
    assert abs((after.y() - before.y()) - 30) < 0.5
    assert not v.camera.perspective
    assert np.allclose(v.camera.target - target, [-v.camera.right * 60 * wpp + v.camera.up * 30 * wpp][0], atol=1e-9)

    # Wheel zoom keeps the cursor anchor fixed and changes scale with distance.
    q = v.project(np.array([0.05, 0, 0.08]))
    old_distance = v.camera.distance
    e = QWheelEvent(q, QPointF(v.mapToGlobal(q.toPoint())), QPoint(), QPoint(0, 240), Qt.MouseButton.NoButton,
                    NONE, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(v, e)
    assert v.camera.distance < old_distance
    r = v.project(np.array([0.05, 0, 0.08]))
    assert abs(r.x() - q.x()) < 2 and abs(r.y() - q.y()) < 2
    assert not v.camera.perspective
    assert v.camera.world_per_pixel(v.camera.target[None])[0] < wpp

    # Framing in ortho stays orthographic and brings all body corners back in view.
    v.frame()
    assert not v.camera.perspective
    for p in ([-0.2, -0.05, 0], [0.2, 0.05, 0.1]):
        q = v.project(np.array(p))
        assert 0 < q.x() < 800 and 0 < q.y() < 600
