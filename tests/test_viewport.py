"""Viewport behaviour, driven with real mouse and key events on the offscreen platform."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_axis_angle, quat_from_z, quat_rotate
from interacti.model import CONSTRAINT_TYPES, Body, Constraint, MeshAsset, Scene
from interacti.viewport import GizmoDelta, Tool, Viewport, configure_surface_format
from interacti.viewport.camera import Camera
from interacti.viewport.gl import GL
from interacti.viewport.meshes import RayMesh, split_normals

LMB, RMB, MMB = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton
NONE, SHIFT, CTRL, ALT = (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier,
                          Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.AltModifier)


@pytest.fixture(scope="session")
def qapp():
    configure_surface_format()
    yield QApplication.instance() or QApplication([])


def two_boxes(kind=None, **kw):
    s = Scene()
    s.add_body(Body(id="a", name="A", position=[-0.15, 0, 0.05]))
    s.add_body(Body(id="b", name="B", position=[0.15, 0, 0.05], motion="static"))
    if kind:
        c = s.connect(kind, "a", "b", (0, 0, 0.05), quat_from_z([0, -1, 0]), id="c", name="Joint", **kw)
        if kind in ("spring", "distance"):
            c.pos_a, c.pos_b = [0.05, 0, 0], [-0.05, 0, 0]
    return s


@pytest.fixture
def make(qtbot):
    def build(scene=None, size=(800, 600)):
        v = Viewport()
        v.animation_ms = 0
        qtbot.addWidget(v)
        v.resize(*size)
        v.set_scene(scene or two_boxes())
        v.show()
        v.frame()
        v.grab_image()
        return v
    return build


def at(v, p):
    return v.project(np.array(p, float)).toPoint()


def record(signal):
    seen = []
    signal.connect(lambda *a: seen.append(a))
    return seen


def drag(v, a, b, button=LMB, mods=NONE, release=True, steps=4):
    QTest.mousePress(v, button, mods, a)
    for i in range(1, steps + 1):
        q = QPointF(a) + (QPointF(b) - QPointF(a)) * i / steps
        move(v, q.toPoint(), button, mods)
    if release:
        QTest.mouseRelease(v, button, mods, b)


def move(v, p, button=Qt.MouseButton.NoButton, mods=NONE):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QMouseEvent
    e = QMouseEvent(QEvent.Type.MouseMove, QPointF(p), QPointF(v.mapToGlobal(p)), Qt.MouseButton.NoButton, button, mods)
    QApplication.sendEvent(v, e)


def pixels(v):
    im = v.grab_image().convertToFormat(v.grab_image().Format.Format_RGB888)
    return np.frombuffer(im.constBits(), np.uint8).reshape(im.height(), im.bytesPerLine())[:, :im.width() * 3].reshape(
        im.height(), im.width(), 3).astype(int)


# -- camera --------------------------------------------------------------------
@pytest.mark.parametrize("perspective", [True, False])
def test_project_ray_round_trip(perspective):
    cam = Camera()
    cam.perspective = perspective
    cam.resize(900, 500)
    rng = np.random.default_rng(1)
    for _ in range(50):
        cam.yaw, cam.pitch = rng.uniform(-3, 3), rng.uniform(-1.5, 1.5)
        cam.fit_depth(0.1, 5)
        p = cam.target + rng.uniform(-0.3, 0.3, 3)
        xy, w = cam.project(p)
        o, d = cam.ray(*xy)
        assert w > 0
        assert np.linalg.norm(np.cross(p - o, d)) < 1e-9
        assert (p - o) @ d > 0


def test_zoom_keeps_anchor_on_screen():
    cam = Camera()
    p = cam.target + [0.1, 0.05, 0.02]
    before, _ = cam.project(p)
    cam.zoom(0.4, p)
    assert np.allclose(cam.project(p)[0], before)


@pytest.mark.parametrize("name,back,right", [
    ("front", (0, -1, 0), (1, 0, 0)), ("back", (0, 1, 0), (-1, 0, 0)), ("left", (-1, 0, 0), (0, -1, 0)),
    ("right", (1, 0, 0), (0, 1, 0)), ("top", (0, 0, 1), (1, 0, 0)), ("bottom", (0, 0, -1), (1, 0, 0))])
def test_view_presets(make, name, back, right):
    v = make()
    v.view(name)
    assert np.allclose(v.camera.back, back, atol=1e-9)
    assert np.allclose(v.camera.right, right, atol=1e-9)


@pytest.mark.parametrize("size", [0.005, 10.0])
def test_frame_and_depth_adapt_to_scale(make, size):
    s = Scene()
    s.add_body(Body(id="x", size=dict(x=size, y=size, z=size), position=[0, 0, size / 2]))
    v = make(s)
    assert v.pick(v.project([0, 0, size / 2])).body == "x"
    corners = [v.project([x, y, z]) for x in (-size / 2, size / 2) for y in (-size / 2, size / 2) for z in (0, size)]
    assert all(0 < c.x() < 800 and 0 < c.y() < 600 for c in corners)
    assert max(c.y() for c in corners) - min(c.y() for c in corners) > 250
    assert v.camera.near < v.camera.distance - size and v.camera.far > v.camera.distance + size


def test_view_transition_is_animated(make, qtbot):
    v = make()
    v.animation_ms = 80
    v.view("top")
    assert abs(v.camera.pitch - np.pi / 2) > 0.1
    qtbot.waitUntil(lambda: abs(v.camera.pitch - np.pi / 2) < 1e-9, timeout=2000)


def test_navigation(make):
    v = make()
    yaw, target = v.camera.yaw, v.camera.target.copy()
    for button, mods in ((RMB, NONE), (MMB, NONE), (LMB, ALT)):
        drag(v, QPoint(300, 300), QPoint(360, 320), button, mods)
        assert v.camera.yaw != yaw and np.allclose(v.camera.target, target)
        yaw = v.camera.yaw
    for button, mods in ((RMB, SHIFT), (MMB, SHIFT), (LMB, ALT | SHIFT)):
        drag(v, QPoint(300, 300), QPoint(360, 320), button, mods)
        assert v.camera.yaw == yaw and not np.allclose(v.camera.target, target)
        target = v.camera.target.copy()


def test_wheel_zooms_to_cursor(make):
    v = make()
    p = np.array([-0.1, -0.05, 0.1])
    q, d = v.project(p), v.camera.distance
    e = QWheelEvent(q, QPointF(v.mapToGlobal(q.toPoint())), QPoint(), QPoint(0, 240), Qt.MouseButton.NoButton, NONE,
                    Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(v, e)
    assert v.camera.distance < d
    r = v.project(p)
    assert abs(r.x() - q.x()) < 2 and abs(r.y() - q.y()) < 2


def test_view_cube_click(make):
    v = make()
    v.view("front")
    QTest.mouseClick(v, LMB, NONE, QPoint(*v.cube.center(v.camera).astype(int)))
    assert np.allclose(v.camera.back, [0, -1, 0], atol=1e-9)
    v.view("iso")
    face = v.cube._flat(v.camera, [[0, 0, 1]])[0]
    QTest.mouseClick(v, LMB, NONE, QPoint(*face.astype(int)))
    assert np.allclose(v.camera.back, [0, 0, 1], atol=1e-9)


# -- meshes --------------------------------------------------------------------
def test_crease_splitting():
    import trimesh
    box = trimesh.creation.box()
    p, n, i, e = split_normals(box.vertices, box.faces)
    assert len(p) == 24 and len(e) == 12
    assert np.allclose(np.abs(n).max(axis=1), 1)
    ball = trimesh.creation.uv_sphere(radius=1, count=[24, 40])
    soup = ball.triangles.reshape(-1, 3)        # unwelded, as in an STL
    p, n, i, e = split_normals(soup, np.arange(len(soup)).reshape(-1, 3))
    assert len(e) == 0 and len(p) == len(ball.vertices)
    assert np.einsum("ij,ij->i", p, n).min() > 0.99


def test_ray_mesh_matches_brute_force():
    import trimesh
    m = trimesh.creation.torus(1, 0.3)
    fast = RayMesh(m.vertices, m.faces)
    rng = np.random.default_rng(3)
    tri = m.triangles
    for _ in range(60):
        o = rng.normal(size=3)
        o *= 3 / np.linalg.norm(o)
        d = rng.uniform(-0.8, 0.8, 3) - o
        a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        sol = [np.linalg.solve(np.column_stack([x, y, -d]), o - z) for x, y, z in zip(e1, e2, a)]
        ts = [t for u, w, t in sol if u >= 0 and w >= 0 and u + w <= 1 and t > 0]
        hit = fast.cast(o, d)
        assert (hit is None) == (not ts)
        if ts:
            assert hit[0] == pytest.approx(min(ts))


def big_scene(n=320):
    u, w = np.meshgrid(np.linspace(0, 2 * np.pi, n), np.linspace(0.01, np.pi - 0.01, n // 2 + 1))
    r = 0.1 * (1 + 0.1 * np.sin(8 * u) * np.sin(6 * w))
    v = np.column_stack([(r * np.sin(w) * np.cos(u)).ravel(), (r * np.sin(w) * np.sin(u)).ravel(), (r * np.cos(w)).ravel()])
    k = np.arange((n // 2) * n).reshape(n // 2, n)[:, :-1].ravel()
    f = np.vstack([np.column_stack([k, k + n, k + 1]), np.column_stack([k + 1, k + n, k + n + 1])]).astype(np.int32)
    s = Scene()
    s.assets["m"] = MeshAsset("m", "Blob", v, f)
    s.add_body(Body(id="blob", shape="mesh", size={}, asset="m", position=[0, 0, 0.12]))
    return s


def test_large_mesh_picks_interactively(make):
    s = big_scene()
    assert len(s.assets["m"].faces) > 100_000
    v = make(s)
    centre = v.project([0, 0, 0.12])
    assert v.pick(centre).body == "blob"        # builds the ray structure
    times = []
    for i in range(40):
        t = time.perf_counter()
        hit = v.pick(centre + QPointF(i - 20, i / 2))
        times.append(time.perf_counter() - t)
        assert hit.body == "blob"
    assert np.median(times) < 0.010


# -- picking and selection --------------------------------------------------------
def test_click_selects_body_and_ground(make):
    v = make()
    seen = record(v.body_clicked)
    QTest.mouseClick(v, LMB, NONE, at(v, [-0.15, 0, 0.1]))
    QTest.mouseClick(v, LMB, CTRL, at(v, [0.15, 0, 0.1]))
    QTest.mouseClick(v, LMB, SHIFT, at(v, [0.15, 0, 0.1]))
    QTest.mouseClick(v, LMB, NONE, at(v, [0, -0.2, 0]))
    assert seen == [("a", False), ("b", True), ("b", True), (None, False)]


def test_drag_is_not_a_click(make):
    v = make()
    seen = record(v.body_clicked)
    drag(v, at(v, [-0.15, 0, 0.1]), at(v, [0.15, 0, 0.1]))
    assert seen == []


def test_hidden_bodies_are_not_picked(make):
    s = two_boxes()
    s.bodies["a"].visible = False
    v = make(s)
    assert v.pick(v.project([-0.15, 0, 0.1])).body is None


def test_pick_follows_poses_and_scale(make):
    s = two_boxes()
    s.bodies["a"].scale = [1, 1, 3]
    v = make(s)
    v.set_poses({"a": (np.array([0, 0.3, 0.2]), quat_axis_angle([1, 0, 0], np.pi / 2))})
    hit = v.pick(v.project([0, 0.3 - 0.15, 0.2]))       # long axis now along Y
    assert hit.body == "a"
    assert np.allclose(hit.normal, [0, -1, 0], atol=1e-6) and hit.point[1] == pytest.approx(0.15, abs=1e-6)


def test_constraint_has_priority_over_body(make):
    s = two_boxes()
    s.connect("hinge", "a", "b", (-0.15, 0, 0.05), quat_from_z([0, 0, 1]), id="c")     # buried in A
    v = make(s)
    bodies, joints = record(v.body_clicked), record(v.constraint_clicked)
    p = at(v, [-0.15, 0, 0.05])
    move(v, p)
    assert v.hovered_constraint == "c"
    QTest.mouseClick(v, LMB, NONE, p + QPoint(3, 0))
    assert joints == [("c", False)] and bodies == []
    v.set_display(constraints=False)
    QTest.mouseClick(v, LMB, NONE, p)
    assert bodies == [("a", False)]


def test_pick_tool_reports_surface(make):
    s = two_boxes()
    s.bodies["a"].rotation = quat_axis_angle([0, 0, 1], 0.4).tolist()
    v = make(s)
    v.set_tool(Tool.PICK)
    seen = record(v.surface_picked)
    n = quat_rotate(s.bodies["a"].rotation, [0, -1, 0])
    face = np.array(s.bodies["a"].position) + n * 0.05
    move(v, at(v, face))
    assert v._reticle is not None
    QTest.mouseClick(v, LMB, NONE, at(v, face))
    QTest.mouseClick(v, LMB, NONE, at(v, [-0.15, 0, 0.1]))
    QTest.mouseClick(v, LMB, NONE, at(v, [0, -0.2, 0]))
    assert [x[0] for x in seen] == ["a", "a", None]
    assert np.allclose(seen[0][2], n, atol=1e-6) and np.linalg.norm(seen[0][1] - face) < 0.003
    assert np.allclose(seen[1][2], [0, 0, 1]) and np.allclose(seen[2][2], [0, 0, 1])
    assert seen[2][1][2] == pytest.approx(0, abs=1e-9)


def test_context_menu_only_without_drag(make):
    v = make()
    seen = record(v.context_requested)
    p = at(v, [-0.15, 0, 0.1])
    drag(v, p, p + QPoint(40, 0), RMB)
    assert seen == []
    p = at(v, [-0.15, 0, 0.1])
    QTest.mouseClick(v, RMB, NONE, p)
    assert seen[0][0] == "a" and seen[0][1] == v.mapToGlobal(p)


def test_files_dropped(make):
    v = make()
    seen = record(v.files_dropped)
    m = QMimeData()
    m.setUrls([QUrl.fromLocalFile("/tmp/part.stl"), QUrl("https://example.com/x.stl")])
    v.dropEvent(QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, m, LMB, NONE))
    assert seen == [(["/tmp/part.stl"],)]


# -- physics dragging ----------------------------------------------------------------
def test_physics_drag(make):
    v = make()
    v.physics_drag = True
    started, moved, done, clicks = map(record, (v.drag_started, v.drag_moved, v.drag_finished, v.body_clicked))
    top = np.array([-0.15, 0, 0.1])
    a = at(v, top)
    drag(v, a, a + QPoint(60, -30))
    assert started[0][0] == "a" and np.linalg.norm(started[0][1] - top) < 0.003
    grab, last = started[0][1], moved[-1][0]
    assert abs((last - grab) @ v.camera.forward) < 1e-9          # parallel to the screen
    q = v.project(last)
    assert abs(q.x() - a.x() - 60) < 0.5 and abs(q.y() - a.y() + 30) < 0.5
    assert len(done) == 1 and clicks == []
    QTest.mouseClick(v, LMB, NONE, a)
    assert len(started) == 1 and clicks == [("a", False)]
    drag(v, at(v, [0.15, 0, 0.1]), a)                               # static body
    assert len(started) == 1


def test_physics_hold_and_escape(make, qtbot):
    v = make()
    v.physics_drag = True
    started, done = record(v.drag_started), record(v.drag_finished)
    QTest.mousePress(v, LMB, NONE, at(v, [-0.15, 0, 0.1]))
    v.set_poses({"a": (np.array([-0.15, 0, 0.35]), np.array([1.0, 0, 0, 0]))})      # it moved under the cursor
    qtbot.waitUntil(lambda: bool(started), timeout=1000)
    assert started[0][1][2] == pytest.approx(0.4, abs=1e-6)
    QTest.keyClick(v, Qt.Key.Key_Escape)
    assert len(done) == 1
    QTest.mouseRelease(v, LMB, NONE, QPoint(10, 10))
    assert len(done) == 1


# -- gizmo ------------------------------------------------------------------------------
def gizmo_view(make, tool, quat=(1, 0, 0, 0)):
    v = make()
    v.view("iso")
    v.set_gizmo_frame([0, 0, 0.2], quat)
    v.set_tool(tool)
    p = np.array([0, 0, 0.2])
    return v, p, 94 * float(v.camera.world_per_pixel(p[None])[0])


def test_move_along_axis(make):
    v, p, s = gizmo_view(make, Tool.MOVE, quat_axis_angle([0, 0, 1], 0.5))
    started, changed, done, clicks = map(record, (v.gizmo_started, v.gizmo_changed, v.gizmo_finished, v.body_clicked))
    axis = quat_rotate(quat_axis_angle([0, 0, 1], 0.5), [1, 0, 0])
    a, b = p + axis * 0.6 * s, p + axis * (0.6 * s + 0.08)
    move(v, at(v, a))
    assert v.gizmo.hover == "x"
    drag(v, at(v, a), at(v, b))
    d = changed[-1][0]
    assert isinstance(d, GizmoDelta) and d.kind == "move"
    assert np.allclose(d.translation, axis * 0.08, atol=0.002)
    assert np.linalg.norm(np.cross(d.translation, axis)) < 1e-9
    assert np.allclose(d.pivot, p) and np.allclose(d.rotation, [1, 0, 0, 0]) and np.allclose(d.scale, 1)
    assert len(started) == 1 and done == [(True,)] and clicks == []
    assert np.allclose(v.gizmo.frame[0], p + d.translation)


def test_move_in_plane_and_snap(make):
    v, p, s = gizmo_view(make, Tool.MOVE)
    changed = record(v.gizmo_changed)
    a = p + np.array([0.42, 0.42, 0]) * s
    drag(v, at(v, a), at(v, a + [0.053, 0.031, 0]))
    assert np.allclose(changed[-1][0].translation, [0.053, 0.031, 0], atol=0.002)
    v.set_gizmo_frame(p, [1, 0, 0, 0])
    v.snap = (0.01, np.radians(15))
    drag(v, at(v, a), at(v, a + [0.053, 0.031, 0]))
    assert np.allclose(changed[-1][0].translation, [0.05, 0.03, 0], atol=1e-9)
    v.set_gizmo_frame(p, [1, 0, 0, 0])
    drag(v, at(v, a), at(v, a + [0.053, 0.031, 0]), mods=SHIFT)      # Shift switches snapping off
    assert abs(changed[-1][0].translation[0] - 0.05) > 1e-5


def test_rotate_ring(make):
    v, p, s = gizmo_view(make, Tool.ROTATE)
    changed = record(v.gizmo_changed)
    on = lambda deg: at(v, p + s * np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0]))
    QTest.mousePress(v, LMB, NONE, on(-80))
    for deg in range(-75, 36, 5):
        move(v, on(deg), LMB)
    QTest.mouseRelease(v, LMB, NONE, on(35))
    d = changed[-1][0]
    assert d.kind == "rotate" and np.allclose(d.translation, 0)
    assert np.allclose(d.rotation, quat_axis_angle([0, 0, 1], np.radians(115)), atol=0.02)


def test_scale_handles(make):
    v, p, s = gizmo_view(make, Tool.SCALE)
    changed = record(v.gizmo_changed)
    drag(v, at(v, p + [0, 0, 0.8 * s]), at(v, p + [0, 0, 1.2 * s]))
    assert changed[-1][0].scale[2] == pytest.approx(1.5, abs=0.03)
    assert np.allclose(changed[-1][0].scale[:2], 1)
    drag(v, at(v, p), at(v, p) + QPoint(50, 0))
    f = changed[-1][0].scale
    assert f[0] > 1.2 and np.allclose(f, f[0])


def test_escape_cancels_gizmo(make):
    v, p, s = gizmo_view(make, Tool.MOVE)
    changed, done = record(v.gizmo_changed), record(v.gizmo_finished)
    a, b = at(v, p + [0, 0, 0.6 * s]), at(v, p + [0, 0, 1.2 * s])
    drag(v, a, b, release=False)
    v.set_gizmo_frame(p + changed[-1][0].translation, [1, 0, 0, 0])     # the app follows along
    n = len(changed)
    QTest.keyClick(v, Qt.Key.Key_Escape)
    assert done == [(False,)] and np.allclose(v.gizmo.frame[0], p)
    move(v, a, LMB)
    QTest.mouseRelease(v, LMB, NONE, a)
    assert len(changed) == n and len(done) == 1


def test_gizmo_drag_survives_app_feedback(make):
    """Updating the frame on every change must not feed back into the total delta."""
    v, p, s = gizmo_view(make, Tool.MOVE)
    changed = record(v.gizmo_changed)
    v.gizmo_changed.connect(lambda d: v.set_gizmo_frame(p + d.translation, [1, 0, 0, 0]))
    drag(v, at(v, p + [0, 0, 0.6 * s]), at(v, p + [0, 0, 0.6 * s + 0.1]), steps=10)
    assert changed[-1][0].translation[2] == pytest.approx(0.1, abs=0.002)
    assert np.allclose(v.gizmo.frame[0], p + changed[-1][0].translation)


# -- rendering -----------------------------------------------------------------------------
def gl_clean(v):
    v.makeCurrent()
    while GL.glGetError():
        pass
    v.paintGL()
    err = GL.glGetError()
    v.doneCurrent()
    return err == 0


@pytest.mark.parametrize("kind", CONSTRAINT_TYPES)
def test_every_constraint_type_draws(make, kind):
    v = make(two_boxes(kind, limited=True, limited2=True, lower=-0.03 if kind == "slider" else -0.5,
                       upper=0.03 if kind == "slider" else 0.5))
    v.set_display(constraints=False)
    plain = pixels(v)
    v.set_display(constraints=True)
    shown = pixels(v)
    v.set_selection([], ["c"])
    chosen = pixels(v)
    changed = lambda x, y: int((np.abs(x - y).max(axis=2) > 24).sum())
    assert changed(plain, shown) > 60
    assert changed(shown, chosen) > 150
    v.scene.constraints["c"].enabled = False
    v.set_scene(v.scene)
    assert changed(chosen, pixels(v)) > 60
    assert gl_clean(v)


def test_glyph_values_and_limits(make):
    v = make(two_boxes("hinge", limited=True, lower=-0.2, upper=0.5))
    v.pick(QPointF(1, 1))
    layer = v.constraint_layer
    assert layer.values[0] == pytest.approx(0, abs=1e-9) and not layer.at_limit[0]
    # Turn B about the hinge axis (-Y) by 0.5: at the limit; by 0.8: beyond it
    for angle, limit, broken in ((0.3, False, False), (0.5, True, False), (0.8, True, True)):
        q = quat_axis_angle([0, -1, 0], angle)
        v.set_poses({"b": (np.array([0, 0, 0.05]) + quat_rotate(q, [0.15, 0, 0]), q)})
        v.pick(QPointF(1, 1))
        assert layer.values[0] == pytest.approx(angle, abs=1e-6)
        assert (layer.at_limit[0], layer.violated[0]) == (limit, broken)
    v.set_constraint_values({"c": (0.1, None)})
    v.pick(QPointF(1, 1))
    assert layer.values[0] == pytest.approx(0.1)


def test_poses_move_glyphs_without_new_geometry(make):
    v = make(two_boxes("hinge"))
    before, rev = pixels(v), v.constraint_layer.batch.revision
    meshes = {k: m[0] for k, m in v.renderer.meshes.items()}
    v.set_poses({"a": (np.array([-0.15, 0.1, 0.05]), np.array([1.0, 0, 0, 0]))})
    assert np.abs(pixels(v) - before).max() > 50
    assert v.constraint_layer.batch.revision == rev
    assert {k: m[0] for k, m in v.renderer.meshes.items()} == meshes


def test_draft_constraint(make):
    v = make()
    before = pixels(v)
    v.set_draft_constraint(Constraint(type="hinge", body_a="a", body_b=None, pos_a=[0.05, 0, 0], pos_b=[-0.1, 0, 0.05]))
    assert np.abs(pixels(v) - before).max() > 50
    assert v.pick(v.project([-0.1, 0, 0.05])).constraint is None
    v.set_draft_constraint(None)
    assert np.array_equal(pixels(v), before)


def test_all_display_modes_without_gl_errors(make):
    v = make(two_boxes("hinge", limited=True))
    v.set_selection(["a"], ["c"])
    v.set_contacts([SimpleNamespace(position=np.zeros(3), normal=np.array([0, 0, 1.0]), force=5.0, body_a="a", body_b=None)] * 40)
    v.set_drag_line(([0, 0, 0.1], [0.1, 0, 0.3]))
    v.set_gizmo_frame([0, 0, 0.1], [1, 0, 0, 0])
    images = []
    for flags in ({}, dict(contacts=True), dict(labels=True), dict(axes=True), dict(xray=True), dict(wireframe=True),
                  dict(grid=False), dict(shadows=False), dict(limits=False)):
        v.set_display(**{**dict(grid=True, constraints=True, limits=True, contacts=False, shadows=True, labels=False,
                                wireframe=False, xray=False, axes=False), **flags})
        images.append(pixels(v))
        assert gl_clean(v)
        assert flags == {} or np.abs(images[-1] - images[0]).max() > 20
    for tool in (Tool.MOVE, Tool.ROTATE, Tool.SCALE):
        v.set_tool(tool)
        assert np.abs(pixels(v) - images[-1]).max() > 20 and gl_clean(v)
    v.set_theme("light")
    assert pixels(v).mean() > images[0].mean() + 60
    v.set_perspective(False)
    assert gl_clean(v)
    with pytest.raises(TypeError):
        v.set_display(nonsense=True)


def test_empty_scene(make):
    v = make(Scene())
    assert pixels(v).std() > 1 and gl_clean(v)
    seen = record(v.body_clicked)
    QTest.mouseClick(v, LMB, NONE, QPoint(400, 300))
    assert seen == [(None, False)]
    v.set_poses({})
    v.set_scene(None)
    assert gl_clean(v)


def test_resize_and_reparent(make, qtbot):
    from PySide6.QtWidgets import QMainWindow
    v = make()
    before = pixels(v)
    v.resize(500, 400)
    assert v.grab_image().width() == round(500 * v.devicePixelRatioF())
    assert v.pick(v.project([-0.15, 0, 0.1])).body == "a" and gl_clean(v)
    win = QMainWindow()                 # a new top level recreates the GL context
    qtbot.addWidget(win)
    win.setCentralWidget(v)
    win.resize(800, 600)
    win.show()
    after = pixels(v)
    assert gl_clean(v) and after.shape == before.shape and np.abs(after - before).mean() < 2


def test_scene_updates_drop_unused_meshes(make):
    v = make()
    for i in range(80):
        s = two_boxes()
        s.bodies["a"].size = dict(x=0.1 + i * 1e-3, y=0.1, z=0.1)
        v.set_scene(s)
    v.grab_image()
    assert len(v.meshes.items) <= 52 and len(v.renderer.meshes) <= len(v.meshes.items)


def test_selection_outline_is_visible(make):
    v = make()
    plain = pixels(v)
    v.set_selection(["a"], [])
    hit = np.argwhere(np.abs(pixels(v) - plain).max(axis=2) > 60)
    assert len(hit) > 200


def test_frame_time(make):
    """60 bodies, 20 joints, moving every frame: a smoke bound, well above the expected few ms."""
    s = Scene()
    for i in range(60):
        s.add_body(Body(id=str(i), shape=("box", "sphere", "cylinder", "capsule")[i % 4],
                        size=[dict(x=.05, y=.05, z=.05), dict(radius=.03), dict(radius=.02, length=.06),
                              dict(radius=.015, length=.05)][i % 4], position=[(i % 10) * .1, (i // 10) * .1, .1]))
    for i in range(20):
        s.connect("hinge", str(i), str(i + 1), ((i % 10) * .1 + .05, (i // 10) * .1, .1), limited=True)
    v = make(s)
    v.set_selection(["3"], list(s.constraints)[:1])
    times = []
    for k in range(60):
        v.set_poses({b.id: (np.array(b.position) + [0, 0, .001 * k], b.rotation) for b in s.bodies.values()})
        t = time.perf_counter()
        v.grab_image()
        times.append(time.perf_counter() - t)
    print(f"median frame {np.median(times[5:]) * 1000:.2f} ms including read-back")
    assert np.median(times[5:]) < 0.030
