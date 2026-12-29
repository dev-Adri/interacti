"""Direct manipulation of joint limits in the 3D viewport."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_from_z
from interacti.model import Body, Scene
from interacti.viewport import Tool, Viewport, configure_surface_format

LMB, RMB = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
NONE, SHIFT = Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier


@pytest.fixture(scope="session")
def qapp():
    configure_surface_format()
    yield QApplication.instance() or QApplication([])


def scene_with(kind="hinge", **kw):
    s = Scene()
    s.add_body(Body(id="a", name="A", position=[-0.15, 0, 0.05]))
    s.add_body(Body(id="b", name="B", position=[0.15, 0, 0.05], motion="static"))
    axis = [0, 0, 1] if kind == "universal" else [0, -1, 0]
    c = s.connect(kind, "a", "b", (0, 0, 0.05), quat_from_z(axis), id="c", name="Joint", **kw)
    if kind in ("slider", "distance"):
        c.pos_a, c.pos_b = [0.05, 0, 0], [-0.05, 0, 0]
    return s


@pytest.fixture
def make(qtbot):
    def build(scene):
        v = Viewport()
        v.animation_ms = 0
        qtbot.addWidget(v)
        v.resize(800, 600)
        v.set_scene(scene)
        v.show()
        v.frame()
        v.grab_image()
        return v
    return build


def record(signal):
    seen = []
    signal.connect(lambda *a: seen.append(a))
    return seen


def move(v, p, button=Qt.MouseButton.NoButton, mods=NONE):
    e = QMouseEvent(QEvent.Type.MouseMove, QPointF(p), QPointF(v.mapToGlobal(p)),
                    Qt.MouseButton.NoButton, button, mods)
    QApplication.sendEvent(v, e)


def at(v, p):
    return v.project(np.asarray(p, float)).toPoint()


def drag(v, a, b, mods=NONE, steps=5):
    QTest.mousePress(v, LMB, mods, a)
    for i in range(1, steps + 1):
        q = QPointF(a) + (QPointF(b) - QPointF(a)) * i / steps
        move(v, q.toPoint(), LMB, mods)
    QTest.mouseRelease(v, LMB, mods, b)


def handle(v, cid, kind, axis=0, which=None):
    v._refresh_glyphs()
    for h in v.constraint_layer.handles:
        if h["cid"] == cid and h["kind"] == kind and h["axis"] == axis and h.get("which") == which:
            return h
    raise AssertionError(f"missing handle {cid} {kind} axis={axis} which={which}")


def refresh_handles(v):
    v.grab_image()


def test_hinge_endpoint_drag_updates_scene_and_emits(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.7)
    v = make(s)
    v.set_selection([], ["c"])
    refresh_handles(v)
    edited = record(v.limits_edited)
    h = handle(v, "c", "angular_end", 0, "lo")
    target = h["origin"] + (h["u"] * np.cos(-0.1) + h["v"] * np.sin(-0.1)) * h["radius"]
    drag(v, at(v, h["world"]), at(v, target))
    assert np.isclose(s.constraints["c"].lower, -0.1, atol=0.03)
    assert np.isclose(s.constraints["c"].upper, 0.7)
    assert edited and edited[-1][0] == "c" and edited[-1][3] is False
    assert np.isclose(edited[-1][1], s.constraints["c"].lower)
    assert v.scene is s
    refresh_handles(v)
    h2 = handle(v, "c", "angular_end", 0, "lo")
    assert np.allclose(h2["world"], target, atol=0.02)


def test_hinge_ordering_and_wrapping(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    refresh_handles(v)
    edited = record(v.limits_edited)
    h = handle(v, "c", "angular_end", 0, "lo")
    # Dragging the lower endpoint past the upper clamps at the upper bound.
    target = h["origin"] + (h["u"] * np.cos(1.2) + h["v"] * np.sin(1.2)) * h["radius"]
    drag(v, at(v, h["world"]), at(v, target))
    assert s.constraints["c"].lower <= s.constraints["c"].upper + 1e-9
    assert np.isclose(s.constraints["c"].upper, 0.5)
    assert np.isclose(s.constraints["c"].lower, 0.5, atol=1e-6)
    refresh_handles(v)
    # Move upper across the atan2 branch cut: accumulation keeps it continuous near 2*pi.
    s.constraints["c"].lower, s.constraints["c"].upper = 0.0, 0.5
    v.refresh_limits("c")
    h = handle(v, "c", "angular_end", 0, "hi")
    target = h["origin"] + (h["u"] * np.cos(3.3) + h["v"] * np.sin(3.3)) * h["radius"]
    drag(v, at(v, h["world"]), at(v, target))
    assert np.isclose(s.constraints["c"].upper, 3.3, atol=0.04)
    assert edited[-1][3] is False


def test_hinge_arc_drag_shifts_both_limits(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    refresh_handles(v)
    h = handle(v, "c", "arc")
    mid = h["world"]
    target = h["origin"] + (h["u"] * np.cos(0.3) + h["v"] * np.sin(0.3)) * h["radius"]
    drag(v, at(v, mid), at(v, target))
    lo, hi = s.constraints["c"].lower, s.constraints["c"].upper
    assert np.isclose(hi - lo, 0.9, atol=1e-3)
    assert np.isclose(lo, -0.15, atol=0.05)


def test_universal_both_axes_drag(make):
    s = scene_with("universal", limited=True, lower=-0.4, upper=0.6,
                   limited2=True, lower2=-0.3, upper2=0.4)
    v = make(s)
    v.set_selection([], ["c"])
    refresh_handles(v)
    edited = record(v.limits_edited)
    h1 = handle(v, "c", "angular_end", 0, "hi")
    t1 = h1["origin"] + (h1["u"] * np.cos(0.2) + h1["v"] * np.sin(0.2)) * h1["radius"]
    drag(v, at(v, h1["world"]), at(v, t1))
    assert np.isclose(s.constraints["c"].upper, 0.2, atol=0.03)
    assert edited[-1][3] is False
    refresh_handles(v)
    h2 = handle(v, "c", "angular_end", 1, "lo")
    t2 = h2["origin"] + (h2["u"] * np.cos(-0.1) + h2["v"] * np.sin(-0.1)) * h2["radius"]
    drag(v, at(v, h2["world"]), at(v, t2))
    assert np.isclose(s.constraints["c"].lower2, -0.1, atol=0.03)
    assert np.isclose(s.constraints["c"].upper2, 0.4)
    assert edited[-1][3] is True
    assert np.isclose(edited[-1][1], -0.1, atol=0.03)


def test_slider_end_stops_drag(make):
    s = scene_with("slider", limited=True, lower=-0.04, upper=0.04)
    v = make(s)
    v.set_selection([], ["c"])
    refresh_handles(v)
    edited = record(v.limits_edited)
    h = handle(v, "c", "slider_end", 0, "hi")
    target = h["origin"] + h["axis_vec"] * 0.08
    drag(v, at(v, h["world"]), at(v, target))
    assert np.isclose(s.constraints["c"].upper, 0.08, atol=0.004)
    assert np.isclose(s.constraints["c"].lower, -0.04)
    assert edited[-1][3] is False
    assert np.isclose(edited[-1][2], s.constraints["c"].upper)
    refresh_handles(v)
    h = handle(v, "c", "slider_end", 0, "lo")
    target = h["origin"] + h["axis_vec"] * 0.2
    drag(v, at(v, h["world"]), at(v, target))
    assert s.constraints["c"].lower <= s.constraints["c"].upper + 1e-9
    assert np.isclose(s.constraints["c"].lower, s.constraints["c"].upper)


def test_ball_cone_knob_drag_and_clamp(make):
    s = scene_with("ball", limited=True, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    refresh_handles(v)
    edited = record(v.limits_edited)
    h = handle(v, "c", "ball")
    target = h["origin"] + (h["axis_vec"] * np.cos(1.0) + h["radial"] * np.sin(1.0)) * h["scale"]
    drag(v, at(v, h["world"]), at(v, target))
    assert np.isclose(s.constraints["c"].upper, 1.0, atol=0.06)
    assert np.isclose(edited[-1][2], s.constraints["c"].upper)
    refresh_handles(v)
    h = handle(v, "c", "ball")
    target = h["origin"] + h["radial"] * h["scale"]
    drag(v, at(v, h["world"]), at(v, target))
    assert np.isclose(s.constraints["c"].upper, np.pi / 2, atol=0.08)


def test_handles_require_selection_enabled_and_limits_flag(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    assert v.constraint_layer.handles == []
    v.set_selection([], ["c"])
    v._refresh_glyphs()
    assert v.constraint_layer.handles
    edited = record(v.limits_edited)
    h = handle(v, "c", "angular_end", 0, "hi")
    v.set_display(limits=False)
    v._refresh_glyphs()
    assert v.constraint_layer.handles == []
    drag(v, at(v, h["world"]), at(v, h["world"]) + QPoint(20, 0))
    assert edited == []
    v.set_display(limits=True)
    s.constraints["c"].enabled = False
    v.refresh_limits("c")
    assert v.constraint_layer.handles == []
    drag(v, at(v, h["world"]), at(v, h["world"]) + QPoint(20, 0))
    assert edited == []


def test_refresh_limits_updates_glyph_without_scene_reload(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    v.grab_image()
    meshes = {k: m[0] for k, m in v.renderer.meshes.items()}
    before = v.constraint_layer.batch.revision
    c = s.constraints["c"]
    c.lower, c.upper = -0.1, 0.2
    v.refresh_limits("c")
    assert v.scene is s and s.constraints["c"] is c
    assert v.constraint_layer.batch.revision != before
    assert {k: m[0] for k, m in v.renderer.meshes.items()} == meshes
    h = handle(v, "c", "angular_end", 0, "hi")
    assert np.isclose(h["angle"], 0.2)


def test_edge_on_hinge_still_drags(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    # Look along the hinge plane: the angular plane is edge-on.
    v.view("right")
    v.grab_image()
    h = handle(v, "c", "angular_end", 0, "hi")
    a = at(v, h["world"])
    edited = record(v.limits_edited)
    drag(v, a, a + QPoint(0, -60))
    assert edited and s.constraints["c"].upper != 0.5


def test_knob_hover_and_shift_snap(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    v.grab_image()
    h = handle(v, "c", "angular_end", 0, "hi")
    p = at(v, h["world"])
    move(v, p)
    assert v._limit_hover == v.constraint_layer.handle_key(h)
    assert v.hovered_constraint == "c"
    move(v, QPoint(5, 5))
    assert v._limit_hover is None
    h = handle(v, "c", "angular_end", 0, "hi")
    target = h["origin"] + (h["u"] * np.cos(1.137) + h["v"] * np.sin(1.137)) * h["radius"]
    drag(v, at(v, h["world"]), at(v, target), mods=SHIFT)
    assert np.isclose(s.constraints["c"].upper, np.radians(60), atol=1e-6)


def test_double_click_activates_constraint(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    activated, context = record(v.constraint_activated), record(v.context_requested)
    p = at(v, [0, 0, 0.05])
    QTest.mouseDClick(v, LMB, NONE, p)
    assert activated == [("c",)]
    assert context == []
    v.set_selection([], ["c"])
    v.grab_image()
    h = handle(v, "c", "angular_end", 0, "hi")
    QTest.mouseDClick(v, LMB, NONE, at(v, h["world"]))
    assert activated == [("c",), ("c",)]


def test_right_click_constraint_suppresses_menu_but_body_keeps_it(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    context = record(v.context_requested)
    QTest.mouseClick(v, RMB, NONE, at(v, [0, 0, 0.05]))
    assert context == []
    QTest.mouseClick(v, RMB, NONE, at(v, [-0.15, 0, 0.12]))
    assert len(context) == 1 and context[0][0] == "a"
    # Right-drag still orbits even when starting on a constraint.
    yaw = v.camera.yaw
    QTest.mousePress(v, RMB, NONE, at(v, [0, 0, 0.05]))
    move(v, at(v, [0, 0, 0.05]) + QPoint(50, 0), RMB)
    QTest.mouseRelease(v, RMB, NONE, at(v, [0, 0, 0.05]) + QPoint(50, 0))
    assert v.camera.yaw != yaw and len(context) == 1


def test_escape_cancels_limit_drag(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    v.grab_image()
    h = handle(v, "c", "angular_end", 0, "hi")
    a = at(v, h["world"])
    target = h["origin"] + (h["u"] * np.cos(0.2) + h["v"] * np.sin(0.2)) * h["radius"]
    b = at(v, target)
    QTest.mousePress(v, LMB, NONE, a)
    for i in range(1, 4):
        q = QPointF(a) + (QPointF(b) - QPointF(a)) * i / 3
        move(v, q.toPoint(), LMB)
    QTest.keyClick(v, Qt.Key.Key_Escape)
    assert np.isclose(s.constraints["c"].upper, 0.5)
    move(v, b, LMB)
    QTest.mouseRelease(v, LMB, NONE, b)
    assert np.isclose(s.constraints["c"].upper, 0.5)


def test_pick_tool_does_not_grab_limit_handles(make):
    s = scene_with("hinge", limited=True, lower=-0.4, upper=0.5)
    v = make(s)
    v.set_selection([], ["c"])
    v.grab_image()
    v.set_tool(Tool.PICK)
    edited = record(v.limits_edited)
    h = handle(v, "c", "angular_end", 0, "hi")
    # set_tool clears the hovered handle, but the scene still offers one only to select mode.
    a = at(v, h["world"])
    drag(v, a, a + QPoint(30, 20))
    assert edited == []


def aligned_slider_scene(a_motion="dynamic", b_motion=None):
    s = Scene()
    s.add_body(Body(id="a", position=[0, 0, 0], motion=a_motion))
    b = None if b_motion is None else "b"
    if b_motion is not None:
        s.add_body(Body(id="b", position=[0, 0, 0.2], motion=b_motion))
    s.connect("slider", "a", b, (0, 0, 0), (1, 0, 0, 0), id="c", limited=True, lower=-0.05, upper=0.05)
    return s


def part_origin(v, role):
    layer = v.constraint_layer
    return layer.batch.parts[layer.roles.index(role), 3, :3].copy()


@pytest.mark.parametrize("world_b", [False, True])
def test_slider_dynamic_a_anchors_to_fixed_b(make, world_b):
    s = aligned_slider_scene("dynamic", None if world_b else "static")
    v = make(s)
    v.set_selection([], ["c"])
    v._refresh_glyphs()
    fixed_before = {r: part_origin(v, r) for r in ("A", "RAIL", "LOW", "HIGH")}
    car_before = part_origin(v, "B")
    handles_before = {h.get("which"): (h["world"].copy(), h["origin"].copy(), h["axis_vec"].copy())
                      for h in v.constraint_layer.handles if h["kind"] == "slider_end"}
    v.set_poses({"a": (np.array([0, 0, 0.02]), np.array([1.0, 0, 0, 0]))})
    v._refresh_glyphs()
    for role, point in fixed_before.items():
        assert np.allclose(part_origin(v, role), point, atol=1e-7)
    assert np.allclose(part_origin(v, "B"), car_before + [0, 0, 0.02], atol=1e-7)
    for h in v.constraint_layer.handles:
        if h["kind"] == "slider_end":
            world, origin, axis = handles_before[h["which"]]
            assert np.allclose(h["world"], world, atol=1e-7)
            assert np.allclose(h["origin"], origin, atol=1e-7)
            assert np.allclose(h["axis_vec"], axis, atol=1e-7)
    edited = record(v.limits_edited)
    h = handle(v, "c", "slider_end", 0, "hi")
    target = h["origin"] + h["axis_vec"] * 0.08
    drag(v, at(v, h["world"]), at(v, target))
    assert np.isclose(s.constraints["c"].upper, 0.08, atol=0.004)
    assert np.isclose(s.constraints["c"].lower, -0.05)
    assert edited and edited[-1][3] is False


def test_slider_static_a_stays_anchored_to_a_when_b_moves(make):
    s = aligned_slider_scene("static", "dynamic")
    v = make(s)
    v.set_selection([], ["c"])
    v._refresh_glyphs()
    fixed_before = {r: part_origin(v, r) for r in ("A", "RAIL", "LOW", "HIGH")}
    v.set_poses({"b": (np.array([0, 0, 0.22]), np.array([1.0, 0, 0, 0]))})
    v._refresh_glyphs()
    for role, point in fixed_before.items():
        assert np.allclose(part_origin(v, role), point, atol=1e-7)


def test_slider_both_movable_stays_anchored_to_a(make):
    s = aligned_slider_scene("dynamic", "dynamic")
    v = make(s)
    v.set_selection([], ["c"])
    v._refresh_glyphs()
    before = part_origin(v, "RAIL")
    v.set_poses({"a": (np.array([0, 0, 0.02]), np.array([1.0, 0, 0, 0]))})
    v._refresh_glyphs()
    assert np.allclose(part_origin(v, "RAIL"), before + [0, 0, 0.02], atol=1e-7)
