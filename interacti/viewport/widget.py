"""The 3D view widget. It never edits the scene: it shows state it is given and emits signals."""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter, QSurfaceFormat
from PySide6.QtOpenGL import QOpenGLPaintDevice
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from . import overlays
from .aids import Aids
from .bodies import BodySet
from .camera import VIEWS, Camera
from .collision import CollisionLayer
from .gizmo import Gizmo, GizmoDelta, Tool
from .glyphs import DRAFT, Batch, Builder, ConstraintLayer
from .inspection import GREEN, InspectionLayer
from .meshes import MeshCache
from .picking import Hit, cast_bodies
from .theme import THEMES

DRAG_PX = 3.0           # movement below this is a click
HOLD_MS = 140           # a still press on a body becomes a physics grab after this
FACE_VIEWS = frozenset(("front", "back", "left", "right", "top", "bottom"))
FLAGS = dict(grid=True, constraints=True, limits=True, contacts=False, forces=False, shadows=True, labels=False,
             wireframe=False, xray=False, axes=False, all_joints=False, collision_shapes=False)
DENSE_JOINTS = 16       # with more enabled joints than this, only those of the selection are drawn
Mods, Btn = Qt.KeyboardModifier, Qt.MouseButton


def surface_format() -> QSurfaceFormat:
    f = QSurfaceFormat()
    f.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    f.setVersion(3, 3)
    f.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    f.setDepthBufferSize(24)
    f.setStencilBufferSize(8)
    f.setSamples(0)         # the renderer multisamples in its own framebuffer
    f.setSwapInterval(1)
    return f


def configure_surface_format() -> None:
    """Make the viewport's format the application default. Call before creating QApplication."""
    QSurfaceFormat.setDefaultFormat(surface_format())


class Viewport(QOpenGLWidget):
    body_clicked = Signal(object, bool)
    constraint_clicked = Signal(object, bool)
    constraint_activated = Signal(str)
    limits_edited = Signal(str, float, float, bool)
    limits_drag_started = Signal(str)
    limits_drag_finished = Signal(bool)
    surface_picked = Signal(object, object, object)
    drag_started = Signal(str, object)
    drag_moved = Signal(object)
    drag_finished = Signal()
    gizmo_started = Signal()
    gizmo_changed = Signal(object)
    gizmo_finished = Signal(bool)
    context_requested = Signal(object, object)
    files_dropped = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFormat(surface_format())
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(True)
        self.setMinimumSize(120, 90)
        self.camera = Camera()
        self._perspective_pref = self.camera.perspective
        self.theme = THEMES["dark"]
        self.flags = dict(FLAGS)
        self.meshes = MeshCache()
        self.bodies = BodySet()
        self.constraint_layer = ConstraintLayer()
        self.collision_layer = CollisionLayer()
        self.inspection_layer = InspectionLayer()
        self.aids = Aids()
        self.gizmo = Gizmo()
        self.cube = overlays.ViewCube()
        self.renderer = None
        self.scene = None
        self.has_ground, self.length_unit = True, "mm"
        self.tool = Tool.SELECT
        self.snap = None
        self.animation_ms = 260
        self.last_frame_ms = 0.0            # CPU time of the last paint
        self.hovered_body = self.hovered_constraint = None
        self.context_hit: Hit | None = None     # what the last context_requested was about
        self.mouse = (-1.0, -1.0)
        self.gizmo_moving = self.gizmo_snapping = False
        self._physics_drag = False
        self._selected_bodies, self._selected_constraints = set(), set()
        self._values, self._contacts, self._drag_line, self._draft = {}, [], None, None
        self._reticle: Hit | None = None
        self._press = None                  # mouse interaction in progress
        self._limit_hover = None            # key of hovered direct-edit limit handle
        self._limit_drag = None             # active limit handle drag state
        self._limit_snap = False
        self._pending_frame = None
        self._glyphs_stale = True
        self._flight = None                 # camera animation
        self._timer = QTimer(self, interval=12, timeout=self._fly)
        self._hold = QTimer(self, singleShot=True, interval=HOLD_MS, timeout=self._begin_physics_drag)
        ball = Builder()
        ball.shape("sphere", [0, 0, 0], [0.965] * 3, (0, 0, 0), ball.part())
        self._occluder = ball.build()

    # -- state from the application ---------------------------------------------------
    def set_scene(self, scene) -> None:
        """Show a scene at its design poses. Cheap when meshes are unchanged."""
        self.scene = scene
        self.bodies = BodySet(scene, self.meshes)
        self.meshes.prune(set(self.bodies.keys))
        self.has_ground = scene.world.ground if scene else False
        self.length_unit = scene.world.length_unit if scene else "mm"
        if self.hovered_body not in self.bodies.index:
            self.hovered_body = None
        if not scene or self.hovered_constraint not in scene.constraints:
            self.hovered_constraint = None
        self._reticle = None
        self._values = {}
        self._poses_changed()
        self._restyle()

    def update_scene(self, scene) -> None:
        """Refresh a live edit (e.g. a gizmo drag) without rebuilding meshes or constraint geometry."""
        if scene is self.scene:
            self._values = {}
            self._glyphs_stale = True
            self._poses_changed()
            return
        if not self.bodies.update(scene, self.meshes):
            self.set_scene(scene)
            return
        self.scene = scene
        self.meshes.prune(set(self.bodies.keys))
        self.has_ground = scene.world.ground if scene else False
        self.length_unit = scene.world.length_unit if scene else "mm"
        self._values = {}
        self._glyphs_stale = True
        self._poses_changed()
        self._flag_bodies()

    def set_poses(self, poses) -> None:
        self.bodies.set_poses(poses)
        self._poses_changed()

    def set_selection(self, body_ids, constraint_ids) -> None:
        self._selected_bodies, self._selected_constraints = set(body_ids or ()), set(constraint_ids or ())
        self._restyle()

    def set_tool(self, tool: Tool) -> None:
        if self._press and self._press["mode"].startswith("gizmo"):
            self.cancel_interaction()
        self.tool = self.gizmo.tool = tool
        self.gizmo.hover = self._reticle = None
        self.setCursor(Qt.CursorShape.CrossCursor if tool is Tool.PICK else Qt.CursorShape.ArrowCursor)
        self._rehover()

    @property
    def physics_drag(self) -> bool:
        return self._physics_drag

    @physics_drag.setter
    def physics_drag(self, on: bool) -> None:
        if bool(on) == self._physics_drag:
            return                      # repeating the state must not drop a part being held
        if self._press and self._press["mode"] in ("gizmo", "gizmo?", "physics", "physics?"):
            self.cancel_interaction()
        self._physics_drag = bool(on)
        self.update()

    def set_display(self, **flags) -> None:
        unknown = set(flags) - set(FLAGS)
        if unknown:
            raise TypeError(f"Unknown display flags: {', '.join(sorted(unknown))}")
        self.flags.update({k: bool(v) for k, v in flags.items()})
        self._restyle()

    def set_theme(self, name: str) -> None:
        self.theme = THEMES[name]
        self._restyle()

    def set_constraint_values(self, values) -> None:
        self._values = {k: v if isinstance(v, (tuple, list)) else (v, None) for k, v in values.items()}
        self.update()

    def refresh_limits(self, cid: str) -> None:
        """External UI edited a constraint limit in the shared scene; update glyph/handles in place."""
        if not self.scene or cid not in self.scene.constraints:
            return
        self._glyphs_stale = True
        if self._limit_drag is not None:
            # Coalesce rapid incremental drag updates: paint will rebuild the dirty glyph layer once.
            self.update()
            return
        self._refresh_glyphs()
        self.update()

    def set_contacts(self, contacts) -> None:
        self._contacts = list(contacts or ())
        self.update()

    def set_drag_line(self, line) -> None:
        self._drag_line = line
        self.update()

    def set_inspection(self, result, color=GREEN, text="") -> None:
        """Show a clearance result (see interacti.inspection.Inspection) in world coordinates; None removes it."""
        if result is None:
            if self.inspection_layer.batch.empty:
                return
            self.inspection_layer.clear()
        else:
            self.inspection_layer.set(result.point_a, result.point_b, (result.triangles_a, result.triangles_b), color, text)
        self.update()

    def set_draft_constraint(self, constraint) -> None:
        self._draft = constraint
        self._restyle()

    def set_gizmo_frame(self, pos, quat=None) -> None:
        """Place the gizmo; set_gizmo_frame(None) hides it."""
        frame = None if pos is None else (np.array(pos, float), np.array([1.0, 0, 0, 0] if quat is None else quat, float))
        if self.gizmo.active:
            self._pending_frame = (frame,)      # the running drag keeps its own reference
        else:
            self.gizmo.frame = frame
        self.update()

    # -- camera ---------------------------------------------------------------------------
    def _show_perspective(self, on: bool) -> None:
        on = bool(on)
        if self.camera.perspective != on:
            self.camera.perspective = on
            self._fit_depth()
            self.update()

    def _restore_perspective(self) -> None:
        self._show_perspective(self._perspective_pref)

    def set_perspective(self, on: bool) -> None:
        self._perspective_pref = bool(on)
        self._show_perspective(on)

    def frame(self, body_ids=None) -> None:
        """Fit the given bodies (default: all visible ones) in view."""
        self.finish_animation()
        rows = [self.bodies.index[b] for b in body_ids if b in self.bodies.index] if body_ids else []
        rows = rows or list(np.flatnonzero(self.bodies.visible))
        if rows:
            target, distance = self.camera.fit(self.bodies.corners(np.array(rows)))
        else:
            target, distance = np.array([0.0, 0.0, 0.1]), 1.6
        self._fly_to(target=target, distance=distance)

    def view(self, name: str) -> None:
        key = name.lower()
        if key in FACE_VIEWS:
            self._show_perspective(False)       # axis face views are true 2D orthographic
        elif key == "iso":
            self._restore_perspective()
        self.look_from(*(math.radians(a) for a in VIEWS[key]))

    def look_from(self, yaw: float, pitch: float) -> None:
        self.finish_animation()
        turn = (yaw - self.camera.yaw + math.pi) % (2 * math.pi) - math.pi
        self._fly_to(yaw=self.camera.yaw + turn, pitch=pitch)

    def _fly_to(self, **goal) -> None:
        start = {k: getattr(self.camera, k) for k in goal}
        self._flight = (time.perf_counter(), start, goal)
        if self.animation_ms <= 0 or not self.isVisible():
            self.finish_animation()
        else:
            self._timer.start()

    def _fly(self, finish=False) -> None:
        if not self._flight:
            self._timer.stop()
            return
        began, start, goal = self._flight
        t = 1.0 if finish else min((time.perf_counter() - began) * 1000 / max(self.animation_ms, 1), 1.0)
        k = 1 - (1 - t) ** 3
        for name, a in start.items():
            b = goal[name]
            v = a * (b / a) ** k if name == "distance" else a + (b - a) * k
            setattr(self.camera, name, v)
        if t >= 1:
            self._flight = None
            self._timer.stop()
        self._fit_depth()
        self.update()

    def finish_animation(self) -> None:
        """Jump to the end of a running camera transition."""
        self._fly(finish=True)

    def _stop_flight(self) -> None:
        self._flight = None
        self._timer.stop()

    def _fit_depth(self) -> None:
        """Clipping planes around everything visible."""
        self.camera.refresh()
        b, near, far = self.bodies, np.inf, 0.0
        if len(b) and b.visible.any():
            z = (b.centers - self.camera.eye) @ self.camera.forward
            r = b.radii * b.visible
            near, far = float((z - r)[b.visible].min()), float((z + r)[b.visible].max())
        self.camera.fit_depth(near, far)

    # -- queries ----------------------------------------------------------------------------
    def project(self, point) -> QPointF:
        self._fit_depth()
        xy, w = self.camera.project(point)
        return QPointF(*xy) if w > 0 else QPointF(math.nan, math.nan)

    def ray(self, pos: QPointF):
        self._fit_depth()
        return self.camera.ray(pos.x(), pos.y())

    def pick(self, pos: QPointF, constraints=True) -> Hit | None:
        """Topmost constraint glyph, body or ground under a widget position."""
        origin, direction = self.ray(pos)
        if constraints and self.flags["constraints"]:
            self._refresh_glyphs()
            c = self.constraint_layer.pick(self.camera, pos.x(), pos.y())
            if c and c[0] != DRAFT:
                return Hit(None, c[0], c[1], -direction, float((c[1] - origin) @ direction))
        hit = cast_bodies(origin, direction, self.bodies)
        if (self.has_ground or self.flags["grid"]) and direction[2] < -1e-6 and origin[2] > 0:
            t = -origin[2] / direction[2]
            if hit is None or t < hit.distance:
                return Hit(None, None, origin + direction * t, np.array([0.0, 0.0, 1.0]), float(t), True)
        return hit

    def grab_image(self) -> QImage:
        self.finish_animation()
        return self.grabFramebuffer()

    # -- direct limit editing ---------------------------------------------------------
    def _limit_hit(self, x: float, y: float, tolerance: float = 9.0):
        if self.tool is Tool.PICK or not (self.flags["constraints"] and self.flags["limits"]):
            return None
        self._refresh_glyphs()
        return self.constraint_layer.pick_limit(self.camera, x, y, tolerance)

    @staticmethod
    def _ray_axis_coord(o, d, origin, axis):
        """Coordinate along an axis closest to a pixel ray, or None if nearly parallel."""
        b = float(d @ axis)
        denom = 1.0 - b * b
        if denom < 1e-4:
            return None
        w0 = origin - o
        dd = float(axis @ w0)
        e = float(d @ w0)
        t = (b * e - dd) / denom
        ray_t = (e - b * dd) / denom
        if ray_t <= 0:
            return None
        return t

    def _begin_limit_drag(self, mods=Mods.NoModifier) -> None:
        press = self._press
        if not press or not self.scene:
            return
        h = press["handle"]
        c = self.scene.constraints.get(h["cid"])
        if c is None or not c.enabled:
            press["mode"] = "dead"
            return
        kind, axis = h["kind"], h["axis"]
        key = self.constraint_layer.handle_key(h)
        d = dict(cid=h["cid"], axis=axis, kind=kind, which=h.get("which"), key=key,
                 press_at=press["at"], snap=False, init_lo=c.lower, init_hi=c.upper)
        o, direction = self.camera.ray(*press["at"])
        if kind in ("angular_end", "arc"):
            if axis == 1:
                d["init_lo"], d["init_hi"] = c.lower2, c.upper2
            d.update(origin=h["origin"], u=h["u"], v=h["v"], normal=h["normal"],
                     radius=h["radius"], acc=0.0)
            denom = abs(float(direction @ h["normal"]))
            d["use_plane"] = denom > 0.10
            if d["use_plane"]:
                t = float((h["origin"] - o) @ h["normal"] / (direction @ h["normal"]))
                q = o + direction * t - h["origin"]
                d["last_ang"] = float(np.arctan2(q @ h["v"], q @ h["u"]))
            else:
                a = h.get("angle", (d["init_lo"] + d["init_hi"]) / 2)
                tangent = h["radius"] * (-np.sin(a) * h["u"] + np.cos(a) * h["v"])
                p0, _ = self.camera.project(h["world"])
                p1, _ = self.camera.project(h["world"] + tangent * 1e-3)
                d["tangent_px"] = (p1 - p0) / 1e-3
        elif kind in ("slider_end", "rail"):
            d.update(origin=h["origin"], axis_vec=h["axis_vec"])
            ax = h["axis_vec"]
            d["use_rayline"] = abs(float(direction @ ax)) < 0.97
            if d["use_rayline"]:
                t0 = self._ray_axis_coord(o, direction, h["origin"], ax)
                if t0 is None:
                    d["use_rayline"] = False
                else:
                    d["t0"] = t0
            if not d["use_rayline"]:
                p0, _ = self.camera.project(h["origin"])
                p1, _ = self.camera.project(h["origin"] + ax * 1e-3)
                apx = (p1 - p0) / 1e-3
                if float(apx @ apx) < 1e-6:
                    wpp = float(self.camera.world_per_pixel(h["origin"][None])[0])
                    apx = np.array([0.0, 1.0 / max(wpp, 1e-9)])
                d["axis_px"] = apx
        elif kind == "ball":
            ax = h["axis_vec"]
            d.update(origin=h["origin"], axis_vec=ax, radial=h["radial"], init_upper=c.upper)
            n = np.cross(ax, h["radial"])
            nn = np.linalg.norm(n)
            n = n / nn if nn > 1e-9 else self.camera.forward.copy()
            d["normal"] = n
            denom = abs(float(direction @ n))
            d["use_plane"] = denom > 0.10
            if d["use_plane"]:
                t = float((h["origin"] - o) @ n / (direction @ n))
                q = o + direction * t - h["origin"]
                qn = np.linalg.norm(q)
                vec = q / qn if qn > 1e-9 else ax
                d["ang0"] = float(np.arccos(np.clip(vec @ ax, -1.0, 1.0)))
            else:
                hh = float(np.clip(c.upper, 0.0, np.pi))
                # derivative of the rim knob with respect to the cone angle
                tangent = (h["radial"] * np.cos(hh) - ax * np.sin(hh)) * h["scale"]
                p0, _ = self.camera.project(h["world"])
                p1, _ = self.camera.project(h["world"] + tangent * 1e-3)
                d["tangent_px"] = (p1 - p0) / 1e-3
        press["mode"] = "limit"
        press["limit"] = d
        self._limit_drag = d
        self._limit_snap = bool(mods & Mods.ShiftModifier)
        self.limits_drag_started.emit(d["cid"])

    def _limit_delta(self, d, x, y):
        press_at = np.array(d["press_at"], float)
        move = np.array([x, y], float) - press_at
        if d["kind"] in ("angular_end", "arc", "ball"):
            if d["use_plane"]:
                o, direction = self.camera.ray(x, y)
                n = d["normal"]
                denom = float(direction @ n)
                if abs(denom) < 1e-7:
                    return None
                t = float((d["origin"] - o) @ n / denom)
                q = o + direction * t - d["origin"]
                if d["kind"] == "ball":
                    qn = np.linalg.norm(q)
                    vec = q / qn if qn > 1e-9 else d["axis_vec"]
                    ang = float(np.arccos(np.clip(vec @ d["axis_vec"], -1.0, 1.0)))
                    return ang - d["ang0"]
                ang = float(np.arctan2(q @ d["v"], q @ d["u"]))
                diff = (ang - d["last_ang"] + np.pi) % (2 * np.pi) - np.pi
                d["last_ang"] = ang
                d["acc"] += diff
                return d["acc"]
            tp = d["tangent_px"]
            return float(move @ tp / max(float(tp @ tp), 1e-12))
        if d["kind"] in ("slider_end", "rail"):
            if d["use_rayline"]:
                o, direction = self.camera.ray(x, y)
                t = self._ray_axis_coord(o, direction, d["origin"], d["axis_vec"])
                if t is not None:
                    return t - d["t0"]
                apx = np.array([0.0, 1.0])
            else:
                apx = d["axis_px"]
            return float(move @ apx / max(float(apx @ apx), 1e-12))
        return 0.0

    def _apply_limit_edit(self, cid: str, lower: float, upper: float, second: bool) -> None:
        """Signal-first limit edit: Session owns mutation and undo; fall back for standalone viewports."""
        exact = (float(lower), float(upper))
        self.limits_edited.emit(cid, exact[0], exact[1], bool(second))
        c = self.scene.constraints.get(cid) if self.scene else None
        if c is None:
            return
        n = "2" if second else ""
        current = (float(getattr(c, "lower" + n)), float(getattr(c, "upper" + n)))
        if current != exact:
            setattr(c, "lower" + n, exact[0])
            setattr(c, "upper" + n, exact[1])
            self.refresh_limits(cid)

    def _drag_limit(self, x, y, mods) -> None:
        press = self._press
        d = press.get("limit") if press else None
        if not d or not self.scene:
            return
        c = self.scene.constraints.get(d["cid"])
        if c is None or not c.enabled:
            press["mode"] = "dead"
            self._end_limit_drag(False)
            return
        delta = self._limit_delta(d, x, y)
        if delta is None:
            return
        d["snap"] = bool(mods & Mods.ShiftModifier)
        self._limit_snap = d["snap"]
        second = d["axis"] == 1
        kind = d["kind"]
        if kind in ("angular_end", "arc"):
            lo, hi = d["init_lo"], d["init_hi"]
            if kind == "arc":
                delta = float(np.clip(delta, -2 * np.pi - lo, 2 * np.pi - hi))
                if d["snap"]:
                    step = self.snap[1] if self.snap else np.radians(15.0)
                    delta = round(delta / step) * step
                    delta = float(np.clip(delta, -2 * np.pi - lo, 2 * np.pi - hi))
                lo, hi = lo + delta, hi + delta
            else:
                if d["which"] == "lo":
                    val = d["init_lo"] + delta
                else:
                    val = d["init_hi"] + delta
                if d["snap"]:
                    step = self.snap[1] if self.snap else np.radians(15.0)
                    val = round(val / step) * step
                val = float(np.clip(val, -2 * np.pi, 2 * np.pi))
                if d["which"] == "lo":
                    lo = min(val, d["init_hi"])
                    hi = d["init_hi"]
                else:
                    hi = max(val, d["init_lo"])
                    lo = d["init_lo"]
            emit_lo, emit_hi = float(lo), float(hi)
        elif kind in ("slider_end", "rail"):
            lo, hi = d["init_lo"], d["init_hi"]
            if kind == "rail":
                if d["snap"]:
                    step = self.snap[0] if self.snap else 0.001
                    delta = round(delta / step) * step
                lo, hi = lo + delta, hi + delta
            else:
                val = (d["init_lo"] if d["which"] == "lo" else d["init_hi"]) + delta
                if d["snap"]:
                    step = self.snap[0] if self.snap else 0.001
                    val = round(val / step) * step
                if d["which"] == "lo":
                    lo, hi = min(val, d["init_hi"]), d["init_hi"]
                else:
                    lo, hi = d["init_lo"], max(val, d["init_lo"])
            emit_lo, emit_hi = float(lo), float(hi)
        elif kind == "ball":
            val = d["init_upper"] + delta
            if d["snap"]:
                step = self.snap[1] if self.snap else np.radians(15.0)
                val = round(val / step) * step
            hi = float(np.clip(val, 0.0, np.pi))
            emit_lo, emit_hi = float(c.lower), hi
        else:
            return
        self._apply_limit_edit(d["cid"], emit_lo, emit_hi, bool(second))

    def _end_limit_drag(self, committed: bool = True) -> None:
        d = self._limit_drag
        if d is None:
            return
        if not committed and self.scene:
            c = self.scene.constraints.get(d["cid"])
            if c is not None:
                if d["axis"] == 1 and d["kind"] in ("angular_end", "arc"):
                    self._apply_limit_edit(d["cid"], d["init_lo"], d["init_hi"], True)
                elif d["kind"] == "ball":
                    self._apply_limit_edit(d["cid"], float(c.lower), d["init_upper"], False)
                else:
                    self._apply_limit_edit(d["cid"], d["init_lo"], d["init_hi"], False)
        self._limit_drag = None
        self._limit_snap = False
        self.limits_drag_finished.emit(bool(committed))
        self.update()

    # -- derived state --------------------------------------------------------------------------
    def _poses_changed(self) -> None:
        if self.renderer:
            self.renderer.shadow_dirty = True
        self.update()

    def _restyle(self) -> None:
        """Selection, hover or display options changed."""
        if self.renderer:
            self.renderer.shadow_dirty = True
        self._glyphs_stale = True
        self._flag_bodies()

    def _flag_bodies(self) -> None:
        self.bodies.flag(self.hovered_body, self._selected_bodies)
        self.update()

    def _refresh_glyphs(self) -> None:
        if self._glyphs_stale:
            self._glyphs_stale = False
            b, shown = self.bodies, []
            joints = list(self.scene.constraints.values()) if self.scene else []
            declutter = not self.flags["all_joints"] and sum(c.enabled for c in joints) > DENSE_JOINTS
            for c in joints:
                ends = [x for x in (c.body_a, c.body_b) if x is not None]
                if declutter and c.id not in self._selected_constraints and self._selected_bodies.isdisjoint(ends):
                    continue
                if all(x in b.index for x in ends) and (not ends or any(b.visible[b.index[x]] for x in ends)):
                    shown.append(c)
            draft = self._draft
            drafts = ()
            if draft and all(x is None or x in b.index for x in (draft.body_a, draft.body_b)):
                import copy
                draft = copy.copy(draft)
                draft.id = DRAFT
                shown.append(draft)
                drafts = (DRAFT,)
            self.constraint_layer.build(shown, b, self._selected_constraints, self.theme, self.flags["limits"], drafts)
        self.constraint_layer.place(self.camera, self.bodies, self._values, self.hovered_constraint)

    def annotation_batches(self):
        """(name, Batch) in drawing order. Called by the renderer."""
        cam = self.camera
        if self.flags["grid"]:
            yield "origin", self.aids.place_origin(cam)
        if self.flags["axes"]:
            yield "axes", self.aids.place_axes(cam, self.bodies)
        if self.flags["constraints"]:
            yield "constraints", self.constraint_layer.batch
        if self.flags["collision_shapes"]:
            yield "collision_shapes", self.collision_layer.place(self.scene, self.bodies)
        if (self.flags["contacts"] or self.flags["forces"]) and self._contacts:
            yield "contacts", self.aids.place_contacts(cam, self._contacts, self.flags["contacts"], self.flags["forces"])
        if not self.inspection_layer.batch.empty:
            yield "inspection", self.inspection_layer.place(cam)
        if self._drag_line is not None:
            yield "drag", self.aids.place_drag(cam, self._drag_line)
        if self._reticle is not None:
            yield "reticle", self.aids.place_reticle(cam, self._reticle)

    def _gizmo_shown(self) -> bool:
        return self.gizmo.frame is not None and bool(self.gizmo.handles) and not self._physics_drag

    def gizmo_batch(self) -> Batch | None:
        return self.gizmo.place(self.camera) if self._gizmo_shown() else None

    def occluder_batch(self) -> Batch:
        p, _, s = self.gizmo._placement(self.camera)
        self._occluder.place(0, np.eye(3) * s, p, hidden=1.0)
        return self._occluder

    # -- Qt GL callbacks ----------------------------------------------------------------------------
    def initializeGL(self) -> None:
        from .renderer import Renderer
        self.renderer = Renderer()
        self.context().aboutToBeDestroyed.connect(self._release_gl, Qt.ConnectionType.DirectConnection)

    def _release_gl(self) -> None:
        if self.renderer:
            self.makeCurrent()
            self.renderer.release()
            self.renderer = None
            self.doneCurrent()

    def resizeGL(self, w: int, h: int) -> None:
        self.camera.resize(self.width(), self.height())

    def paintGL(self) -> None:
        t0 = time.perf_counter()
        if self.renderer is None:
            return
        if (self.camera.width, self.camera.height) != (self.width(), self.height()):
            self.camera.resize(self.width(), self.height())
        self._fit_depth()
        self._refresh_glyphs()
        dpr = self.devicePixelRatioF()
        w, h = max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
        self.renderer.draw(self, w, h, dpr)
        device = QOpenGLPaintDevice(QSize(w, h))
        device.setDevicePixelRatio(dpr)
        painter = QPainter(device)
        kit = overlays.Painter(painter, self.theme, self.font())
        taken: list = []
        overlays.draw_constraint_labels(kit, self, taken)
        if self.flags["labels"]:
            overlays.draw_body_labels(kit, self, taken)
        overlays.draw_inspection_label(kit, self, taken)
        overlays.draw_limit_handles(kit, self)
        overlays.draw_gizmo(kit, self)
        self.cube.draw(kit, self.camera, dpr)
        painter.end()
        self.renderer.present(self.defaultFramebufferObject())
        self.last_frame_ms = (time.perf_counter() - t0) * 1000

    # -- hovering ----------------------------------------------------------------------------------
    def _set_hover(self, body=None, constraint=None) -> None:
        if (body, constraint) != (self.hovered_body, self.hovered_constraint):
            self.hovered_body, self.hovered_constraint = body, constraint
            self._flag_bodies()

    def _rehover(self) -> None:
        """Update highlights for the current mouse position."""
        x, y = self.mouse
        self.update()
        if x < 0 or self._press:
            return
        self.cube.hover = self.cube.hit(self.camera, x, y)
        self.gizmo.hover = None
        self._reticle = None
        if self.cube.hover:
            return self._set_hover()
        if self._gizmo_shown():
            self._fit_depth()
            self.gizmo.hover = self.gizmo.hit(self.camera, x, y)
            if self.gizmo.hover:
                return self._set_hover()
        lh = self._limit_hit(x, y)
        old_hover = self._limit_hover
        self._limit_hover = self.constraint_layer.handle_key(lh) if lh else None
        if self._limit_hover != old_hover:
            if lh:
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self._tool_cursor()
        if lh:
            self._set_hover(None, lh["cid"])
            return
        hit = self.pick(QPointF(x, y), constraints=self.tool is not Tool.PICK)
        if self.tool is Tool.PICK:
            self._reticle = hit
        self._set_hover(hit.body if hit else None, hit.constraint if hit else None)

    def leaveEvent(self, event) -> None:
        self.mouse = (-1.0, -1.0)
        self.cube.hover = self.gizmo.hover = self._reticle = None
        self._limit_hover = None
        self._set_hover()
        self.update()
        super().leaveEvent(event)

    # -- mouse ----------------------------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self._press:                         # a second button never interrupts a drag
            return event.accept()
        p, button, mods = event.position(), event.button(), event.modifiers()
        x, y = self.mouse = (p.x(), p.y())
        press = self._press = dict(button=button, at=(x, y), last=(x, y), mode="click", moved=False,
                                   additive=bool(mods & (Mods.ControlModifier | Mods.ShiftModifier)))
        self._fit_depth()
        if button in (Btn.MiddleButton, Btn.RightButton) or (button == Btn.LeftButton and mods & Mods.AltModifier):
            press["mode"] = "navigate"
        elif button != Btn.LeftButton:
            self._press = None
            return event.ignore()
        elif self.cube.hit(self.camera, x, y):
            press["mode"], press["cube"] = "cube", self.cube.hit(self.camera, x, y)
        elif self.tool is Tool.PICK:
            press["mode"] = "pick"
        else:
            handle = self.gizmo.hit(self.camera, x, y) if self._gizmo_shown() else None
            if handle:
                press["mode"], press["handle"] = "gizmo?", handle
            elif (lh := self._limit_hit(x, y)) is not None:
                press["mode"], press["handle"] = "limit?", lh
            elif self._physics_drag:
                hit = self.pick(p, constraints=False)
                if hit and hit.body and self.bodies.dynamic[self.bodies.index[hit.body]]:
                    i = self.bodies.index[hit.body]
                    press.update(mode="physics?", body=hit.body,
                                 local=self.bodies.rotations[i].T @ (hit.point - self.bodies.positions[i]))
                    self._hold.start()
        event.accept()

    def _begin_physics_drag(self) -> None:
        press = self._press
        if not press or press["mode"] != "physics?":
            return
        self._hold.stop()
        i = self.bodies.index.get(press["body"])
        if i is None:
            press["mode"] = "dead"
            return
        # The body may have moved since the press; keep hold of the same material point
        press["point"] = self.bodies.rotations[i] @ press["local"] + self.bodies.positions[i]
        press["normal"] = self.camera.forward.copy()
        press["mode"] = "physics"
        self._set_hover()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.drag_started.emit(press["body"], press["point"].copy())

    def mouseMoveEvent(self, event) -> None:
        p = event.position()
        x, y = self.mouse = (p.x(), p.y())
        press = self._press
        if not press:
            self._rehover()
            return event.accept()
        if not press["moved"] and math.dist((x, y), press["at"]) >= DRAG_PX:
            press["moved"] = True
        mode, mods = press["mode"], event.modifiers()
        if mode == "navigate" and press["moved"]:
            dx, dy = x - press["last"][0], y - press["last"][1]
            self._stop_flight()
            if mods & Mods.ShiftModifier:
                self.camera.pan(dx, dy)
            else:
                self._restore_perspective()
                self.camera.orbit(dx, dy)
            self._reticle = None
            self.update()
        elif mode in ("gizmo?", "gizmo") and press["moved"]:
            self._drag_gizmo(x, y, mods)
        elif mode in ("limit?", "limit") and press["moved"]:
            if mode == "limit?":
                self._begin_limit_drag(mods)
            if self._press and self._press["mode"] == "limit":
                self._drag_limit(x, y, mods)
        elif mode in ("physics?", "physics") and (press["moved"] or mode == "physics"):
            if mode == "physics?":
                self._begin_physics_drag()
            if self._press and press["mode"] == "physics":
                at = self.camera.on_plane(x, y, press["point"], press["normal"])
                if at is not None:
                    self.drag_moved.emit(at)
        press["last"] = (x, y)
        event.accept()

    def _drag_gizmo(self, x, y, mods) -> None:
        press, g = self._press, self.gizmo
        if press["mode"] == "gizmo?":
            press["mode"] = "gizmo"
            self._pending_frame = None
            g.begin(self.camera, press["handle"], *press["at"])
            self.gizmo_started.emit()
            if not g.active:
                return
        shift = bool(mods & Mods.ShiftModifier)
        self.gizmo_snapping = shift != (self.snap is not None)
        snap = (self.snap or g.default_snap(self.camera)) if self.gizmo_snapping else None
        delta = g.drag(self.camera, x, y, snap)
        self.gizmo_moving = True
        self.update()
        self.gizmo_changed.emit(delta)

    def _end_gizmo(self, committed: bool) -> None:
        self.gizmo.end(committed)
        self.gizmo_moving = False
        if committed and self._pending_frame:
            self.gizmo.frame = self._pending_frame[0]
        self._pending_frame = None
        self.update()
        self.gizmo_finished.emit(committed)

    def mouseReleaseEvent(self, event) -> None:
        press = self._press
        if not press or event.button() != press["button"]:
            return event.accept()
        p = event.position()
        self.mouse = (p.x(), p.y())
        self._hold.stop()
        mode, still = press["mode"], not press["moved"] and math.dist(self.mouse, press["at"]) < DRAG_PX
        self._press = None
        if mode == "limit":
            self._end_limit_drag(True)
        elif mode == "limit?" and still:
            hit = self.pick(p)
            if hit and hit.constraint:
                self.constraint_clicked.emit(hit.constraint, press["additive"])
        elif mode == "gizmo":
            self._end_gizmo(True)
        elif mode == "physics":
            self._tool_cursor()
            self.drag_finished.emit()
        elif mode == "cube" and still:
            hit = press["cube"]
            if isinstance(hit, str):
                self.view(hit.lower())
            else:
                self._restore_perspective()
                self.look_from(*self.cube.direction(hit))
        elif mode == "navigate" and still and press["button"] == Btn.RightButton:
            self.context_hit = hit = self.pick(p)
            if not (hit and hit.constraint):
                self.context_requested.emit(hit.body if hit else None, event.globalPosition().toPoint())
        elif mode == "pick" and still:
            hit = self.pick(p, constraints=False)
            if hit:
                self.surface_picked.emit(hit.body, hit.point.copy(), hit.normal.copy())
        elif mode in ("click", "physics?") and still:
            hit = self.pick(p)
            if hit and hit.constraint:
                self.constraint_clicked.emit(hit.constraint, press["additive"])
            else:
                self.body_clicked.emit(hit.body if hit else None, press["additive"])
        self._rehover()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Btn.LeftButton:
            p = event.position()
            hit = self.pick(p)
            if hit and hit.constraint:
                self._press = None
                self.constraint_activated.emit(hit.constraint)
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def _tool_cursor(self) -> None:
        self.setCursor(Qt.CursorShape.CrossCursor if self.tool is Tool.PICK else Qt.CursorShape.ArrowCursor)

    def cancel_interaction(self) -> bool:
        """Abort a gizmo, limit or physics drag in progress (Esc does this). True if there was one."""
        press = self._press
        if not press or press["mode"] not in ("gizmo?", "gizmo", "limit?", "limit", "physics?", "physics"):
            return False
        mode, press["mode"] = press["mode"], "dead"     # swallow the rest of this press
        self._hold.stop()
        if mode == "gizmo":
            self._end_gizmo(False)
        elif mode == "limit":
            self._end_limit_drag(False)
        elif mode == "physics":
            self._tool_cursor()
            self.drag_finished.emit()
        return True

    def wheelEvent(self, event) -> None:
        p, pixel, angle = event.position(), event.pixelDelta(), event.angleDelta()
        if self._press and self._press["mode"] != "navigate":
            return event.accept()
        self._stop_flight()
        if event.modifiers() & Mods.ShiftModifier and not pixel.isNull():       # trackpad pan
            self.camera.pan(pixel.x(), pixel.y())
        else:
            dy = pixel.y() * 1.6 if not pixel.isNull() else (angle.y() or angle.x())
            self._zoom(0.86 ** (dy / 120), p)
        event.accept()

    def _zoom(self, factor, p) -> None:
        hit = self.pick(p, constraints=False)
        near = hit and hit.distance < 6 * self.camera.distance
        anchor = hit.point if near else self.camera.on_plane(p.x(), p.y(), self.camera.target)
        self.camera.zoom(factor, anchor)
        self._fit_depth()
        self.update()

    # -- other events ------------------------------------------------------------------------------------
    def event(self, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape and self._press:
            event.accept()          # Esc must reach keyPressEvent even if the app uses it as a shortcut
            return True
        if kind == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self._stop_flight()
            self._zoom(1 / max(1 + event.value(), 0.2), event.position())
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self.cancel_interaction():
            return event.accept()
        super().keyPressEvent(event)

    def hideEvent(self, event) -> None:
        self.cancel_interaction()
        self._press = None
        if self._limit_drag is not None:
            self._end_limit_drag(False)
        self._limit_hover = None
        super().hideEvent(event)

    def dragEnterEvent(self, event) -> None:
        if any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event) -> None:
        files = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if files:
            event.acceptProposedAction()
            self.files_dropped.emit(files)
