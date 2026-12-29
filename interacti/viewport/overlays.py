"""2D overlays painted with QPainter over the finished GL frame."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform

from .theme import AXES, HIGHLIGHT, LIMIT

UNITS = {"mm": (1000.0, 2), "cm": (100.0, 3), "m": (1.0, 4), "in": (1 / 0.0254, 3)}


def color(c, alpha=1.0) -> QColor:
    return QColor.fromRgbF(*(float(min(max(x, 0), 1)) for x in c[:3]), float(alpha))


def length_text(metres: float, unit: str, signed=False) -> str:
    k, digits = UNITS.get(unit, UNITS["mm"])
    x = metres * k
    if abs(x) < 0.5 * 10 ** -digits:
        x = 0.0
    return f"{x:{'+' if signed else ''}.{digits}f} {unit}"


def degrees_text(radians: float) -> str:
    return f"{math.degrees(radians) + 0.0:.1f}°".replace("-0.0°", "0.0°") if abs(radians) < 0.001 else f"{math.degrees(radians):.1f}°"


def value_text(c, value: float, value2: float, unit: str) -> str:
    if c.type == "fixed":
        return ""
    if c.type in ("hinge", "ball"):
        return degrees_text(value)
    if c.type == "universal":
        return f"{degrees_text(value)} / {degrees_text(value2)}"
    return length_text(value, unit)


class Painter:
    """QPainter with the few text styles used here."""

    def __init__(self, painter: QPainter, theme, font: QFont):
        self.p, self.theme = painter, theme
        self.font = QFont(font)
        self.font.setPixelSize(12)
        self.bold = QFont(self.font)
        self.bold.setWeight(QFont.Weight.DemiBold)
        self.small = QFont(self.font)
        self.small.setPixelSize(11)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)

    def pill(self, x, y, parts, *, accent=None, bounds=None, taken=None, force=True):
        """A rounded label whose left edge is at x, centred on y. parts = [(text, colour, bold)]."""
        parts = [q for q in parts if q[0]]
        widths = [QFontMetricsF(self.bold if b else self.font).horizontalAdvance(t) for t, _, b in parts]
        w = sum(widths) + 7 * (len(parts) - 1) + 16 + (11 if accent else 0)
        r = QRectF(x, y - 11, w, 22)
        if bounds:
            r.moveLeft(min(max(r.left(), 6), bounds[0] - w - 6))
            r.moveTop(min(max(r.top(), 6), bounds[1] - 28))
        if taken is not None:
            for _ in range(6):
                clash = next((t for t in taken if t.intersects(r)), None)
                if clash is None:
                    break
                if not force:
                    return None
                r.moveTop(clash.bottom() + 3)
            taken.append(r)
        self.p.setPen(QPen(color(self.theme.border), 1))
        self.p.setBrush(color(self.theme.panel, self.theme.panel_alpha))
        self.p.drawRoundedRect(r, 6, 6)
        at = r.left() + 8
        if accent:
            self.p.setPen(Qt.PenStyle.NoPen)
            self.p.setBrush(color(accent))
            self.p.drawEllipse(QPointF(at + 3, r.center().y()), 3.2, 3.2)
            at += 11
        for (text, c, b), tw in zip(parts, widths):
            self.p.setFont(self.bold if b else self.font)
            self.p.setPen(color(c))
            self.p.drawText(QRectF(at, r.top(), tw + 2, r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
            at += tw + 7
        return r

    def caption(self, x, y, text, c):
        """Small text with a soft plate, centred on (x, y)."""
        self.p.setFont(self.small)
        w = QFontMetricsF(self.small).horizontalAdvance(text) + 8
        r = QRectF(x - w / 2, y - 8, w, 16)
        self.p.setPen(Qt.PenStyle.NoPen)
        self.p.setBrush(color(self.theme.panel, 0.72))
        self.p.drawRoundedRect(r, 4, 4)
        self.p.setPen(color(c))
        self.p.drawText(r, Qt.AlignmentFlag.AlignCenter, text)


class ViewCube:
    """Clickable orientation cube in the top right corner."""
    HALF, MARGIN = 26.0, 66.0
    FACES = {"FRONT": (0, -1, 0), "BACK": (0, 1, 0), "RIGHT": (1, 0, 0), "LEFT": (-1, 0, 0), "TOP": (0, 0, 1), "BOTTOM": (0, 0, -1)}

    def __init__(self):
        self.hover = None       # face name or corner (sx, sy, sz)
        self._key = self._image = None

    def center(self, camera):
        return np.array([camera.width - self.MARGIN, self.MARGIN])

    def _flat(self, camera, p):
        p = np.asarray(p, float) * self.HALF
        return self.center(camera) + np.column_stack([p @ camera.right, -(p @ camera.up)])

    def _face(self, name):
        """Corners in reading order: top left, top right, bottom right, bottom left."""
        n = np.array(self.FACES[name], float)
        if n[2]:
            u, v = np.array([1.0, 0, 0]), np.array([0, n[2], 0])
        else:
            u, v = np.array([-n[1], n[0], 0]), np.array([0, 0, 1.0])
        return n, [n - u + v, n + u + v, n + u - v, n - u - v]

    def contains(self, camera, x, y) -> bool:
        return bool(np.linalg.norm(self.center(camera) - (x, y)) < self.HALF * 1.85)

    def hit(self, camera, x, y):
        if not self.contains(camera, x, y):
            return None
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    k = np.array([sx, sy, sz], float)
                    visible = max(k[i] * camera.back[i] for i in range(3)) > 0.02
                    if visible and k @ camera.back > 0 and np.linalg.norm(self._flat(camera, [k])[0] - (x, y)) < 7:
                        return sx, sy, sz
        for name in self.FACES:
            n, q = self._face(name)
            if n @ camera.back > 0.02 and QPolygonF([QPointF(*a) for a in self._flat(camera, q)]).containsPoint(
                    QPointF(x, y), Qt.FillRule.OddEvenFill):
                return name
        return None

    @staticmethod
    def direction(hit):
        """(yaw, pitch) in radians for a face or corner."""
        if isinstance(hit, tuple):
            return math.atan2(hit[1], hit[0]), math.atan2(hit[2], math.sqrt(2))
        from .camera import VIEWS
        return tuple(math.radians(a) for a in VIEWS[hit.lower()])

    def draw(self, kit: Painter, camera, dpr: float):
        """Blit the cube; it is drawn in software (smoother than GL paths) and only when it changes."""
        key = (camera.yaw, camera.pitch, self.hover, kit.theme.name, dpr)
        size = self.MARGIN * 2
        corner = self.center(camera) - self.MARGIN
        if key != self._key:
            self._key = key
            self._image = QImage(round(size * dpr), round(size * dpr), QImage.Format.Format_ARGB32_Premultiplied)
            self._image.setDevicePixelRatio(dpr)
            self._image.fill(0)
            q = QPainter(self._image)
            soft = Painter(q, kit.theme, kit.font)
            q.translate(*-corner)
            self._paint(soft, camera)
            q.end()
        kit.p.drawImage(QPointF(*corner), self._image)

    def _paint(self, kit: Painter, camera):
        p, theme = kit.p, kit.theme
        ends = []
        origin = np.array([-1.0, -1, -1]) * 1.12
        for i in range(3):
            tip = origin.copy()
            tip[i] = 1.62
            ends.append((float((tip - origin) @ camera.back), i, tip))
        flat0 = self._flat(camera, [origin])[0]

        def axis(i, tip):
            q = self._flat(camera, [tip])[0]
            p.setPen(QPen(color(AXES[i]), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(QPointF(*flat0), QPointF(*q))
            out = q - flat0
            n = np.linalg.norm(out)
            if n > 12:
                p.setFont(kit.bold)
                at = q + out / n * 8
                p.drawText(QRectF(at[0] - 9, at[1] - 9, 18, 18), Qt.AlignmentFlag.AlignCenter, "XYZ"[i])
        for depth, i, tip in ends:
            axis(i, tip)
        font = QFont(kit.bold)
        font.setPixelSize(40)       # outlines, so scaled down text stays smooth
        for name in self.FACES:
            n, q = self._face(name)
            facing = float(n @ camera.back)
            if facing <= 0.02:
                continue
            poly = QPolygonF([QPointF(*a) for a in self._flat(camera, q)])
            tone = np.array(theme.cube) * (0.72 + 0.28 * facing)
            if self.hover == name:
                tone = np.array(theme.select) * 0.75 + tone * 0.25
            p.setPen(QPen(color(theme.border), 1))
            p.setBrush(color(tone, 0.96))
            p.drawPolygon(poly)
            if facing > 0.22:
                t = QTransform.quadToQuad(QPolygonF([QPointF(0, 0), QPointF(100, 0), QPointF(100, 100), QPointF(0, 100)]), poly)
                if t is not None:
                    path = QPainterPath()
                    path.addText(0, 0, font, name)
                    r, k = path.boundingRect(), 0.60
                    place = QTransform().translate(50, 50).scale(k, k).translate(-r.center().x(), -r.center().y())
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(color(theme.text, min(1, facing * 2)))
                    p.drawPath(t.map(place.map(path)))
        if isinstance(self.hover, tuple):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color(theme.select))
            p.drawEllipse(QPointF(*self._flat(camera, [self.hover])[0]), 6, 6)


def draw_constraint_labels(kit, vp, taken):
    layer, cam, unit = vp.constraint_layer, vp.camera, vp.length_unit
    if not vp.flags["constraints"]:
        return
    for i, xy, text in layer.captions_px(cam):
        kit.caption(*xy, text, kit.theme.types[layer.items[i].type])
    for i, c in enumerate(layer.items):
        hovered = c.id == vp.hovered_constraint
        if not (layer.selected[i] or hovered):
            continue
        at = layer.origin[i] if c.type not in ("spring", "distance") else (layer.origin[i] + layer.end[i]) / 2
        xy, w = cam.project(at)
        if w <= 0:
            continue
        # The label sits beside the glyph's silhouette, joined to it by a thin leader
        reach = layer.scale[i] / float(cam.world_per_pixel(at[None])[0])
        gap = 14 if c.type in ("spring", "distance") else reach * (1.45 if c.type != "fixed" else 0.62) + 10
        x, y = xy[0] + gap, xy[1] - (reach * 0.5 if layer.selected[i] and c.type != "fixed" else 0)
        value = value_text(c, layer.values[i], layer.values2[i], unit)
        bad = layer.violated[i] or layer.at_limit[i]
        r = kit.pill(x, y, [(c.name, kit.theme.text, True), (value, LIMIT if bad else kit.theme.types[c.type], True),
                            ("" if c.enabled else "off", kit.theme.muted, False)],
                     accent=kit.theme.types[c.type], bounds=(cam.width, cam.height), taken=taken)
        if layer.selected[i] and r.left() > xy[0] + 12:
            kit.p.setPen(QPen(color(kit.theme.types[c.type], 0.55), 1))
            kit.p.drawLine(QPointF(xy[0] + 6, xy[1]), QPointF(r.left(), r.center().y()))


def draw_body_labels(kit, vp, taken):
    b, cam = vp.bodies, vp.camera
    if not len(b):
        return
    px, w = cam.project_many(b.centers)
    order = np.argsort((b.centers - cam.eye) @ cam.forward)
    for i in order:
        if b.visible[i] and w[i] > 0 and -50 < px[i, 0] < cam.width + 50 and -20 < px[i, 1] < cam.height + 20:
            wide = QFontMetricsF(kit.font).horizontalAdvance(b.names[i]) + 16
            kit.pill(px[i, 0] - wide / 2, px[i, 1], [(b.names[i], kit.theme.text, False)], taken=taken, force=False)


def draw_inspection_label(kit, vp, taken):
    """The clearance beside the middle of its line."""
    layer, cam = vp.inspection_layer, vp.camera
    if layer.points is None or not layer.text:
        return
    xy, w = cam.project(layer.points.mean(axis=0))
    if w > 0:
        kit.pill(xy[0] + 12, xy[1] - 16, [(layer.text, kit.theme.text, True)], accent=layer.color,
                 bounds=(cam.width, cam.height), taken=taken)


def draw_limit_handles(kit, vp):
    """Knobs and hover rings for direct editing of selected joint limits."""
    if not (vp.flags["constraints"] and vp.flags["limits"]):
        return
    layer, cam, p = vp.constraint_layer, vp.camera, kit.p
    handles = layer.handles
    if not handles:
        return
    hov = vp._limit_hover
    active = vp._limit_drag.get("key") if vp._limit_drag else None

    def key_of(h):
        return layer.handle_key(h)

    # Highlight a hovered/active arc, rail or cone rim.
    for h in handles:
        if h["kind"] not in ("arc", "rail", "ball") or h.get("points") is None:
            continue
        if key_of(h) not in (hov, active):
            continue
        px, w = cam.project_many(h["points"])
        p.setPen(QPen(color(HIGHLIGHT, 0.95), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(len(px) - 1):
            if w[i] > 0 and w[i + 1] > 0:
                p.drawLine(QPointF(*px[i]), QPointF(*px[i + 1]))

    # Knobs: screen-constant circles over the projected real endpoints.
    for h in handles:
        if h["kind"] not in ("angular_end", "slider_end", "ball"):
            continue
        px, w = cam.project(h["world"])
        if w <= 0:
            continue
        k = key_of(h)
        c = vp.scene.constraints.get(h["cid"]) if vp.scene else None
        base = kit.theme.types.get(c.type, HIGHLIGHT) if c else HIGHLIGHT
        hot = k in (hov, active)
        r = 8.0 if hot else 6.4
        p.setPen(QPen(color(kit.theme.panel, 0.98), 2.2))
        p.setBrush(color(HIGHLIGHT if hot else base, 1.0))
        p.drawEllipse(QPointF(*px), r, r)
        p.setPen(QPen(color((1.0, 1.0, 1.0), 0.9), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(*px), r - 2.2, r - 2.2)

    d = vp._limit_drag
    if d and vp.scene and d["cid"] in vp.scene.constraints:
        c = vp.scene.constraints[d["cid"]]
        second = d["axis"] == 1
        if d["kind"] in ("angular_end", "arc"):
            lo = c.lower2 if second else c.lower
            hi = c.upper2 if second else c.upper
            parts = [("Axis 2" if second else "Limits", kit.theme.muted, True),
                     (f"{degrees_text(lo)} – {degrees_text(hi)}", kit.theme.text, False)]
        elif d["kind"] in ("slider_end", "rail"):
            parts = [("Stops", kit.theme.muted, True),
                     (f"{length_text(c.lower, vp.length_unit)} – {length_text(c.upper, vp.length_unit)}",
                      kit.theme.text, False)]
        else:
            parts = [("Cone", kit.theme.muted, True), (degrees_text(c.upper), kit.theme.text, False)]
        if getattr(vp, "_limit_snap", False):
            parts.append(("snap", kit.theme.muted, False))
        kit.pill(vp.mouse[0] + 18, vp.mouse[1] + 24, parts, bounds=(cam.width, cam.height))


def draw_gizmo(kit, vp):
    """Guides and the live readout while dragging a handle."""
    g, cam, p = vp.gizmo, vp.camera, kit.p
    if not g.active or g.delta is None or not vp.gizmo_moving:
        return
    start, _ = cam.project(g.start[0])
    text = []
    if g.delta.kind == "move":
        now, _ = cam.project(g.start[0] + g.delta.translation)
        p.setPen(QPen(color(HIGHLIGHT, 0.9), 1.4, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(*start), QPointF(*now))
        p.setPen(QPen(color(HIGHLIGHT, 0.9), 1.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(*start), 4, 4)
        for ax in g.active:
            i = "xyz".index(ax)
            text += [(ax.upper(), AXES[i], True), (length_text(g.local[i], vp.length_unit, True), kit.theme.text, False)]
    elif g.delta.kind == "rotate":
        r, a = g.ring_start, g.shown_angle
        side = np.cross(g.spin_axis, r)
        t = np.linspace(0, float(np.clip(a, -2 * np.pi, 2 * np.pi)), max(2, int(abs(a) / 0.08) + 2))
        rim = g.start[0] + (np.outer(np.cos(t), r) + np.outer(np.sin(t), side)) * g.size * (1.16 if g.active == "view" else 1)
        px, w = cam.project_many(rim)
        if (w > 0).all():
            p.setPen(QPen(color(HIGHLIGHT, 0.95), 1.6))
            p.setBrush(color(HIGHLIGHT, 0.24))
            p.drawPolygon(QPolygonF([QPointF(*start), *(QPointF(*q) for q in px)]))
        name = "View" if g.active == "view" else g.active.upper()
        tone = kit.theme.muted if g.active == "view" else AXES["xyz".index(g.active)]
        text = [(name, tone, True), (f"{math.degrees(a):+.1f}°", kit.theme.text, False)]
    else:
        i = 0 if g.active == "all" else "xyz".index(g.active)
        text = [("Scale" if g.active == "all" else g.active.upper(), kit.theme.muted if g.active == "all" else AXES[i], True),
                (f"× {g.delta.scale[i]:.3f}", kit.theme.text, False)]
    if vp.gizmo_snapping:
        text.append(("snap", kit.theme.muted, False))
    kit.pill(vp.mouse[0] + 18, vp.mouse[1] + 24, text, bounds=(cam.width, cam.height))
