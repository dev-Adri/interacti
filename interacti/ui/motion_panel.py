"""Motion panel: live plots of the selection and of pinned traces. One lane per unit, so scales are never mixed."""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QScrollArea, QSizePolicy, QVBoxLayout, QWidget

from .widgets import MODES, Combo, Note, button, clear_layout, color, format_quantity, is_dark, nice_step, tool_button, unit_for

MAX_TRACES = 6
SAMPLES = 7200              # two minutes at 60 Hz
WINDOWS = ((5, "5 s"), (10, "10 s"), (30, "30 s"), (60, "60 s"))
TRACE_COLORS = {"dark": ("#4fc3b0", "#f2a65a", "#7aa7f7", "#e07a9b", "#b7cf5b", "#b48cf2"),
                "light": ("#0c7f72", "#b85c00", "#2a66bd", "#b03060", "#5c7a00", "#7443c4")}
BODY_VIEWS = (("position", "Position"), ("speed", "Speed"), ("energy", "Kinetic energy"))
JOINT_VIEWS = (("value", "Angle or travel"), ("rate", "Rate"), ("force", "Joint force"))
SYMBOL = {"x": "X", "y": "Y", "z": "Z", "speed": "speed", "energy": "energy", "value": "", "value2": "side", "rate": "rate",
          "rate2": "side rate", "force": "force"}
TURNING = ("hinge", "ball", "universal")


@dataclass
class Trace:
    key: tuple              # ("body" | "joint", id, quantity)
    name: str
    kind: str               # unit kind, or "joule"
    slot: int
    pinned: bool = False
    t: deque = field(default_factory=lambda: deque(maxlen=SAMPLES))
    v: deque = field(default_factory=lambda: deque(maxlen=SAMPLES))


def show_value(value, kind, unit):
    if value is None or not math.isfinite(value):
        return "–"
    if kind == "joule":
        return f"{value:.4f} J"
    return format_quantity(value, kind, unit, {"angle": 1, "angular_velocity": 0, "force": 2}.get(kind, unit_for(kind, unit).decimals))


class Plot(QWidget):
    """Draws the panel's traces. Hover for values."""

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.hover = None
        self.setMouseTracking(True)
        self.setMinimumSize(200, 90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName("Motion plot")

    def mouseMoveEvent(self, e):
        self.hover = e.position()
        self.update()

    def leaveEvent(self, _):
        self.hover = None
        self.update()

    def lanes(self):
        out: dict[str, list[Trace]] = {}
        for tr in self.panel.traces.values():
            out.setdefault(tr.kind, []).append(tr)
        return out

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        f = QFont(self.font())
        f.setPixelSize(11)
        p.setFont(f)
        lanes = self.lanes()
        if not lanes:
            p.setPen(color("muted"))
            p.drawText(self.rect().adjusted(16, 0, -16, 0), Qt.AlignCenter | Qt.TextWordWrap,
                       "Select a part or a joint to plot how it moves. Pin a trace to keep it.")
            return
        unit = self.panel.session.scene.world.length_unit
        now = self.panel.latest()
        span = self.panel.window_s
        t0, t1 = max(0.0, now - span), max(now, span)
        area = QRectF(self.rect()).adjusted(58, 6, -10, -20)
        gap = 10
        h = (area.height() - gap * (len(lanes) - 1)) / len(lanes)
        for n, (kind, traces) in enumerate(lanes.items()):
            r = QRectF(area.left(), area.top() + n * (h + gap), area.width(), h)
            self._lane(p, r, kind, traces, t0, t1, unit)
        p.setPen(color("muted"))
        step = nice_step(t1 - t0, 6)
        for k in range(math.ceil(t0 / step - 1e-9), int(t1 / step + 1e-9) + 1):
            x = area.left() + (k * step - t0) / (t1 - t0) * area.width()
            p.drawText(QRectF(x - 30, area.bottom() + 3, 60, 15), Qt.AlignCenter, f"{k * step:g} s")
        if self.hover and area.left() <= self.hover.x() <= area.right():
            self._readout(p, area, t0 + (self.hover.x() - area.left()) / area.width() * (t1 - t0), t0, t1, unit)

    def _lane(self, p, r, kind, traces, t0, t1, unit):
        u = None if kind == "joule" else unit_for(kind, unit)
        factor, suffix = (u.factor, u.suffix) if u else (1.0, "J")
        p.setPen(Qt.NoPen)
        p.setBrush(color("field"))
        p.drawRoundedRect(r, 4, 4)
        series = []
        for tr in traces:
            i = max(0, bisect_left(tr.t, t0) - 1)
            t, v = np.array(tr.t, float)[i:], np.array(tr.v, float)[i:] / factor
            series.append((tr, t, v))
        values = np.concatenate([v for *_, v in series]) if series else np.zeros(0)
        values = values[np.isfinite(values)]
        lo, hi = (values.min(), values.max()) if len(values) else (0.0, 1.0)
        least = {"°": 1.0, "°/s": 1.0}.get(suffix, 1e-3 if suffix == "J" else 0.1 * (1e-3 / factor if kind == "length" else 1))
        if hi - lo < least:
            lo, hi = (lo + hi - least) / 2, (lo + hi + least) / 2
        pad = (hi - lo) * .1
        lo, hi = lo - pad, hi + pad

        def y(v):
            return r.bottom() - (v - lo) / (hi - lo) * r.height()
        step = nice_step(hi - lo, max(2, int(r.height() / 26)))
        for k in range(math.ceil(lo / step), int(math.floor(hi / step)) + 1):
            g = k * step
            p.setPen(QPen(color("border", .9 if k == 0 else .5), 1))
            p.drawLine(QPointF(r.left(), y(g)), QPointF(r.right(), y(g)))
            if r.top() + 5 < y(g) < r.bottom() - 3:
                p.setPen(color("muted"))
                p.drawText(QRectF(0, y(g) - 8, r.left() - 6, 16), Qt.AlignRight | Qt.AlignVCenter, f"{g:.6g}")
        p.setPen(color("muted"))
        p.drawText(QRectF(r.right() - 70, r.top() + 2, 65, 14), Qt.AlignRight, suffix)
        p.save()
        p.setClipRect(r)
        p.setBrush(Qt.NoBrush)
        for tr, t, v in series:
            stride = max(1, len(t) // max(1, int(r.width() * 2)))
            pts = [QPointF(r.left() + (a - t0) / (t1 - t0) * r.width(), y(b)) for a, b in zip(t[::stride], v[::stride]) if math.isfinite(b)]
            p.setPen(QPen(self.panel.trace_color(tr), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            if len(pts) > 1:
                p.drawPolyline(QPolygonF(pts))
            elif pts:
                p.drawPoint(pts[0])
        p.restore()

    def _readout(self, p, area, t, t0, t1, unit):
        x = self.hover.x()
        p.setPen(QPen(color("muted"), 1, Qt.DashLine))
        p.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        lines = [(None, f"{t:.2f} s")]
        for tr in self.panel.traces.values():
            if tr.t and tr.t[0] - .1 <= t <= tr.t[-1] + .1:
                i = min(bisect_left(tr.t, t), len(tr.t) - 1)
                lines.append((self.panel.trace_color(tr), f"{tr.name}   {show_value(tr.v[i], tr.kind, unit)}"))
        fm = p.fontMetrics()
        w, h = max(fm.horizontalAdvance(s) for _, s in lines) + 30, 17 * len(lines) + 8
        box = QRectF(x + 12 if x + 16 + w < self.width() else x - w - 12, max(2, min(self.hover.y() - h / 2, self.height() - h - 2)), w, h)
        p.setPen(QPen(color("border"), 1))
        p.setBrush(color("raised"))
        p.drawRoundedRect(box, 5, 5)
        for i, (c, s) in enumerate(lines):
            line = QRectF(box.left() + 20, box.top() + 4 + 17 * i, w, 17)
            if c:
                p.setPen(Qt.NoPen)
                p.setBrush(c)
                p.drawRoundedRect(QRectF(box.left() + 8, line.center().y() - 2, 8, 4), 2, 2)
            p.setPen(color("text" if c else "muted"))
            p.drawText(line, Qt.AlignVCenter | Qt.AlignLeft, s)


class LegendRow(QWidget):
    pin_toggled = Signal(bool)

    def __init__(self, panel, trace):
        super().__init__()
        self.panel, self.trace, self.text = panel, trace, "–"
        self.setFixedHeight(28)
        self.setToolTip(trace.name)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addStretch(1)
        self.pin = tool_button("pin", None, f"Keep {trace.name} when the selection changes", checkable=True)
        self.pin.setChecked(trace.pinned)
        self.pin.toggled.connect(self.pin_toggled)
        lay.addWidget(self.pin)

    def show_value(self, text):
        if text != self.text:
            self.text = text
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(self.panel.trace_color(self.trace))
        p.drawRoundedRect(QRectF(2, 12, 12, 4), 2, 2)
        fm = p.fontMetrics()
        right = self.width() - 34
        vw = fm.horizontalAdvance(self.text)
        p.setPen(color("text"))
        p.drawText(QRectF(right - vw, 0, vw + 1, 28), Qt.AlignVCenter, self.text)
        p.setPen(color("muted"))
        p.drawText(QRectF(20, 0, right - vw - 26, 28), Qt.AlignVCenter,
                   fm.elidedText(self.trace.name, Qt.ElideRight, int(right - vw - 26)))


class MotionPanel(QWidget):
    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.mode = "balanced"
        self.window_s = 10
        self.body_view, self.joint_view = "position", "value"
        self.traces: dict[tuple, Trace] = {}
        self.rows: dict[tuple, LegendRow] = {}
        self.plot = Plot(self)
        self.setMinimumHeight(140)

        self.view = Combo("Which quantity of the selection is plotted")
        self.view.picked.connect(self._pick_view)
        self.window = Combo("How much time is shown")
        self.window.sync(WINDOWS, self.window_s)
        self.window.picked.connect(self._pick_window)
        self.legend = QVBoxLayout()
        self.legend.setSpacing(0)
        holder = QWidget()
        col = QVBoxLayout(holder)
        col.setContentsMargins(0, 0, 0, 0)
        col.addLayout(self.legend)
        self.full = Note(f"Only {MAX_TRACES} traces fit. Unpin or deselect some.")
        col.addWidget(self.full)
        col.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(holder)
        side = QVBoxLayout()
        side.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(6)
        top.addWidget(self.view, 1)
        top.addWidget(self.window)
        side.addLayout(top)
        side.addWidget(scroll, 1)
        foot = QHBoxLayout()
        foot.setSpacing(6)
        self.export_button = button("Export CSV…", self.ask_export, "export", "Save the recorded samples of all traces")
        foot.addWidget(self.export_button)
        foot.addWidget(button("Clear", self.clear, tip="Forget the recorded samples"))
        foot.addStretch(1)
        side.addLayout(foot)
        box = QWidget()
        box.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        box.setFixedWidth(270)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 4, 12, 10)
        lay.setSpacing(12)
        lay.addWidget(box)
        lay.addWidget(self.plot, 1)
        self._paint = QTimer(self, singleShot=True, interval=33)
        self._paint.timeout.connect(self._show)
        session.selection_changed.connect(self.sync)
        session.scene_changed.connect(self.sync)
        session.scene_replaced.connect(self._replaced)
        session.frame.connect(self._sample)
        self.sync()

    def set_mode(self, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode

    # -- which traces ------------------------------------------------------------------------------
    def _pick_view(self, v):
        if v in dict(JOINT_VIEWS):
            self.joint_view = v
        else:
            self.body_view = v
        self.sync()

    def _pick_window(self, s):
        self.window_s = s
        self.plot.update()

    def _keys_for(self, kind, id):
        if kind == "body":
            return [("body", id, q) for q in (("x", "y", "z") if self.body_view == "position" else (self.body_view,))]
        c = self.session.scene.constraints[id]
        names = [self.joint_view]
        if c.type == "universal" and self.joint_view in ("value", "rate"):
            names.append(self.joint_view + "2")
        return [("joint", id, q) for q in names]

    def _describe(self, key):
        kind, id, q = key
        s = self.session.scene
        o = (s.bodies if kind == "body" else s.constraints)[id]
        if kind == "body":
            unit = {"speed": "velocity", "energy": "joule"}.get(q, "length")
        else:
            turning = o.type in TURNING
            unit = "force" if q == "force" else ("angle" if turning else "length") if q.startswith("value") else (
                "angular_velocity" if turning else "velocity")
        return f"{o.name} {SYMBOL[q]}".strip(), unit

    def sync(self):
        """Traces = pinned ones that still exist + the selection."""
        s = self.session
        joints = bool(s.selected_constraints) and not s.selected_bodies
        self.view.sync(JOINT_VIEWS if joints else BODY_VIEWS, self.joint_view if joints else self.body_view)
        alive = {"body": s.scene.bodies, "joint": s.scene.constraints}
        keys = [k for k, tr in self.traces.items() if tr.pinned and k[1] in alive[k[0]]]
        for kind, ids in (("body", s.selected_bodies), ("joint", s.selected_constraints)):
            for i in ids:
                keys += [k for k in self._keys_for(kind, i) if k not in keys]
        self.full.setVisible(len(keys) > MAX_TRACES)
        keys = keys[:MAX_TRACES]
        old = self.traces
        used = {old[k].slot for k in keys if k in old}
        free = iter(n for n in range(MAX_TRACES) if n not in used)
        self.traces = {}
        for k in keys:
            name, unit = self._describe(k)
            tr = old.get(k)
            if tr is None or tr.kind != unit:
                tr = Trace(k, name, unit, tr.slot if tr else next(free), bool(tr and tr.pinned))
            tr.name = name
            self.traces[k] = tr
        shown = {k: (tr.name, tr.kind) for k, tr in self.traces.items()}
        if shown != {k: (r.shown_name, r.trace.kind) for k, r in self.rows.items()} or \
                any(self.rows[k].trace is not tr for k, tr in self.traces.items()):
            clear_layout(self.legend)
            self.rows = {}
            for k, tr in self.traces.items():
                row = self.rows[k] = LegendRow(self, tr)
                row.shown_name = tr.name
                row.pin_toggled.connect(lambda on, k=k: self.set_pinned(k, on))
                self.legend.addWidget(row)
        self._sample()
        self._show()

    def set_pinned(self, key, on):
        self.traces[key].pinned = on
        QTimer.singleShot(0, self, self.sync)

    def trace_color(self, tr):
        return color(TRACE_COLORS["dark" if is_dark() else "light"][tr.slot])

    # -- samples --------------------------------------------------------------------------------------
    def latest(self):
        return max((tr.t[-1] for tr in self.traces.values() if tr.t), default=0.0)

    def _replaced(self):
        self.traces = {}
        self.sync()

    def clear(self):
        for tr in self.traces.values():
            tr.t.clear()
            tr.v.clear()
        self._show()

    def _read(self, key):
        kind, id, q = key
        e = self.session.engine
        if kind == "body":
            st = e.body_state(id)
            if q in "xyz":
                return st.position["xyz".index(q)]
            return st.speed if q == "speed" else st.kinetic_energy
        st = e.constraint_state(id)
        v = getattr(st, q) if st is not None else None
        return math.nan if v is None else v

    def _sample(self):
        if not self.traces or not (self.isVisible() or any(tr.pinned for tr in self.traces.values())):
            return
        now = self.session.engine.time
        for k, tr in self.traces.items():
            if self.session.run_ended and tr.t and tr.t[-1] > 0:
                continue                        # turned off: the recording stays until the next run or a reset
            if tr.t and now < tr.t[-1] - 1e-9:      # the simulation went back to the start
                tr.t.clear()
                tr.v.clear()
            if tr.t and now <= tr.t[-1] + 1e-9:     # edited while standing still
                tr.v[-1] = float(self._read(k))
            else:
                tr.t.append(now)
                tr.v.append(float(self._read(k)))
        if self.isVisible() and not self._paint.isActive():
            self._paint.start()

    def _show(self):
        unit = self.session.scene.world.length_unit
        for k, row in self.rows.items():
            tr = self.traces.get(k)
            if tr:
                row.show_value(show_value(tr.v[-1] if tr.v else None, tr.kind, unit))
        self.export_button.setEnabled(any(tr.t for tr in self.traces.values()))
        self.plot.update()

    def showEvent(self, e):
        super().showEvent(e)
        self._sample()
        self._show()

    # -- export ------------------------------------------------------------------------------------------
    def ask_export(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export motion", "motion.csv", "CSV table (*.csv)")
        if path:
            try:
                self.export_csv(path)
                self.session.message.emit("info", "Motion exported.")
            except OSError as e:
                self.session.message.emit("error", f"Could not write the file: {e}")

    def export_csv(self, path):
        """One row per time; units as displayed, named in the header."""
        from ..io.export import export_motion_csv
        unit = self.session.scene.world.length_unit
        rows: dict[float, dict] = {}
        for tr in self.traces.values():
            u = None if tr.kind == "joule" else unit_for(tr.kind, unit)
            head, factor = f"{tr.name} [{u.suffix if u else 'J'}]", u.factor if u else 1.0
            if any(head in r for r in rows.values()):
                head = f"{tr.name} #{tr.slot + 1} [{u.suffix if u else 'J'}]"
            for t, v in zip(tr.t, tr.v):
                rows.setdefault(round(t, 6), {"time [s]": round(t, 6)})[head] = v / factor if math.isfinite(v) else ""
        export_motion_csv([rows[t] for t in sorted(rows)], path)
