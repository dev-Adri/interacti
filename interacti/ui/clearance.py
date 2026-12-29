"""Inspect clearance: a card that measures the gap between two parts while they move.

The geometry runs on background threads and only ever sees private copies of the two bodies. The mesh check follows the
scene: one check at a time, always of the newest pose, with a pause between checks. The exact CAD check runs on demand and
counts only for the pose it was started at. Nothing here changes the document.
"""
from __future__ import annotations

import copy
import importlib
import math
import threading
import time
from pathlib import PurePath

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QLayout, QPushButton, QStyle, QStyleOptionComboBox,
                               QStylePainter, QWidget)

from ..model import Scene
from ..viewport.inspection import AMBER, GREEN, RED
from .overlay import IconLabel, hbox, label, tool_button, vbox
from .theme import current_theme, icon

PAUSE = 0.05                # seconds between checks at least, or as long as the last check took
MAX_PAUSE = 0.5
OUTDATED = 0.4              # a result is shown as current for this long after the parts moved on
TOUCHING = "The surfaces touch."
UNDECIDED = "The surfaces touch or overlap."
SAME_AS_UNDECIDED = ("Overlap could not be told from touching with these meshes.",          # notes that only repeat it
                     "The parts meet, but whether they overlap could not be determined.")
CAD_FILES = (".step", ".stp", ".iges", ".igs", ".brep", ".brp")
# state -> (headline, icon, theme colour, overlay colour)
STATES = {
    "idle": ("Choose two parts", "info", "muted", None),
    "checking": ("Checking…", "refresh", "muted", None),
    "stale": ("Updating…", "refresh", "muted", None),
    "clear": ("Clear", "check", "ok", GREEN),
    "low": ("Too close", "warning", "warning", AMBER),
    "contact": ("Contact", "warning", "danger", RED),
    "overlap": ("Overlap", "error", "danger", RED),
    "error": ("Could not check", "error", "danger", None),
}


def mm_text(metres: float) -> str:
    """Rounded down, so that a gap never looks larger than it is."""
    if 0 < metres < 1e-6:
        return "less than 0.001 mm"
    return f"{math.floor(metres * 1e6 + 1e-3) / 1000:.3f} mm"


def contact_text(note: str, exact: bool) -> tuple[str, str]:
    """(detail, note) of a contact, without saying the same thing twice."""
    if note == TOUCHING or exact and not note:      # the exact check has a note whenever overlap is still possible
        return TOUCHING, ""
    note = note.removeprefix("The surfaces meet. ")
    return UNDECIDED, "" if note in SAME_AS_UNDECIDED else note


class PartCombo(QComboBox):
    """Shortens a long name in the middle: parts of one file often differ only at the end."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.view().setTextElideMode(Qt.ElideMiddle)

    def shown_text(self) -> str:
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        room = self.style().subControlRect(QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField, self).width() - 4
        if not opt.currentIcon.isNull():
            room -= opt.iconSize.width() + 4
        return self.fontMetrics().elidedText(self.currentText(), Qt.ElideMiddle, room)

    def paintEvent(self, e):
        if self.currentIndex() < 0:
            super().paintEvent(e)           # draws the placeholder
            return
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        opt.currentText = self.shown_text()
        p = QStylePainter(self)
        p.drawComplexControl(QStyle.CC_ComboBox, opt)
        p.drawControl(QStyle.CE_ComboBoxLabel, opt)


class Lane(QObject):
    """Runs one job at a time on a background thread. A newer job replaces one that is still waiting."""
    finished = Signal(object, object, str)      # token, value, error

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self._name, self._lock = name, threading.Lock()
        self._next, self._running, self._closed = None, False, False

    def submit(self, token, work) -> None:
        with self._lock:
            if self._closed:
                return
            self._next = token, work
            if self._running:
                return
            self._running = True
        threading.Thread(target=self._run, daemon=True, name=self._name).start()

    def drop(self) -> None:
        """Forget the waiting job. One that is running ends by itself."""
        with self._lock:
            self._next = None

    def close(self) -> None:
        with self._lock:
            self._next, self._closed = None, True

    def _run(self):
        while True:
            with self._lock:
                job, self._next = self._next, None
                if job is None:
                    self._running = False
                    return
            value, error = None, ""
            try:
                value = job[1]()
            except Exception as e:
                error = str(e) or type(e).__name__
            if self._closed:
                return
            try:
                self.finished.emit(job[0], value, error)
            except RuntimeError:            # the window is gone
                return


class ClearanceTool(QFrame):
    closed = Signal()

    def __init__(self, session, viewport, parent=None):
        super().__init__(parent)
        self.session, self.viewport = session, viewport
        self.active = False
        self.state = "idle"
        self._epoch = 0                     # grows whenever running checks lose their meaning
        self._busy = False
        self._sent = self._resume = 0.0
        self._mesh: dict = {}               # keeps the MeshInspector; touched by the mesh lane only
        self._live = None                   # (key, scene copy, result, error); the copy keeps ids in the key valid
        self._outdated = False
        self._exact = None                  # (key, scene copy, result)
        self._exact_wait = None             # token of the exact check that is running
        self._cad: bool | None = None       # None = not known yet
        self._cad_shape = None
        self._cad_say = ""                  # outcome of the last exact check, if it gave no result
        self._mesh_lane, self._cad_lane = Lane("clearance-mesh", self), Lane("clearance-cad", self)
        self._mesh_lane.finished.connect(self._mesh_done)
        self._cad_lane.finished.connect(self._cad_done)
        self.spot = None                    # where the user dragged the card; None = docked
        self._grab = None                   # the point of the card that is held during a drag
        self._timer = QTimer(self, singleShot=True, timeout=self._tick)
        self._age = QTimer(self, singleShot=True, interval=round(OUTDATED * 1000), timeout=self._too_old)
        self.setObjectName("Card")
        self.setMaximumWidth(330)
        self._build()
        session.scene_changed.connect(self._scene_changed)
        session.frame.connect(self._later)
        session.transform_changed.connect(self._later)
        session.state_changed.connect(self._state_changed)
        self.hide()

    def _build(self):
        outer = vbox(self, (14, 12, 10, 12), 8)
        head = hbox(spacing=9)
        for w, stretch in ((IconLabel("clearance", 24), 0), (label("Inspect clearance", heading=True), 1)):
            w.setCursor(Qt.SizeAllCursor)
            w.setToolTip("Drag to move this card. Double-click to put it back")
            head.addWidget(w, stretch)
        x = tool_button(icon_name="close", tip="Close (Esc)", size=16)
        x.clicked.connect(self.close_card)
        head.addWidget(x)
        outer.addLayout(head)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        grid.setColumnStretch(1, 1)
        self.combos: dict[str, QComboBox] = {}
        self._pair: dict[str, str | None] = {"a": None, "b": None}
        for row, (side, text) in enumerate((("a", "First"), ("b", "Second"))):
            c = self.combos[side] = PartCombo()
            c.setPlaceholderText("Choose a part…")
            c.setAccessibleName(f"{text} part")
            c.activated.connect(lambda n, s=side: self.choose(s, self.combos[s].itemData(n)))
            grid.addWidget(label(text, muted=True), row, 0)
            grid.addWidget(c, row, 1)
        self.minimum = QDoubleSpinBox()
        self.minimum.setRange(0, 1000)
        self.minimum.setDecimals(3)
        self.minimum.setSingleStep(0.1)
        self.minimum.setValue(1.0)
        self.minimum.setSuffix(" mm")
        self.minimum.setAccessibleName("Minimum clearance in millimetres")
        self.minimum.setToolTip("Warn when the gap is smaller than this. 0 warns about contact only")
        self.minimum.valueChanged.connect(lambda _: self._render())
        grid.addWidget(label("Minimum", muted=True), 2, 0)
        grid.addWidget(self.minimum, 2, 1)
        outer.addLayout(grid)

        row = hbox(spacing=8)
        self.status_icon = IconLabel("info", 22)
        self.headline = label("", heading=True)
        row.addWidget(self.status_icon)
        row.addWidget(self.headline, 1)
        outer.addLayout(row)
        self.detail = label("", wrap=True)
        self.detail.setMinimumHeight(2 * self.detail.fontMetrics().lineSpacing())     # the card keeps its size during a drag
        self.note = label("", muted=True, wrap=True)
        self.source = label("", muted=True, wrap=True)
        for w in (self.detail, self.note, self.source):
            outer.addWidget(w)

        self.exact_button = QPushButton("Exact CAD check")
        self.exact_button.setAutoDefault(False)
        self.exact_button.clicked.connect(self.check_exact)
        self.cad_note = label("", muted=True, wrap=True)
        outer.addWidget(self.exact_button)
        outer.addWidget(self.cad_note)

    def sizeHint(self):
        for w in self.findChildren(QWidget, options=Qt.FindDirectChildrenOnly):
            w.ensurePolished()              # the style sheet makes the fields taller; without this the first size is too small
        for lay in (*self.findChildren(QLayout), self.layout()):
            lay.invalidate()                # nested layouts remember the sizes from before
        hint = super().sizeHint()
        width = self.maximumWidth()
        hint.setWidth(width)
        hint.setHeight(max(self.layout().totalHeightForWidth(width), self.minimumSizeHint().height()))
        return hint

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.StyleChange and getattr(self, "_pair", None) and self.active:
            self._fill()                    # icons in the lists do not follow the theme by themselves
            self.updateGeometry()

    # -- moving the card out of the way ------------------------------------------------------------------
    def _on_header(self, e) -> bool:
        return e.button() == Qt.LeftButton and e.position().y() < self.combos["a"].y()

    def _place(self, spot) -> None:
        self.spot = spot
        self.parentWidget().arrange()       # keeps it within the view
        if spot is not None:
            self.spot = self.pos()

    def mousePressEvent(self, e):
        if self._on_header(e):
            self._grab = e.position().toPoint()
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._grab is None:
            super().mouseMoveEvent(e)
        else:
            self._place(self.mapToParent(e.position().toPoint()) - self._grab)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._grab = None
        super().mouseReleaseEvent(e)

    def mouseDoubleClickEvent(self, e):
        if self._on_header(e):
            self._place(None)
        else:
            super().mouseDoubleClickEvent(e)

    # -- opening and closing ---------------------------------------------------------------------------
    def begin(self) -> None:
        """Open the card with the selected parts filled in. Again while open: take over the new selection."""
        s = self.session
        if len(s.scene.bodies) < 2:
            s.message.emit("info", "Add or import at least two parts first.")
            return
        ids = list(s.selected_bodies)[:2]
        if len(s.scene.bodies) == 2:                    # no choice to make
            ids += [i for i in s.scene.bodies if i not in ids]
        if self.active and len(ids) < 2 and None not in self._pair.values():
            return
        self.active = True
        self._pair = dict(zip("ab", (*ids, None, None)))
        self._fill()
        self._restart()
        self.show()
        self.raise_()

    def close_card(self) -> None:
        if not self.active:
            return
        self.active = False
        self._grab = None
        self._pair = {"a": None, "b": None}
        self._restart()
        self._mesh = {}                     # frees the prepared meshes
        self.hide()
        self.closed.emit()

    def shutdown(self) -> None:
        self.close_card()
        self._mesh_lane.close()
        self._cad_lane.close()

    # -- the pair -------------------------------------------------------------------------------------------
    def chosen(self) -> tuple:
        return self._pair["a"], self._pair["b"]

    def choose(self, side: str, body_id: str | None) -> None:
        other = "b" if side == "a" else "a"
        if body_id == self._pair[side]:
            return
        if body_id is not None and body_id == self._pair[other]:
            self._pair[other] = self._pair[side]
        self._pair[side] = body_id
        self._fill()
        self._restart()

    def _fill(self) -> None:
        bodies = self.session.scene.bodies
        items = [(b.name, i, b.shape) for i, b in bodies.items()]
        for side, c in self.combos.items():
            if (current_theme(), items) != getattr(c, "shown", None):
                c.clear()
                for name, i, shape in items:
                    c.addItem(icon(shape), name, i)
                    c.setItemData(c.count() - 1, name, Qt.ToolTipRole)
                c.shown = current_theme(), items
            c.setCurrentIndex(c.findData(self._pair[side]) if self._pair[side] else -1)
            c.setToolTip(c.currentText())

    def _restart(self) -> None:
        """Forget all results and check again from scratch."""
        self._epoch += 1
        self._live = self._exact = self._exact_wait = self._cad = self._cad_shape = None
        self._cad_say, self._outdated = "", False
        self._age.stop()
        self._timer.stop()
        self._mesh_lane.drop()
        self._cad_lane.drop()
        self._render()
        if self.active:
            self._timer.start(0)

    # -- following the scene ------------------------------------------------------------------------------------
    def _scene_changed(self):
        if not self.active:
            return
        gone = [s for s, i in self._pair.items() if i is not None and i not in self.session.scene.bodies]
        for s in gone:
            self._pair[s] = None
        self._fill()
        if gone:
            self._restart()
        else:
            self._later()

    def _state_changed(self):
        if self.active:
            self._render_cad()
            self._later()

    def _later(self):
        if self.active and not self._timer.isActive():
            self._timer.start(max(0, math.ceil((self._resume - time.monotonic()) * 1000)))

    def _snapshot(self):
        """(key, scene, a, b): private copies at the live poses, or None without two parts. Mesh assets are immutable and shared."""
        s = self.session
        if None in self.chosen() or any(i not in s.scene.bodies for i in self.chosen()):
            return None
        poses = s.poses() if s.simulating else {}
        scene = Scene()
        for i in self.chosen():
            body = copy.deepcopy(s.scene.bodies[i])
            p, q = poses.get(i) or (body.position, body.rotation)
            body.position, body.rotation = [float(x) for x in p], [float(x) for x in q]
            scene.add_body(body)
            if body.asset is not None and body.asset in s.scene.assets:
                scene.assets[body.asset] = s.scene.assets[body.asset]
        a, b = scene.bodies.values()
        shape = tuple((x.id, x.shape, tuple(x.size.items()), tuple(x.scale), id(scene.assets.get(x.asset))) for x in (a, b))
        return (shape, tuple((*x.position, *x.rotation) for x in (a, b))), scene, a, b

    def _tick(self):
        shot = self._snapshot() if self.active else None
        if shot is None:
            return
        key, scene, a, b = shot
        if key[0] != self._cad_shape:
            self._ask_cad(shot)
        if self._exact and self._exact[0] != key:
            self._exact = None              # it says nothing about the new position
            self._render()
        if self._live and self._live[0] == key:
            self._age.stop()
            if self._outdated:              # back where the last check was made
                self._outdated = False
                self._render()
            return
        if self._live and not self._outdated and not self._age.isActive():
            self._age.start()
        if self._busy:
            return                          # its end looks at the scene again
        self._busy, self._sent = True, time.monotonic()
        mesh = self._mesh

        def work():
            if "inspector" not in mesh:
                mesh["inspector"] = importlib.import_module("interacti.inspection").MeshInspector()
            return mesh["inspector"].check(scene, a, b)
        self._mesh_lane.submit((self._epoch, key, scene, self._sent), work)

    def _mesh_done(self, token, result, error):
        epoch, key, scene, sent = token
        now = time.monotonic()
        self._busy = False
        self._resume = now + min(max(now - sent, PAUSE), MAX_PAUSE)
        if not self.active:
            return
        if epoch != self._epoch:
            self._resume = now
            self._later()
            return
        self._live = key, scene, result, error
        shot = self._snapshot()
        moved = shot is None or shot[0] != key
        self._outdated = moved and now - sent > OUTDATED
        self._age.stop()
        if moved:
            if not self._outdated:
                self._age.start()
            self._later()
        self._render()

    def _too_old(self):
        shot = self._snapshot() if self.active else None
        if shot and self._live and self._live[0] != shot[0]:
            self._outdated = True
            self._render()

    # -- exact CAD check ---------------------------------------------------------------------------------------------
    def _ask_cad(self, shot):
        key, scene, a, b = shot
        self._cad_shape, self._cad, self._cad_say, self._exact_wait = key[0], None, "", None
        self._cad_lane.submit(("available", self._epoch, key[0], scene),
                              lambda: importlib.import_module("interacti.cad_inspection").available(scene, a, b))
        self._render_cad()

    def check_exact(self) -> None:
        shot = self._snapshot() if self.active else None
        if shot is None or not self._cad or self._exact_wait or self.session.playing:
            return
        key, scene, a, b = shot
        self._cad_say = ""
        self._exact_wait = token = ("check", self._epoch, key, scene)
        self._cad_lane.submit(token, lambda: importlib.import_module("interacti.cad_inspection").check(scene, a, b))
        self._render_cad()

    def _cad_done(self, token, value, error):
        kind, epoch, key, scene = token
        if not self.active or epoch != self._epoch:
            return
        if kind == "available":
            if key != self._cad_shape:
                return
            self._cad = bool(value) and not error
            self._cad_say = f"The exact check is not available: {error}" if error else ""
        elif token is self._exact_wait:
            self._exact_wait = None
            shot = self._snapshot()
            if shot is None or shot[0] != key:
                self._cad_say = "The parts moved during the exact check. Check again."
            elif error:
                self._cad_say = f"The exact check failed: {error}"
            elif value.status == "contact" and self._live and self._live[0] == key and getattr(self._live[2], "status", "") == "overlap":
                self._cad_say = f"The exact check found contact but did not settle the overlap. {value.note}".strip()
            else:
                self._exact = key, scene, value
        else:
            return
        self._render()

    def _why_no_cad(self) -> str:
        """What the user can do about parts without CAD surfaces."""
        scene, old, plain = self.session.scene, [], []
        for i in self.chosen():
            body = scene.bodies.get(i)
            asset = scene.assets.get(body.asset) if body and body.shape == "mesh" else None
            if asset is None or getattr(asset, "brep", b""):
                continue
            (old if PurePath(asset.source).suffix.lower() in CAD_FILES else plain).append(body.name)
        lines = []
        if len(plain) == 2:
            lines.append("No CAD surfaces: both parts are only meshes.")
        elif plain:
            lines.append(f"{' and '.join(plain)}: no CAD surfaces, only a mesh.")
        if old:
            lines.append(f"{' and '.join(old)}: no CAD surfaces are stored, because the part comes from an older "
                         "version or was too large. Import the original CAD file again to use the exact check.")
        return " ".join(lines) or "The exact check needs CAD surfaces in both parts."

    # -- showing it ---------------------------------------------------------------------------------------------------------
    def _judge(self, result, error) -> tuple[str, str]:
        """(state, detail) of a finished check."""
        if error:
            return "error", error
        if result.status == "overlap":
            return "overlap", "The parts overlap: they take up the same space."
        if result.status == "contact":
            return "contact", contact_text(result.note, bool(self._exact))[0]
        if result.status != "clear" or not math.isfinite(result.distance):
            return "error", "The check gave no usable result."
        gap, least = mm_text(result.distance), self.minimum.value()
        if result.distance * 1000 < least - 1e-9:
            return "low", f"Closest gap {gap}. The minimum is {least:g} mm."
        return "clear", f"Closest gap {gap}."

    def _render(self):
        result, detail, source = None, "", ""
        if None in self.chosen():
            self.state, detail = "idle", "Pick them from the lists above."
        elif self._exact:
            result = self._exact[2]
            self.state, detail = self._judge(result, "")
            source = "Exact CAD check at this position"
        elif self._live is None:
            self.state = "checking"
        else:
            result = self._live[2]
            self.state, detail = self._judge(result, self._live[3])
            source = "Live mesh check, follows the parts"
            if self._outdated:
                detail = f"Before the parts moved: {STATES[self.state][0].lower()}. {detail}"
                self.state, result = "stale", None
        title, ic, token, tint = STATES[self.state]
        self.headline.setText(title)
        self.status_icon.set_icon(ic, token)
        self.detail.setText(detail)
        note = result.note if result else ""
        if self.state == "contact":
            note = contact_text(note, bool(self._exact))[1]
        for w, text in ((self.note, note), (self.source, source)):
            w.setText(text)
            w.setVisible(bool(text))
        if tint is None or result is None:
            self.viewport.set_inspection(None)
        else:
            self.viewport.set_inspection(result, tint, mm_text(result.distance) if result.status == "clear" else title)
        self._render_cad()

    def _render_cad(self):
        ready = bool(self._cad) and self._exact_wait is None
        self.exact_button.setEnabled(ready and not self.session.playing and self._exact is None)
        self.exact_button.setText("Checking exactly…" if self._exact_wait else "Exact CAD check done" if self._exact else "Exact CAD check")
        self.exact_button.setToolTip("Move a part to check again" if self._exact else
                                     "Check the original CAD surfaces once, at the present position")
        if None in self.chosen() or self._exact_wait:
            text = ""
        elif self._cad_say:
            text = self._cad_say
        elif self._cad is False:
            text = self._why_no_cad()
        elif self._cad and self.session.playing:
            text = "Pause the simulation to use the exact check."
        else:
            text = ""
        self.cad_note.setText(text)
        self.cad_note.setVisible(bool(text))
        if self.isVisible() and self.sizeHint().height() != self.height():
            self.parentWidget().arrange()       # now, not a turn later: until then the fields would be squashed


__all__ = ["ClearanceTool", "Lane", "mm_text"]
