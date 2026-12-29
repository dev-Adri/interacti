"""Controls shared by the side panels. They know about units and drawing, never about the scene.

Conventions: values are SI, ``setValue`` never emits, user edits emit ``valueEdited`` / ``picked`` / ``edited``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from PySide6.QtCore import (Property, QEasingCurve, QEvent, QPoint, QPointF, QPropertyAnimation, QRect, QRectF, QSize, Qt,
                            QTimer, Signal)
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractButton, QApplication, QColorDialog, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout,
                               QLineEdit, QMenu, QPushButton, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget,
                               QWidgetAction)

from .theme import COLORS, icon

LABEL_WIDTH = 104
MODES = ("simple", "balanced", "engineering")
AXIS_COLORS = {"dark": ("#f0716e", "#74c476", "#6aa5f2"), "light": ("#c43c3a", "#2c7d32", "#2a66bd")}


def color(token: str, alpha: float = 1.0) -> QColor:
    c = QColor(COLORS.get(token, token))
    c.setAlphaF(alpha)
    return c


def is_dark() -> bool:
    return QColor(COLORS["panel"]).lightness() < 128


# -- units -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    suffix: str
    factor: float = 1.0             # SI value = displayed value * factor
    decimals: int = 3
    step: float | None = None       # displayed units; None = adapts to the magnitude


LENGTHS = {"mm": Unit("mm", 1e-3, 2, 1), "cm": Unit("cm", 1e-2, 3, 0.1), "m": Unit("m", 1, 4, 0.01),
           "in": Unit("in", 0.0254, 3, 0.05)}
_LENGTH_WORDS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": .0254, '"': .0254, "ft": .3048, "'": .3048, "um": 1e-6, "µm": 1e-6, "km": 1e3}
_DEG = math.pi / 180
_ANGLE_WORDS = {"deg": _DEG, "°": _DEG, "rad": 1.0, "turn": 2 * math.pi, "rev": 2 * math.pi}
_UNITS = {      # kind -> (display unit, accepted words)
    "number": (Unit("", 1, 4), {}),
    "ratio": (Unit("×", 1, 4), {"x": 1.0, "×": 1.0}),
    "percent": (Unit("%", 0.01, 1, 1), {"%": 0.01}),
    "angle": (Unit("°", _DEG, 2, 1), _ANGLE_WORDS),
    "angular_velocity": (Unit("°/s", _DEG, 1, 5), {"°/s": _DEG, "deg/s": _DEG, "rad/s": 1.0, "rpm": math.pi / 30}),
    "force": (Unit("N"), {"n": 1.0, "mn": 1e-3, "kn": 1e3, "lbf": 4.4482216}),
    "torque": (Unit("N·m"), {"n·m": 1.0, "nm": 1.0, "n·mm": 1e-3, "n·cm": 1e-2, "mn·m": 1e-3, "nmm": 1e-3}),
    "stiffness": (Unit("N/m"), {"n/m": 1.0, "n/mm": 1e3, "n/cm": 1e2}),
    "angular_stiffness": (Unit("N·m/rad"), {"n·m/rad": 1.0, "nm/rad": 1.0, "n·m/deg": 1 / _DEG, "n·m/°": 1 / _DEG}),
    "damping": (Unit("N·s/m"), {"n·s/m": 1.0, "ns/m": 1.0}),
    "angular_damping": (Unit("N·m·s/rad", 1, 4), {"n·m·s/rad": 1.0, "nms/rad": 1.0, "nms": 1.0}),
    "acceleration": (Unit("m/s²", 1, 3, 0.1), {"m/s²": 1.0, "m/s2": 1.0, "g": 9.80665}),
    "time": (Unit("ms", 1e-3, 2, 0.1), {"ms": 1e-3, "s": 1.0}),
    "density": (Unit("kg/m³", 1, 1), {"kg/m³": 1.0, "kg/m3": 1.0, "g/cm³": 1e3, "g/cm3": 1e3}),
    "speed_factor": (Unit("×", 1, 2, 0.05), {"x": 1.0, "×": 1.0, "%": 0.01}),
}


def unit_for(kind: str, length_unit: str = "mm") -> Unit:
    """How ``kind`` is displayed. Lengths and velocities follow the scene's length unit."""
    if kind == "length":
        return LENGTHS[length_unit]
    if kind == "velocity":
        u = LENGTHS[length_unit]
        return Unit(u.suffix + "/s", u.factor, max(1, u.decimals - 1), u.step * 10)
    if kind == "mass":
        return Unit("kg", 1, 3)
    return _UNITS[kind][0]


def unit_words(kind: str) -> dict[str, float]:
    if kind == "length":
        return _LENGTH_WORDS
    if kind == "velocity":
        return {k + "/s": v for k, v in _LENGTH_WORDS.items()}
    if kind == "mass":
        return {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "t": 1e3, "lb": .45359237, "oz": .028349523}
    return _UNITS[kind][1]


def format_number(value: float, decimals: int) -> str:
    if value and abs(value) < 0.5 * 10 ** -decimals:
        return f"{value:.2g}" if abs(value) > 1e-9 else "0"
    if abs(value) >= 1e7:
        return f"{value:.6g}"
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def format_quantity(value: float, kind: str, length_unit: str = "mm", decimals: int | None = None) -> str:
    """Read-only text such as "12.5 mm". Fixed decimals keep live values from jittering."""
    u = unit_for(kind, length_unit)
    if kind == "mass" and abs(value) < 0.1:
        u = Unit("g", 1e-3, 2)
    v = value / u.factor
    text = format_number(v, u.decimals) if decimals is None else f"{v:.{decimals}f}"
    if text.startswith("-") and not text.strip("-0."):
        text = text[1:]
    return text + ("" if u.suffix in ("°", "°/s", "%", "×", "") else " ") + u.suffix


_NUMBER = re.compile(r"\d+\.?\d*(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?")


def parse_quantity(text: str, default: float = 1.0, words: dict[str, float] | None = None) -> float:
    """Evaluate "12mm", "1 in + 3mm", "2*(5+1)" to SI. Plain numbers use the ``default`` factor.

    A tiny recursive-descent parser: nothing is ever executed. Raises ValueError with a readable message.
    """
    s = text.strip().lower().replace("−", "-").replace("⋅", "·").replace("^2", "²").replace("^3", "³")
    s = s.replace("degrees", "deg").replace("degree", "deg").replace("inches", "in").replace("inch", "in")
    if s.count(",") == 1 and "." not in s:
        s = s.replace(",", ".")
    if not s or len(s) > 120:
        raise ValueError("Type a number")
    names = {k: v for k, v in (words or {}).items()}
    names.update({k.replace("·", "*"): v for k, v in names.items() if "·" in k})
    order = sorted(names, key=len, reverse=True)
    pos = 0

    def skip():
        nonlocal pos
        while pos < len(s) and s[pos] in " \t":
            pos += 1

    def unit():
        nonlocal pos
        skip()
        for w in order:
            end = pos + len(w)
            if s.startswith(w, pos) and not (w[-1].isalpha() and end < len(s) and s[end].isalpha()):
                pos = end
                return names[w]
        return None

    def atom():                     # -> (value, has a unit)
        nonlocal pos
        skip()
        if pos >= len(s):
            raise ValueError("The expression is incomplete")
        if s[pos] in "+-":
            sign = -1 if s[pos] == "-" else 1
            pos += 1
            v, d = atom()
            return sign * v, d
        if s[pos] == "(":
            pos += 1
            v, d = total()
            skip()
            if pos >= len(s) or s[pos] != ")":
                raise ValueError("A bracket is missing")
            pos += 1
        else:
            m = _NUMBER.match(s, pos)
            if not m:
                raise ValueError(f"“{s[pos:]}” is not understood here")
            pos, d = m.end(), False
            v = float(m.group())
        f = unit()
        if f is not None:
            if d:
                raise ValueError("The unit is given twice")
            return v * f, True
        return v, d

    def product():
        nonlocal pos
        v, d = atom()
        while True:
            skip()
            if pos >= len(s) or s[pos] not in "*/":
                return v, d
            op = s[pos]
            pos += 1
            w, e = atom()
            if op == "*":
                if d and e:
                    raise ValueError("Two units cannot be multiplied here")
                v, d = v * w, d or e
            else:
                if not w:
                    raise ValueError("Division by zero")
                if e and not d:
                    raise ValueError("A plain number cannot be divided by a unit here")
                v, d = v / w, d and not e

    def total():
        nonlocal pos
        v, d = product()
        while True:
            skip()
            if pos >= len(s) or s[pos] not in "+-":
                return v, d
            sign = -1 if s[pos] == "-" else 1
            pos += 1
            w, e = product()
            if d != e:              # "10 + 1in": the plain number is in the field's own unit
                v, w, d = (v if d else v * default), (w if e else w * default), True
            v += sign * w

    v, d = total()
    skip()
    if pos < len(s):
        raise ValueError(f"“{s[pos:]}” is not understood here")
    v = v if d else v * default
    if not math.isfinite(v):
        raise ValueError("The number is too large")
    return v


# -- text fields ---------------------------------------------------------------------------------------
class LineEdit(QLineEdit):
    """Leaves Ctrl+Z to the application unless the user is in the middle of typing."""
    edited = Signal(str)

    def __init__(self, text="", placeholder="", parent=None):
        super().__init__(text, parent)
        self.setPlaceholderText(placeholder)
        self.editingFinished.connect(self._finish)
        self._shown = text

    def event(self, e):
        if e.type() in (QEvent.ShortcutOverride, QEvent.KeyPress) and not self.isModified() and (
                e.matches(QKeySequence.Undo) or e.matches(QKeySequence.Redo)):
            e.ignore()
            return False
        return super().event(e)

    def _finish(self):
        if self.isModified():
            text = self.text().strip()
            self.setModified(False)
            if text != self._shown:
                self._shown = text
                self.edited.emit(text)

    def sync(self, text: str):
        if text != self._shown or (not self.isModified() and text != self.text()):
            self._shown = text
            if not self.isModified():
                self.setText(text)
                self.setCursorPosition(0)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.isModified():
            self.setText(self._shown)
            self.selectAll()
            return
        super().keyPressEvent(e)


class _Field(QLineEdit):
    """The text part of QuantityEdit, with a painted prefix and unit."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.prefix, self.suffix, self.prefix_axis = "", "", None
        self._drag = None
        self._select_on_release = False
        self.setAlignment(Qt.AlignRight)
        self.setMinimumWidth(40)

    def layout_text(self):
        fm = self.fontMetrics()
        left = fm.horizontalAdvance(self.prefix) + 5 if self.prefix else 0
        right = fm.horizontalAdvance(self.suffix) + (4 if self.suffix else 0)
        self.setTextMargins(left, 0, right, 0)
        self.update()

    def event(self, e):
        if e.type() in (QEvent.ShortcutOverride, QEvent.KeyPress) and not self.isModified() and (
                e.matches(QKeySequence.Undo) or e.matches(QKeySequence.Redo)):
            e.ignore()
            return False
        return super().event(e)

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        r = self.rect().adjusted(8, 0, -8, 0)
        on = self.isEnabled()
        if self.suffix and not (self.owner.isMixed() and not self.text()):
            p.setPen(color("muted" if on else "disabled"))
            p.drawText(r, Qt.AlignRight | Qt.AlignVCenter, self.suffix)
        if self.prefix:
            f = QFont(self.font())
            f.setBold(True)
            p.setFont(f)
            axis = self.prefix_axis
            tint = "muted" if axis is None else AXIS_COLORS["dark" if is_dark() else "light"][axis]
            p.setPen(color(tint if on else "disabled"))
            p.drawText(r, Qt.AlignLeft | Qt.AlignVCenter, self.prefix)
        if self.owner.invalid:
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(color("danger"), 1.5))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 5, 5)

    def _on_prefix(self, e):
        return bool(self.prefix) and e.position().x() < self.textMargins().left() + 7

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self._on_prefix(e) and self.isEnabled():
            self._drag = e.globalPosition().x()
            self.owner.begin_scrub()
            return
        self._select_on_release = e.button() == Qt.LeftButton and not self.hasFocus()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            self.owner.scrub(e.globalPosition().x() - self._drag, e.modifiers())
            return
        self.setCursor(Qt.SizeHorCursor if self._on_prefix(e) else Qt.IBeamCursor)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.owner.end_scrub()
            return
        super().mouseReleaseEvent(e)
        if self._select_on_release and not self.hasSelectedText():
            self.selectAll()
        self._select_on_release = False

    def focusInEvent(self, e):
        super().focusInEvent(e)
        if e.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason, Qt.OtherFocusReason):
            self.selectAll()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.owner.commit(keep_invalid=False)
        self.deselect()

    def wheelEvent(self, e):
        if self.hasFocus() and self.isEnabled():
            self.owner.nudge(1 if e.angleDelta().y() > 0 else -1, e.modifiers())
            e.accept()
        else:
            e.ignore()              # let the panel scroll

    def keyPressEvent(self, e):
        k = e.key()
        if k in (Qt.Key_Return, Qt.Key_Enter):
            self.owner.commit()
            self.selectAll()
        elif k == Qt.Key_Escape and (self.isModified() or self.owner.invalid):
            self.owner.revert()
            self.selectAll()
        elif k in (Qt.Key_Up, Qt.Key_Down):
            self.owner.nudge(1 if k == Qt.Key_Up else -1, e.modifiers())
        elif k in (Qt.Key_PageUp, Qt.Key_PageDown):
            self.owner.nudge(10 if k == Qt.Key_PageUp else -10, e.modifiers())
        else:
            if self.owner.invalid:
                self.owner.set_invalid("")
            super().keyPressEvent(e)


class ScrubLabel(QLabel):
    """A label that changes its field when dragged sideways."""

    def __init__(self, text, field: "QuantityEdit"):
        super().__init__(text)
        self.setProperty("muted", "true")
        self.field = field
        self._x = None
        self.setCursor(Qt.SizeHorCursor)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.field.isEnabled():
            self._x = e.globalPosition().x()
            self.field.begin_scrub()

    def mouseMoveEvent(self, e):
        if self._x is not None:
            self.field.scrub(e.globalPosition().x() - self._x, e.modifiers())

    def mouseReleaseEvent(self, e):
        if self._x is not None:
            self._x = None
            self.field.end_scrub()


class QuantityEdit(QWidget):
    """A number with a unit. Accepts typed units and arithmetic; drag the label or press the arrows to adjust.

    Shift = 10x faster, Ctrl = 10x finer.
    """
    valueEdited = Signal(float)         # SI
    previewEdited = Signal(float)       # opt-in live typing preview (SI)
    previewCancelled = Signal()         # opt-in live preview abandoned
    editingDone = Signal()              # a scrub ended

    def __init__(self, kind="number", label="", minimum=-math.inf, maximum=math.inf, tip="", prefix="", axis=None,
                 length_unit="mm", show_unit=True, parent=None, live_preview=False, live=False):
        super().__init__(parent)
        self.kind, self.minimum, self.maximum = kind, minimum, maximum
        self.length_unit, self.show_unit = length_unit, show_unit
        self._unit = None               # explicit override
        self._value, self._mixed = 0.0, False
        self.live = bool(live_preview or live)
        self._shown_text = ""
        self._edit_origin = None        # (value, mixed, text) before a live edit
        self._previewing = False
        self.invalid = ""
        self._scrub = None
        self._grams = False
        self.field = _Field(self)
        if self.live:
            self.field.textEdited.connect(self._text_edited)
        self.field.prefix, self.field.prefix_axis = prefix, axis
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.label = None
        if label:
            self.label = ScrubLabel(label, self)
            self.label.setFixedWidth(LABEL_WIDTH)
            lay.addWidget(self.label)
        lay.addWidget(self.field, 1)
        self.setFocusProxy(self.field)
        self.field.setAccessibleName(label or prefix)
        self._tip = tip
        self.setToolTip(tip)
        self._show()

    # -- state
    def unit(self) -> Unit:
        if self._unit:
            return self._unit
        if self.kind == "mass" and self._grams:
            return Unit("g", 1e-3, 2)
        return unit_for(self.kind, self.length_unit)

    def setUnit(self, unit: Unit | None):
        if unit != self._unit:
            self._unit = unit
            self._show()

    def setKind(self, kind: str):
        if kind != self.kind:
            self.kind, self._unit = kind, None
            self._show()

    def setLengthUnit(self, unit: str):
        if unit != self.length_unit:
            self.length_unit = unit
            self._show()

    def setRange(self, minimum, maximum):
        self.minimum, self.maximum = minimum, maximum

    def value(self) -> float:
        return self._value

    def text(self) -> str:
        return self.field.text()

    def isMixed(self) -> bool:
        return self._mixed

    def isEditing(self) -> bool:
        return self.field.isModified()

    def setMixed(self, mixed: bool):
        """Several objects disagree: show a placeholder until the user enters one value for all."""
        if mixed != self._mixed:
            self._mixed = mixed
            self._show()

    def setValue(self, value: float):
        """Show a value without emitting. Text being typed is left alone."""
        value = float(value)
        if self.live and self.field.isModified():
            return
        if value == self._value and not self._mixed:
            return
        self._value, self._mixed = value, False
        if self.kind == "mass" and self._scrub is None:
            self._grams = value < 0.1 or (self._grams and value < 1.0)
        self._show()

    def _show(self):
        u = self.unit()
        suffix = u.suffix if self.show_unit else ""
        if suffix != self.field.suffix or not self.field.textMargins().right() and suffix or self.field.prefix:
            self.field.suffix = suffix
            self.field.layout_text()
        if self.field.isModified():
            return
        self.set_invalid("")
        text = "" if self._mixed else format_number(self._value / u.factor, u.decimals)
        self.field.setPlaceholderText("Mixed" if self._mixed else "")
        if text != self.field.text():
            selected = self.field.hasFocus() and self.field.selectedText() == self.field.text()
            self.field.setText(text)
            if selected:
                self.field.selectAll()
        self._shown_text = text
        self.field.setModified(False)

    def set_invalid(self, reason: str):
        if reason != self.invalid:
            self.invalid = reason
            self.setToolTip(reason or self._tip)
            self.field.update()

    # -- editing
    def _words(self):
        words = dict(unit_words(self.kind))
        if self._unit:
            words[self._unit.suffix.lower()] = self._unit.factor
        return words

    def _text_edited(self, _text):
        if not self.live:
            return
        if self._edit_origin is None:
            self._edit_origin = (self._value, self._mixed, self._shown_text)
        text = self.field.text().strip()
        if not text:
            return
        try:
            value = parse_quantity(text, self.unit().factor, self._words())
        except ValueError:
            return                              # incomplete or invalid: keep the last valid preview
        value = min(max(value, self.minimum), self.maximum)
        self.set_invalid("")
        if value == self._value and not self._mixed:
            return
        self._value, self._mixed = value, False
        self._previewing = True
        self.previewEdited.emit(value)

    def _emit(self, value):
        value = min(max(value, self.minimum), self.maximum)
        self.field.setModified(False)
        self._edit_origin = None
        self._previewing = False
        changed = value != self._value or self._mixed
        self.setValue(value)
        self._show()
        if changed:
            self.valueEdited.emit(value)

    def commit(self, keep_invalid=True):
        if not self.field.isModified():
            if not keep_invalid and self.invalid:
                self.revert()
            return
        text = self.field.text().strip()
        if not text:
            self.revert()
            return
        try:
            value = parse_quantity(text, self.unit().factor, self._words())
        except ValueError as e:
            if self.live:
                self.revert()
            elif keep_invalid:
                self.set_invalid(str(e))
            else:
                self.revert()
            return
        self.set_invalid("")
        if not self.live:
            self._emit(value)
            return
        value = min(max(value, self.minimum), self.maximum)
        origin = self._edit_origin
        was_previewing = self._previewing
        self.field.setModified(False)
        self._edit_origin = None
        self._previewing = False
        if origin is not None and value == origin[0] and not origin[1]:
            self._value, self._mixed = origin[0], origin[1]
            self._show()
            if was_previewing:
                self.previewCancelled.emit()
            return
        changed = was_previewing or origin is not None and (value != origin[0] or origin[1])
        self._value, self._mixed = value, False
        self._show()
        if changed:
            self.valueEdited.emit(value)

    def revert(self):
        origin = self._edit_origin
        was_previewing = self._previewing
        self.field.setModified(False)
        self._edit_origin = None
        self._previewing = False
        self.set_invalid("")
        if self.live and origin is not None:
            self._value, self._mixed = origin[0], origin[1]
        self._show()
        if was_previewing:
            self.previewCancelled.emit()

    def _step(self) -> float:
        u = self.unit()
        if u.step:
            return u.step
        v = abs(self._value / u.factor)
        return max(10.0 ** (math.floor(math.log10(v)) - 1) if v > 0 else 0.1, 10.0 ** -u.decimals)

    @staticmethod
    def _gear(modifiers):
        return (10 if modifiers & Qt.ShiftModifier else 1) * (0.1 if modifiers & Qt.ControlModifier else 1)

    def nudge(self, steps: float, modifiers=Qt.NoModifier):
        self.commit()
        if self.invalid:
            return
        u, step = self.unit(), self._step() * self._gear(modifiers)
        v = self._value / u.factor + steps * step
        self._emit(round(v, 9) * u.factor)

    def begin_scrub(self):
        self.commit(keep_invalid=False)
        self._scrub = (self._value, self._step())

    def scrub(self, pixels: float, modifiers=Qt.NoModifier):
        if self._scrub is None or abs(pixels) < 3:
            return
        start, step = self._scrub
        n = int(pixels / 3) * self._gear(modifiers)
        self._emit(round(start / self.unit().factor + n * step, 9) * self.unit().factor)

    def end_scrub(self):
        self._scrub = None
        self.setValue(self._value)
        self.editingDone.emit()


class VectorEdit(QWidget):
    """X, Y, Z on one line. ``valueEdited`` carries the full SI triple and the index that changed."""
    valueEdited = Signal(object, int)
    previewEdited = Signal(object, int)
    previewCancelled = Signal()

    def __init__(self, kind="length", label="", minimum=-math.inf, maximum=math.inf, tip="", length_unit="mm",
                 letters="XYZ", parent=None, live_preview=False, live=False):
        super().__init__(parent)
        self.kind, self.length_unit = kind, length_unit
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.head = QHBoxLayout()
        self.head.setSpacing(6)
        self._title = QLabel(label)
        self._title.setProperty("muted", "true")
        self._unit = QLabel()
        self._unit.setProperty("muted", "true")
        self.head.addWidget(self._title)
        self.head.addStretch(1)
        self.head.addWidget(self._unit)
        if label:
            lay.addLayout(self.head)
        else:
            self._title.setParent(self)
            self._unit.setParent(self)
            self._title.hide()
            self._unit.hide()
        row = QHBoxLayout()
        row.setSpacing(6)
        self.fields = []
        for i, letter in enumerate(letters):
            f = QuantityEdit(kind, minimum=minimum, maximum=maximum, prefix=letter, axis=i, tip=tip, show_unit=False,
                             live_preview=live_preview or live)
            f.field.setAccessibleName(f"{label} {letter}")
            f.valueEdited.connect(lambda _v, i=i: self.valueEdited.emit(self.value(), i))
            f.previewEdited.connect(lambda _v, i=i: self.previewEdited.emit(self.value(), i))
            f.previewCancelled.connect(lambda: self.previewCancelled.emit())
            row.addWidget(f, 1)
            self.fields.append(f)
        lay.addLayout(row)
        self.setToolTip(tip)
        self.setFocusProxy(self.fields[0])
        self.setLengthUnit(length_unit)

    def value(self) -> list[float]:
        return [f.value() for f in self.fields]

    def setValue(self, values):
        for f, v in zip(self.fields, values):
            f.setValue(v)

    def setLengthUnit(self, unit):
        self.length_unit = unit
        for f in self.fields:
            f.setLengthUnit(unit)
        self._unit.setText(unit_for(self.kind, unit).suffix)

    def isEditing(self):
        return any(f.isEditing() for f in self.fields)


# -- painted controls --------------------------------------------------------------------------------------
def _focus_ring(p, rect, radius):
    p.setPen(QPen(color("accent"), 1.5))
    p.setBrush(Qt.NoBrush)
    p.drawRoundedRect(rect, radius, radius)


class Toggle(QAbstractButton):
    """On/off switch. ``edited`` fires for user actions only."""
    edited = Signal(bool)

    def __init__(self, tip="", parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip)
        self._pos = 0.0
        self._mixed = False
        self._anim = QPropertyAnimation(self, b"knob", self)
        self._anim.setDuration(110)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.clicked.connect(self._clicked)
        self.setFixedSize(40, 24)

    def _clicked(self, on):
        self._mixed = False
        self._animate(on)
        self.edited.emit(on)

    def _animate(self, on):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def setValue(self, on: bool, mixed=False):
        if on != self.isChecked() or mixed != self._mixed:
            self._mixed = mixed
            self.setChecked(on)
            self._anim.stop()
            self._pos = 0.5 if mixed else float(on)
            self.update()

    def _get(self):
        return self._pos

    def _set(self, v):
        self._pos = v
        self.update()

    knob = Property(float, _get, _set)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(3, 3, 34, 18)
        on, enabled = self.isChecked() and not self._mixed, self.isEnabled()
        p.setPen(Qt.NoPen if on and enabled else QPen(color("border" if not enabled else "muted", .8), 1))
        p.setBrush(color("accent") if on and enabled else color("field" if enabled else "panel"))
        p.drawRoundedRect(r, 9, 9)
        x = r.left() + 9 + self._pos * 16
        p.setPen(Qt.NoPen)
        p.setBrush(color("disabled") if not enabled else color("accent_text") if on else color("muted"))
        if self._mixed:
            p.drawRoundedRect(QRectF(x - 5, r.center().y() - 1.25, 10, 2.5), 1, 1)
        else:
            p.drawEllipse(QPointF(x, r.center().y()), 6, 6)
        if self.hasFocus():
            _focus_ring(p, r.adjusted(-2, -2, 2, 2), 11)


class Segmented(QWidget):
    """A small set of exclusive choices."""
    picked = Signal(object)

    def __init__(self, options, tips=(), parent=None):
        """options: [(data, text)]"""
        super().__init__(parent)
        self.options = list(options)
        self.tips = list(tips)
        self._current = None
        self._hover = -1
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAccessibleName(" / ".join(t for _, t in self.options))

    def sizeHint(self):
        fm = self.fontMetrics()
        return QSize(sum(fm.horizontalAdvance(t) + 20 for _, t in self.options), 28)

    def minimumSizeHint(self):
        fm = self.fontMetrics()
        return QSize(sum(fm.horizontalAdvance(t) + 8 for _, t in self.options), 28)

    def value(self):
        return self._current

    def setValue(self, data):
        """None (or an unknown value) = nothing selected, e.g. mixed."""
        if data != self._current:
            self._current = data
            self.update()

    def rect_of(self, i) -> QRectF:
        w = (self.width() - 4) / len(self.options)
        return QRectF(2 + i * w, 2, w, self.height() - 4)

    def _index(self):
        return next((i for i, (d, _) in enumerate(self.options) if d == self._current), -1)

    def _pick(self, i):
        if 0 <= i < len(self.options) and self.options[i][0] != self._current:
            self._current = self.options[i][0]
            self.update()
            self.picked.emit(self._current)

    def _at(self, pos):
        return next((i for i in range(len(self.options)) if self.rect_of(i).contains(pos)), -1)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pick(self._at(e.position()))

    def mouseMoveEvent(self, e):
        i = self._at(e.position())
        if i != self._hover:
            self._hover = i
            if self.tips and i >= 0:
                self.setToolTip(self.tips[i])
            self.update()

    def leaveEvent(self, _):
        self._hover = -1
        self.update()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Left, Qt.Key_Right):
            i, d = self._index(), 1 if e.key() == Qt.Key_Right else -1
            self._pick(max(0, min(len(self.options) - 1, i + d)))
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        on = self.isEnabled()
        p.setPen(color("border"))
        p.setBrush(color("field" if on else "panel"))
        p.drawRoundedRect(r, 6, 6)
        now = self._index()
        for i, (_, text) in enumerate(self.options):
            cell = self.rect_of(i)
            if i == now:
                p.setPen(QPen(color("accent" if on else "border"), 1))
                p.setBrush(color("accent_soft" if on else "raised"))
                p.drawRoundedRect(cell.adjusted(.5, .5, -.5, -.5), 4.5, 4.5)
            p.setPen(color("disabled" if not on else "text" if i in (now, self._hover) else "muted"))
            p.drawText(cell, Qt.AlignCenter, self.fontMetrics().elidedText(text, Qt.ElideRight, int(cell.width()) - 4))
        if self.hasFocus():
            _focus_ring(p, r, 6)


class Slider(QWidget):
    """A continuous slider in SI units, with an optional marker for the measured value."""
    valueEdited = Signal(float)
    released = Signal()

    def __init__(self, minimum=0.0, maximum=1.0, parent=None):
        super().__init__(parent)
        self.minimum, self.maximum = minimum, maximum
        self._value, self._marker = minimum, None
        self._drag = False
        self._pending = None
        self._mixed = False
        self.setFocusPolicy(Qt.StrongFocus)
        self.setFixedHeight(26)
        self.setMinimumWidth(50)
        self.setCursor(Qt.PointingHandCursor)

    def setRange(self, lo, hi):
        if (lo, hi) != (self.minimum, self.maximum) and hi > lo:
            self.minimum, self.maximum = lo, hi
            self.update()

    def value(self):
        return self._value

    def setMixed(self, mixed):
        if mixed != self._mixed:
            self._mixed = mixed
            self.update()

    def setValue(self, v):
        if self._drag:
            self._pending = v
        elif v != self._value or self._mixed:
            self._value, self._mixed = float(v), False
            self.update()

    def setMarker(self, v):
        """Measured value, drawn as a small tick; None hides it."""
        if v != self._marker:
            self._marker = v
            self.update()

    def _x(self, v):
        t = (v - self.minimum) / ((self.maximum - self.minimum) or 1)
        return 9 + min(max(t, 0), 1) * (self.width() - 18)

    def handle_pos(self) -> QPoint:
        return QPoint(round(self._x(self._value)), self.height() // 2)

    def _emit(self, v):
        v = min(max(v, self.minimum), self.maximum)
        if v != self._value or self._mixed:
            self._value, self._mixed = v, False
            self.update()
            self.valueEdited.emit(v)

    def _from(self, x):
        self._emit(self.minimum + (x - 9) / max(1, self.width() - 18) * (self.maximum - self.minimum))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._grab = e.position().x() - self._x(self._value)
            if abs(self._grab) > 9:
                self._grab = 0
                self._from(e.position().x())
            self._drag = True
            self.update()

    def mouseMoveEvent(self, e):
        if self._drag:
            self._from(e.position().x() - self._grab)

    def mouseReleaseEvent(self, e):
        if self._drag:
            self._drag = False
            if self._pending is not None:
                self.setValue(self._pending)
                self._pending = None
            self.update()
            self.released.emit()

    def keyPressEvent(self, e):
        span = self.maximum - self.minimum
        steps = {Qt.Key_Right: 1, Qt.Key_Up: 1, Qt.Key_Left: -1, Qt.Key_Down: -1, Qt.Key_PageUp: 10, Qt.Key_PageDown: -10}
        if e.key() in steps:
            fine = .1 if e.modifiers() & Qt.ControlModifier else 1
            self._emit(self._value + steps[e.key()] * span / 100 * fine)
        elif e.key() == Qt.Key_Home:
            self._emit(self.minimum)
        elif e.key() == Qt.Key_End:
            self._emit(self.maximum)
        else:
            super().keyPressEvent(e)

    def wheelEvent(self, e):
        if self.hasFocus() and self.isEnabled():
            self._emit(self._value + (1 if e.angleDelta().y() > 0 else -1) * (self.maximum - self.minimum) / 100)
            e.accept()
        else:
            e.ignore()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y, on = self.height() / 2, self.isEnabled()
        p.setPen(Qt.NoPen)
        p.setBrush(color("border"))
        p.drawRoundedRect(QRectF(9, y - 2, self.width() - 18, 4), 2, 2)
        x = self._x(self._value)
        if not self._mixed:
            zero = self._x(min(max(0.0, self.minimum), self.maximum))
            p.setBrush(color("accent" if on else "disabled"))
            p.drawRoundedRect(QRectF(min(x, zero), y - 2, abs(x - zero), 4), 2, 2)
            if self.minimum < 0 < self.maximum:
                p.setBrush(color("muted" if on else "disabled"))
                p.drawRect(QRectF(zero - .5, y - 5, 1, 10))
        if self._marker is not None:
            m = self._x(self._marker)
            path = QPainterPath(QPointF(m, y + 8))
            path.lineTo(m - 3.5, y + 13)
            path.lineTo(m + 3.5, y + 13)
            p.setBrush(color("warning"))
            p.drawPath(path)
        if self._mixed:
            return
        p.setPen(QPen(color("panel"), 2))
        p.setBrush(color("disabled") if not on else color("accent") if self._drag or self.hasFocus() else color("text"))
        p.drawEllipse(QPointF(x, y), 7.5, 7.5)
        if self.hasFocus():
            _focus_ring(p, QRectF(x - 9.5, y - 9.5, 19, 19), 9.5)


class SliderRow(QWidget):
    """Label, slider and numeric field. ``stacked`` puts the slider on its own line for a longer travel."""
    valueEdited = Signal(float)
    released = Signal()

    def __init__(self, label, kind="number", minimum=0.0, maximum=1.0, tip="", stacked=False, hard=True, length_unit="mm",
                 parent=None):
        """hard=False: typed values may exceed the slider's travel."""
        super().__init__(parent)
        self.hard = hard
        self.slider = Slider(minimum, maximum)
        self.edit = QuantityEdit(kind, tip=tip, length_unit=length_unit)
        self.edit.setFixedWidth(88 if stacked else 72)
        self.label = ScrubLabel(label, self.edit)
        self.setRange(minimum, maximum)
        self.setToolTip(tip)
        for w in (self.slider, self.edit.field):
            w.setAccessibleName(label)
        self.corner = QHBoxLayout()
        self.corner.setSpacing(4)
        if stacked:
            lay = QVBoxLayout(self)
            lay.setSpacing(1)
            top = QHBoxLayout()
            top.setSpacing(6)
            self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            top.addWidget(self.label, 1)
            top.addWidget(self.edit)
            top.addLayout(self.corner)
            lay.addLayout(top)
            lay.addWidget(self.slider)
        else:
            lay = QHBoxLayout(self)
            lay.setSpacing(8)
            self.label.setFixedWidth(LABEL_WIDTH)
            lay.addWidget(self.label)
            lay.addWidget(self.slider, 1)
            lay.addWidget(self.edit)
        lay.setContentsMargins(0, 0, 0, 0)
        self.slider.valueEdited.connect(self._from_slider)
        self.edit.valueEdited.connect(self._from_field)
        self.slider.released.connect(self.released)
        self.edit.editingDone.connect(self.released)

    def _from_slider(self, v):
        self.edit.setValue(v)
        self.valueEdited.emit(v)

    def _from_field(self, v):
        self.slider.setValue(v)
        self.valueEdited.emit(v)

    def setRange(self, lo, hi):
        self.slider.setRange(lo, hi)
        if self.hard is True:
            self.edit.setRange(lo, hi)
        elif self.hard == "min":
            self.edit.setRange(lo, math.inf)

    def value(self):
        return self.edit.value()

    def setValue(self, v):
        self.slider.setValue(v)
        self.edit.setValue(v)

    def setMixed(self, mixed):
        self.slider.setMixed(mixed)
        self.edit.setMixed(mixed)

    def setMarker(self, v):
        self.slider.setMarker(v)


# -- limits -------------------------------------------------------------------------------------------------
class _LimitView(QWidget):
    """Shared state and dragging of the dial and the track. Values are SI."""
    edited = Signal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lower, self.upper, self.value, self.rest = -1.0, 1.0, None, None
        self.limited, self.at_limit, self.single = True, False, False
        self.unit = Unit("°", _DEG, 1, 1)
        self.bounds = (-math.inf, math.inf)
        self.active, self.hover, self.drag = None, None, False
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)

    def set_edge(self, side, v):
        v = min(max(v, self.bounds[0]), self.bounds[1])
        lo, hi = self.lower, self.upper
        if self.single:
            hi = max(v, 0.0)
        elif side == "lower":
            lo = min(v, hi)
        else:
            hi = max(v, lo)
        if (lo, hi) != (self.lower, self.upper):
            self.lower, self.upper = lo, hi
            self.update()
            self.edited.emit(lo, hi)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.limited:
            self.active = self.handle_at(e.position())
            self.drag = self.active is not None
            if self.drag:
                self.start_drag(e.position())
            self.update()

    def mouseMoveEvent(self, e):
        if self.drag:
            snap = (0.1 if e.modifiers() & Qt.ShiftModifier else 1.0) * self.snap()
            v = self.drag_value(e.position()) / self.unit.factor
            self.set_edge(self.active, round(round(v / snap) * snap, 6) * self.unit.factor)
        else:
            h = self.handle_at(e.position()) if self.limited else None
            if h != self.hover:
                self.hover = h
                self.setCursor(Qt.OpenHandCursor if h else Qt.ArrowCursor)
                self.update()

    def mouseReleaseEvent(self, _):
        self.drag = False
        self.end_drag()
        self.update()

    def leaveEvent(self, _):
        self.hover = None
        self.update()

    def start_drag(self, pos): ...
    def end_drag(self): ...

    def keyPressEvent(self, e):
        k = e.key()
        if self.limited and k == Qt.Key_Space and not self.single:
            self.active = "lower" if self.active == "upper" else "upper"
            self.update()
        elif self.limited and k in (Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Down):
            side = self.active = self.active or "upper"
            step = self.snap() * (10 if e.modifiers() & Qt.ShiftModifier else 1) * (1 if k in (Qt.Key_Right, Qt.Key_Up) else -1)
            v = (self.lower if side == "lower" else self.upper) / self.unit.factor
            self.set_edge(side, round(v + step, 6) * self.unit.factor)
            self.end_drag()
        else:
            super().keyPressEvent(e)

    def handle_look(self, side):
        """(fill, scale) of one handle."""
        lit = side in (self.hover, self.active if self.drag or self.hasFocus() else None)
        return color("accent"), 1.18 if lit else 1.0


class Dial(_LimitView):
    """Angle limits on a protractor: 0 is up, positive is clockwise."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(172, 172)
        self.setAccessibleName("Angle limits dial")

    radius = 60.0

    def snap(self):
        return 1.0

    @property
    def center(self):
        return QPointF(self.width() / 2, self.height() / 2)

    def point(self, deg, r):
        a = math.radians(deg)
        return self.center + QPointF(math.sin(a) * r, -math.cos(a) * r)

    def edges(self):
        lo, hi = self.lower / _DEG, self.upper / _DEG
        return (-hi, hi) if self.single else (lo, hi)

    def handle_pos(self, side) -> QPointF:
        """Handles sit just outside the allowed sector, so they stay apart for tiny ranges."""
        lo, hi = self.edges()
        off = math.degrees(8.5 / self.radius)
        return self.point(lo - off if side == "lower" else hi + off, self.radius)

    def handle_at(self, pos):
        d = {s: (self.handle_pos(s) - pos) for s in ("lower", "upper")}
        d = {s: math.hypot(v.x(), v.y()) for s, v in d.items()}
        s = min(d, key=d.get)
        return s if d[s] < 15 else None

    def _angle(self, pos):
        v = pos - self.center
        return math.degrees(math.atan2(v.x(), -v.y()))

    def start_drag(self, pos):
        lo, hi = self.edges()
        self._acc = lo if self.active == "lower" else hi
        self._last = self._angle(pos)

    def drag_value(self, pos):
        a = self._angle(pos)
        self._acc += (a - self._last + 180) % 360 - 180         # no jump when crossing +-180
        self._last = a
        v = max(-180.0, min(180.0, self._acc))
        return math.radians(-v if self.single and self.active == "lower" else v)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c, r, on = self.center, self.radius, self.isEnabled()
        ring = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
        small = QFont(self.font())
        small.setPixelSize(10)
        p.setFont(small)
        p.setPen(Qt.NoPen)
        p.setBrush(color("field"))
        p.drawEllipse(c, r, r)
        for d in range(-180, 180, 15):
            major = d % 45 == 0
            p.setPen(QPen(color("muted", .9 if major else .45), 1.2 if major else 1))
            p.drawLine(self.point(d, r - (9 if major else 6)), self.point(d, r - 3.5))
        p.setPen(color("muted"))
        for d in (0, 90, 180, -90):
            q = self.point(d, r + 17)
            p.drawText(QRectF(q.x() - 16, q.y() - 7, 32, 14), Qt.AlignCenter, ("±180" if d == 180 else str(d)) + "°")
        lo, hi = self.edges()
        live = self.limited and on
        p.setPen(QPen(color("border"), 3))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(ring)
        if self.limited:
            start, span = round((90 - lo) * 16), round(-(hi - lo) * 16)
            p.setPen(Qt.NoPen)
            p.setBrush(color("accent" if live else "disabled", .20))
            inner = ring.adjusted(3, 3, -3, -3)
            p.drawEllipse(inner) if hi - lo >= 360 else p.drawPie(inner, start, span)
            pen = QPen(color("accent" if live else "disabled"), 4)
            pen.setCapStyle(Qt.FlatCap)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawArc(ring, start, span)
            p.setPen(QPen(color("accent" if live else "disabled", .8), 1.4))
            for d in (lo, hi):
                p.drawLine(c, self.point(d, r))
        if self.rest is not None:
            q = self.point(self.rest / _DEG, r - 15)
            p.save()
            p.translate(q)
            p.rotate(45)
            p.setPen(QPen(color("text"), 1.3))
            p.setBrush(color("field"))
            p.drawRect(QRectF(-3, -3, 6, 6))
            p.restore()
        if self.value is not None:
            tint = color("warning" if self.at_limit else "text" if on else "disabled")
            pen = QPen(tint, 2.4)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawLine(c, self.point(self.value / _DEG, r - 11))
            p.setPen(QPen(color("field"), 2))
            p.setBrush(tint)
            p.drawEllipse(c, 5, 5)
        if self.limited:
            for side in ("lower", "upper"):
                fill, k = self.handle_look(side)
                p.setPen(QPen(color("panel"), 2))
                p.setBrush(fill if live else color("disabled"))
                p.drawEllipse(self.handle_pos(side), 7 * k, 7 * k)
                if self.hasFocus() and side == (self.active or "upper"):
                    p.setPen(QPen(color("text"), 1.5))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(self.handle_pos(side), 9.5, 9.5)


def nice_step(span: float, count: int) -> float:
    raw = max(span, 1e-12) / max(1, count)
    base = 10 ** math.floor(math.log10(raw))
    return next(base * m for m in (1, 2, 2.5, 5, 10) if base * m >= raw * .999)


class Track(_LimitView):
    """Limits on a ruler, for distances and for joints that turn more than half a revolution."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(68)
        self.setMinimumWidth(160)
        self.setAccessibleName("Limits ruler")
        self.view = (-1e6, 1e6)         # far too wide, so the first paint fits it

    def snap(self):
        lo, hi = self.view
        per_pixel = (hi - lo) / self.unit.factor / max(1, self.width() - 40)
        return 10 ** math.ceil(math.log10(max(per_pixel, 1e-9)) - .3)

    def fit(self):
        if self.drag:
            return
        values = [self.lower, self.upper] if self.limited else [0.0]
        values += [v for v in (self.value, self.rest) if v is not None]
        lo, hi = min(values), max(values)
        cur_lo, cur_hi = self.view
        span = max(hi - lo, 20 * self.unit.factor * (self.unit.step or 1))
        used = hi - lo
        # keep a comfortable view; refit only when something leaves it or it is far too wide
        if lo < cur_lo + .04 * (cur_hi - cur_lo) or hi > cur_hi - .04 * (cur_hi - cur_lo) or cur_hi - cur_lo > 2.6 * span:
            pad = span * .3
            lo, hi = lo - pad, hi + pad
            if self.bounds[0] > -math.inf:
                lo = max(lo, self.bounds[0] - .06 * (hi - lo))
            self.view = (lo, hi)

    def end_drag(self):
        self.fit()

    def x(self, v):
        lo, hi = self.view
        return 20 + (v - lo) / ((hi - lo) or 1) * (self.width() - 40)

    def handle_pos(self, side) -> QPointF:
        return QPointF(self.x(self.lower) - 8 if side == "lower" else self.x(self.upper) + 8, 30)

    def handle_at(self, pos):
        d = {s: abs(self.handle_pos(s).x() - pos.x()) for s in ("lower", "upper")}
        s = min(d, key=d.get)
        return s if d[s] < 13 and 12 < pos.y() < 48 else None

    def start_drag(self, pos):
        self._grab = pos.x() - self.x(self.lower if self.active == "lower" else self.upper)

    def drag_value(self, pos):
        lo, hi = self.view
        return lo + min(max((pos.x() - self._grab - 20) / max(1, self.width() - 40), 0), 1) * (hi - lo)

    def paintEvent(self, _):
        self.fit()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        on = self.isEnabled()
        live = on and self.limited
        y, u = 30, self.unit
        small = QFont(self.font())
        small.setPixelSize(10)
        p.setFont(small)
        p.setPen(Qt.NoPen)
        p.setBrush(color("border"))
        p.drawRoundedRect(QRectF(8, y - 2, self.width() - 16, 4), 2, 2)
        lo, hi = self.view[0] / u.factor, self.view[1] / u.factor
        step = nice_step(hi - lo, max(2, (self.width() - 40) // 52))
        for i in range(math.ceil(lo / step), math.floor(hi / step) + 1):
            x = self.x(i * step * u.factor)
            p.setPen(QPen(color("muted", .7), 1))
            p.drawLine(QPointF(x, y + 9), QPointF(x, y + 13))
            p.setPen(color("muted"))
            p.drawText(QRectF(x - 30, y + 14, 60, 14), Qt.AlignCenter, format_number(i * step, 6))
        if self.limited:
            a, b = self.x(self.lower), self.x(self.upper)
            p.setPen(Qt.NoPen)
            p.setBrush(color("accent" if live else "disabled", .20))
            p.drawRect(QRectF(a, y - 9, b - a, 18))
            p.setBrush(color("accent" if live else "disabled"))
            p.drawRect(QRectF(a, y - 2, b - a, 4))
            for v in (a, b):
                p.drawRect(QRectF(v - .75, y - 9, 1.5, 18))
        if self.rest is not None:
            p.save()
            p.translate(self.x(self.rest), y)
            p.rotate(45)
            p.setPen(QPen(color("text"), 1.3))
            p.setBrush(color("field"))
            p.drawRect(QRectF(-3.2, -3.2, 6.4, 6.4))
            p.restore()
        if self.value is not None:
            x = min(max(self.x(self.value), 6), self.width() - 6)
            tint = color("warning" if self.at_limit else "text" if on else "disabled")
            p.setPen(QPen(tint, 2))
            p.drawLine(QPointF(x, y - 13), QPointF(x, y + 7))
            path = QPainterPath(QPointF(x, y - 11))
            path.lineTo(x - 5, y - 19)
            path.lineTo(x + 5, y - 19)
            path.closeSubpath()
            p.fillPath(path, tint)
        if self.limited:
            for side in ("lower", "upper"):
                fill, k = self.handle_look(side)
                q = self.handle_pos(side)
                p.setPen(QPen(color("panel"), 2))
                p.setBrush(fill if live else color("disabled"))
                p.drawRoundedRect(QRectF(q.x() - 6 * k, y - 11 * k, 12 * k, 22 * k), 5, 5)
                if self.hasFocus() and side == (self.active or "upper"):
                    p.setPen(QPen(color("text"), 1.5))
                    p.setBrush(Qt.NoBrush)
                    p.drawRoundedRect(QRectF(q.x() - 8, y - 13, 16, 26), 6, 6)


class RangeEdit(QWidget):
    """Visual editor for a lower and upper limit with the current value shown in place.

    Angles use a dial, distances (and angles beyond +-180 degrees) a ruler. Drag the handles, or focus the
    drawing and use the arrow keys (Space switches handle, Shift = 10x).
    """
    rangeEdited = Signal(float, float)          # SI

    def __init__(self, kind="angle", length_unit="mm", single=False, minimum=-math.inf, tip="", names=None, parent=None):
        super().__init__(parent)
        names = names or ("Lower", "Cone angle" if single else "Upper")
        self.kind, self.length_unit, self.single, self.minimum = kind, length_unit, single, minimum
        self._limited, self._lower, self._upper = True, -1.0, 1.0
        self.dial, self.track = Dial(), Track()
        self.lower_edit = QuantityEdit(kind, minimum=minimum, tip=tip, length_unit=length_unit)
        self.upper_edit = QuantityEdit(kind, minimum=0.0 if single else minimum, tip=tip, length_unit=length_unit)
        self.now = QLabel("–")
        self.now.setToolTip("Current value of the joint")
        self.labels = [QLabel(t) for t in (*names, "Now")]
        for q in self.labels:
            q.setProperty("muted", "true")
        self.lower_edit.field.setAccessibleName("Lower limit")
        self.upper_edit.field.setAccessibleName("Upper limit")
        self.setToolTip(tip)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(3)
        self._round = None
        for v in (self.dial, self.track):
            v.single = single
            v.bounds = (minimum, math.inf)
            v.edited.connect(self._from_view)
        self.lower_edit.valueEdited.connect(lambda v: self._typed("lower", v))
        self.upper_edit.valueEdited.connect(lambda v: self._typed("upper", v))
        self._arrange()
        self._sync()

    def view(self) -> _LimitView:
        return self.dial if self._round else self.track

    def _arrange(self):
        rnd = self.kind == "angle" and max(abs(self._lower), abs(self._upper)) <= math.pi + 1e-6
        if rnd == self._round or self.dial.drag or self.track.drag:
            return
        self._round = rnd
        while self.grid.count():
            self.grid.takeAt(0)
        lo, hi, now = self.labels
        if rnd:
            self.grid.addWidget(self.dial, 0, 0, 7, 1)
            items = [lo, self.lower_edit, hi, self.upper_edit, now, self.now]
            if self.single:
                items = items[2:]
            for i, w in enumerate(items):
                self.grid.addWidget(w, i, 1)
            self.grid.setRowStretch(6, 1)
            self.grid.setColumnStretch(0, 0)
            self.grid.setColumnStretch(1, 1)
            self.grid.setColumnStretch(2, 0)
        else:
            self.grid.addWidget(self.track, 0, 0, 1, 3)
            for i, (q, w) in enumerate(((lo, self.lower_edit), (now, self.now), (hi, self.upper_edit))):
                self.grid.addWidget(q, 1, i)
                self.grid.addWidget(w, 2, i)
            self.grid.setRowStretch(6, 0)
            for i in range(3):
                self.grid.setColumnStretch(i, 1)
        self.dial.setVisible(rnd)
        self.track.setVisible(not rnd)
        lo.setVisible(not self.single)
        self.lower_edit.setVisible(not self.single)

    def _sync(self):
        u = unit_for(self.kind, self.length_unit)
        for v in (self.dial, self.track):
            v.unit, v.limited = u, self._limited
            v.lower, v.upper = self._lower, self._upper
            v.update()
        self.lower_edit.setValue(self._lower)
        self.upper_edit.setValue(self._upper)
        self.lower_edit.setEnabled(self._limited)
        self.upper_edit.setEnabled(self._limited)

    def _from_view(self, lo, hi):
        self._lower, self._upper = lo, hi
        self._sync()
        self.rangeEdited.emit(lo, hi)

    def _typed(self, side, v):
        """A typed limit pushes the other one along instead of being refused."""
        lo, hi = (v, max(v, self._upper)) if side == "lower" else (min(v, self._lower), v)
        self._lower, self._upper = lo, hi
        self._arrange()
        self._sync()
        self.rangeEdited.emit(lo, hi)

    def range(self):
        return self._lower, self._upper

    def setRange(self, lower, upper):
        if (lower, upper) != (self._lower, self._upper):
            self._lower, self._upper = lower, upper
            self._arrange()
            self._sync()

    def setLimited(self, on: bool):
        if on != self._limited:
            self._limited = on
            self._sync()

    def setLengthUnit(self, unit):
        if unit != self.length_unit:
            self.length_unit = unit
            self.lower_edit.setLengthUnit(unit)
            self.upper_edit.setLengthUnit(unit)
            self._sync()

    def setRest(self, rest):
        for v in (self.dial, self.track):
            if v.rest != rest:
                v.rest = rest
                v.update()

    def setValue(self, value, at_limit=False):
        """Live value; None when unknown."""
        text = "–" if value is None else format_quantity(value, self.kind, self.length_unit, 1)
        if text != self.now.text():
            self.now.setText(text)
        for v in (self.dial, self.track):
            if (v.value, v.at_limit) != (value, at_limit):
                v.value, v.at_limit = value, at_limit
                v.update()


# -- containers and small parts --------------------------------------------------------------------------
class _SectionHeader(QAbstractButton):
    def __init__(self, title):
        super().__init__()
        self.setText(title)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.TabFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self):
        return QSize(100, 32)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Left, Qt.Key_Right):
            if self.isChecked() != (e.key() == Qt.Key_Right):
                self.click()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        y = self.height() / 2
        p.setPen(QPen(color("text" if self.underMouse() else "muted"), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        pts = [(1, y - 2), (5, y + 2), (9, y - 2)] if self.isChecked() else [(3, y - 4), (7, y), (3, y + 4)]
        p.drawPolyline([QPointF(*q) for q in pts])
        f = QFont(self.font())
        f.setWeight(QFont.DemiBold)
        p.setFont(f)
        p.setPen(color("text"))
        p.drawText(self.rect().adjusted(18, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        if self.hasFocus():
            w = p.fontMetrics().horizontalAdvance(self.text())
            _focus_ring(p, QRectF(13.5, 5, w + 9, self.height() - 10), 4)


class Section(QWidget):
    """Collapsible group with a hairline above. ``corner`` holds widgets at the right of the title."""
    toggled = Signal(bool)

    def __init__(self, title, expanded=True, parent=None):
        super().__init__(parent)
        self.header = _SectionHeader(title)
        self.header.setChecked(expanded)
        self.body = QWidget()
        self.layout_ = QVBoxLayout(self.body)
        self.layout_.setContentsMargins(0, 2, 0, 12)
        self.layout_.setSpacing(8)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 0)
        lay.setSpacing(0)
        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(self.header, 1)
        self.corner = QHBoxLayout()
        self.corner.setSpacing(4)
        head.addLayout(self.corner)
        lay.addLayout(head)
        lay.addWidget(self.body)
        self.body.setVisible(expanded)
        self.header.toggled.connect(self._toggle)

    def _toggle(self, on):
        self.body.setVisible(on)
        self.toggled.emit(on)

    def isExpanded(self):
        return self.header.isChecked()

    def setExpanded(self, on):
        self.header.setChecked(on)

    def add(self, w):
        self.layout_.addLayout(w) if isinstance(w, QLayout) else self.layout_.addWidget(w)
        return w

    def paintEvent(self, _):
        QPainter(self).fillRect(0, 0, self.width(), 1, color("border"))


class Row(QWidget):
    """Muted label on the left, any control on the right."""

    def __init__(self, label, widget, tip="", stretch=True, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.label = QLabel(label)
        self.label.setProperty("muted", "true")
        if stretch:
            self.label.setFixedWidth(LABEL_WIDTH)
            lay.addWidget(self.label)
            lay.addWidget(widget, 1)
        else:
            lay.addWidget(self.label, 1)
            lay.addWidget(widget)
        self.widget = widget
        widget.setAccessibleName(label)
        self.setToolTip(tip)
        if tip and not widget.toolTip():
            widget.setToolTip(tip)

    def mousePressEvent(self, e):
        if isinstance(self.widget, Toggle) and self.widget.isEnabled() and e.button() == Qt.LeftButton:
            self.widget.click()


class Combo(QComboBox):
    """Combo box fed with (data, text[, icon name]) and never changed by scrolling past it."""
    picked = Signal(object)

    def __init__(self, tip="", parent=None):
        super().__init__(parent)
        self._items = None
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(5)
        self.setToolTip(tip)
        self.activated.connect(lambda i: self.picked.emit(self.itemData(i)))

    def sync(self, items, current, placeholder="Mixed"):
        items = [tuple(i) for i in items]
        if items != self._items:
            self._items = items
            self.clear()
            for data, text, *ic in items:
                self.addItem(icon(ic[0], "muted") if ic else self.itemIcon(-1), text, data)
        i = next((n for n, it in enumerate(items) if it[0] == current), -1)
        self.setPlaceholderText(placeholder)
        if i != self.currentIndex():
            self.setCurrentIndex(i)

    def wheelEvent(self, e):
        e.ignore()


SWATCHES = ("#5c94d9", "#4fb3bf", "#59b38c", "#8fbf5a", "#e0b84c", "#e08a4c", "#d9625c", "#cf6fa3",
            "#9179d6", "#a98467", "#e6e8eb", "#9aa3ad", "#5b646f", "#2f353d")


class ColorButton(QAbstractButton):
    """Shows a colour; opens a small palette. Emits [r, g, b, a] in 0..1."""
    picked = Signal(object)

    def __init__(self, tip="Colour", parent=None):
        super().__init__(parent)
        self.setFixedSize(28, 28)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self._rgba, self._mixed = [.5, .5, .5, 1.0], False
        self.clicked.connect(self._open)

    def setValue(self, rgba, mixed=False):
        if (list(rgba), mixed) != (self._rgba, self._mixed):
            self._rgba, self._mixed = list(rgba), mixed
            self.update()

    def pick(self, c: QColor):
        """Opacity is kept, except when the colour itself carries one."""
        a = c.alphaF() if c.alpha() < 255 else self._rgba[3] if len(self._rgba) > 3 else 1.0
        self.picked.emit([c.redF(), c.greenF(), c.blueF(), a])

    def _open(self):
        m = QMenu(self)
        box = QWidget()
        g = QGridLayout(box)
        g.setContentsMargins(6, 6, 6, 6)
        g.setSpacing(4)
        for i, h in enumerate(SWATCHES):
            b = ColorButton(h)
            b.clicked.disconnect()
            b.setFixedSize(26, 26)
            c = QColor(h)
            b.setValue([c.redF(), c.greenF(), c.blueF(), 1.0])
            b.clicked.connect(lambda _=False, c=c: (m.close(), self.pick(c)))
            g.addWidget(b, i // 7, i % 7)
        a = QWidgetAction(m)
        a.setDefaultWidget(box)
        m.addAction(a)
        m.addAction("More colours…", self._dialog)
        m.exec(self.mapToGlobal(QPoint(0, self.height() + 2)))
        m.deleteLater()

    def _dialog(self):
        start = QColor.fromRgbF(*self._rgba[:3], self._rgba[3] if len(self._rgba) > 3 else 1)
        c = QColorDialog.getColor(start, self.window(), "Part colour", QColorDialog.ShowAlphaChannel)
        if c.isValid():
            self.picked.emit([c.redF(), c.greenF(), c.blueF(), c.alphaF()])

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(3.5, 3.5, -3.5, -3.5)
        p.setPen(QPen(color("muted" if self.underMouse() else "border"), 1))
        p.setBrush(QColor.fromRgbF(*self._rgba[:3]) if not self._mixed else color("raised"))
        p.drawRoundedRect(r, 5, 5)
        if self._mixed:
            p.setPen(color("muted"))
            p.drawText(r, Qt.AlignCenter, "…")
        if self.hasFocus():
            _focus_ring(p, QRectF(self.rect()).adjusted(1, 1, -1, -1), 7)


class Chip(QAbstractButton):
    """Rounded button for presets and quantities. ``removable`` shows a cross while hovered or focused."""
    removed = Signal()

    def __init__(self, text, checkable=False, removable=False, swatch=None, parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(checkable)
        self.removable, self.swatch = removable, swatch
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setMouseTracking(True)

    def sizeHint(self):
        w = self.fontMetrics().horizontalAdvance(self.text()) + 22 + (16 if self.removable else 0) + (12 if self.swatch else 0)
        return QSize(min(w, 270), 26)

    def cross_rect(self) -> QRect:
        return QRect(self.width() - 22, 3, 20, 20)

    def mousePressEvent(self, e):
        if self.removable and e.button() == Qt.LeftButton and self.cross_rect().contains(e.position().toPoint()):
            self.removed.emit()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        super().mouseMoveEvent(e)
        self.update()

    def keyPressEvent(self, e):
        if self.removable and e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.removed.emit()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        on, hot = self.isChecked(), self.underMouse() and self.isEnabled()
        p.setPen(QPen(color("accent" if on or self.hasFocus() else "border"), 1.5 if self.hasFocus() else 1))
        p.setBrush(color("border" if self.isDown() else "accent_soft" if on else "hover" if hot else "raised"))
        p.drawRoundedRect(r, 13, 13)
        x = 11
        if self.swatch:
            p.setPen(QPen(color(self.swatch() if callable(self.swatch) else self.swatch), 2.5, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(x, 13), QPointF(x + 7, 13))
            x += 12
        p.setPen(color("text" if self.isEnabled() else "disabled"))
        right = 24 if self.removable else 8
        area = QRectF(x, 0, self.width() - x - right, self.height())
        p.drawText(area, Qt.AlignVCenter | Qt.AlignLeft, self.fontMetrics().elidedText(self.text(), Qt.ElideRight, int(area.width()) + 2))
        if self.removable:
            c = QRectF(self.cross_rect()).center()
            over = hot and self.cross_rect().contains(self.mapFromGlobal(self.cursor().pos()))
            p.setPen(QPen(color("danger" if over else "muted", 1 if hot or self.hasFocus() else .55), 1.4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(c + QPointF(-3, -3), c + QPointF(3, 3))
            p.drawLine(c + QPointF(-3, 3), c + QPointF(3, -3))


class FlowLayout(QLayout):
    """Left to right, wrapping."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self._items = []
        self.setContentsMargins(0, 0, 0, 0)
        self._gap = spacing

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._place(QRect(0, 0, w, 0), False)

    def setGeometry(self, r):
        super().setGeometry(r)
        self._place(r, True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QSize()
        for i in self._items:
            s = s.expandedTo(i.minimumSize())
        return s

    def _place(self, r, apply):
        x, y, line = r.x(), r.y(), 0
        for i in self._items:
            if i.isEmpty():
                continue
            s = i.sizeHint()
            if x > r.x() and x + s.width() > r.x() + r.width():
                x, y, line = r.x(), y + line + self._gap, 0
            if apply:
                i.setGeometry(QRect(QPoint(x, y), QSize(min(s.width(), r.width()), s.height())))
            x += s.width() + self._gap
            line = max(line, s.height())
        return y + line - r.y()


class Flow(QWidget):
    """Widget around FlowLayout that reports its wrapped height to box layouts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.flow = FlowLayout(self)
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def add(self, w):
        self.flow.addWidget(w)
        return w

    def resizeEvent(self, e):
        super().resizeEvent(e)
        h = self.flow.heightForWidth(self.width())
        if h != self.minimumHeight():
            self.setMinimumHeight(h)


class Tag(QWidget):
    """Tiny status pill: icon-like dot plus text, in a status colour."""

    def __init__(self, text="", token="muted", parent=None):
        super().__init__(parent)
        self._text, self._token = text, token
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set(self, text, token="muted"):
        if (text, token) != (self._text, self._token):
            self._text, self._token = text, token
            self.updateGeometry()
            self.update()

    def text(self):
        return self._text

    def _font(self):
        f = QFont(self.font())
        f.setPixelSize(11)
        return f

    def sizeHint(self):
        from PySide6.QtGui import QFontMetrics
        return QSize(QFontMetrics(self._font()).horizontalAdvance(self._text) + 25 if self._text else 0, 20)

    def paintEvent(self, _):
        if not self._text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(color(self._token, .16))
        p.drawRoundedRect(QRectF(self.rect()), 10, 10)
        p.setBrush(color(self._token))
        p.drawEllipse(QPointF(10, 10), 3, 3)
        p.setFont(self._font())
        p.setPen(color("text"))
        p.drawText(self.rect().adjusted(17, 0, 0, 0), Qt.AlignVCenter | Qt.AlignLeft, self._text)


class Note(QLabel):
    """Wrapped, muted explanation."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setWordWrap(True)
        self.setProperty("muted", "true")


class Banner(QFrame):
    """Highlighted box with a message and optional buttons."""

    def __init__(self, text, buttons=(), parent=None):
        """buttons: [(text, icon name, tip, callback)]"""
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(11, 9, 11, 10)
        lay.setSpacing(8)
        self.label = QLabel(text)
        self.label.setWordWrap(True)
        lay.addWidget(self.label)
        self.buttons = []
        if buttons:
            row = QHBoxLayout()
            row.setSpacing(6)
            for t, ic, tip, cb in buttons:
                b = button(t, cb, ic, tip)
                row.addWidget(b)
                self.buttons.append(b)
            row.addStretch(1)
            lay.addLayout(row)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(color("accent", .35), 1))
        p.setBrush(color("accent_soft"))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 7, 7)


class EmptyState(QWidget):
    def __init__(self, icon_name, title, text, parent=None):
        super().__init__(parent)
        self.icon_name = icon_name
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 18, 14, 18)
        lay.setSpacing(6)
        self.art = QLabel()
        self.art.setAlignment(Qt.AlignCenter)
        self.title = QLabel(title)
        self.title.setProperty("heading", "true")
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setWordWrap(True)
        self.text = Note(text)
        self.text.setAlignment(Qt.AlignCenter)
        for w in (self.art, self.title, self.text):
            lay.addWidget(w)
        self._tint()

    def _tint(self):
        self._drawn = COLORS["muted"]
        self.art.setPixmap(icon(self.icon_name, "muted").pixmap(QSize(32, 32)))

    def paintEvent(self, e):
        if self._drawn != COLORS["muted"]:
            self._tint()


def button(text, slot=None, icon_name=None, tip="", flat=False, danger=False, primary=False) -> QPushButton:
    b = QPushButton(text)
    if icon_name:
        b.setIcon(icon(icon_name, "danger" if danger else "accent_text" if primary else None))
    b.setToolTip(tip)
    b.setAutoDefault(False)
    for name, on in (("flat", flat), ("danger", danger), ("primary", primary)):
        if on:
            b.setProperty(name, "true")
    if slot:
        b.clicked.connect(lambda _=False: slot())
    return b


def tool_button(icon_name, slot=None, tip="", token=None, checkable=False) -> QToolButton:
    b = QToolButton()
    b.setIcon(icon(icon_name, token))
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setCheckable(checkable)
    b.setFocusPolicy(Qt.StrongFocus)
    b.setFixedSize(28, 28)
    if slot:
        b.clicked.connect(lambda checked=False: slot(checked) if checkable else slot())
    return b


class LinkRow(QAbstractButton):
    """Clickable list line: icon, name, muted detail."""

    def __init__(self, icon_name, text, detail="", tip="", parent=None):
        super().__init__(parent)
        self.setText(text)
        self.icon_name, self.detail = icon_name, detail
        self.setFixedHeight(28)
        self.setToolTip(tip)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self):
        return QSize(120, 28)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        if self.underMouse() or self.isDown():
            p.setPen(Qt.NoPen)
            p.setBrush(color("hover"))
            p.drawRoundedRect(r, 5, 5)
        icon(self.icon_name, "muted").paint(p, QRect(5, 6, 16, 16))
        fm = self.fontMetrics()
        dw = min(fm.horizontalAdvance(self.detail), self.width() // 2)
        p.setPen(color("muted"))
        p.drawText(QRectF(self.width() - dw - 8, 0, dw + 2, 28), Qt.AlignVCenter | Qt.AlignRight,
                   fm.elidedText(self.detail, Qt.ElideRight, dw + 1))
        p.setPen(color("text"))
        p.drawText(QRectF(28, 0, self.width() - dw - 46, 28), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(self.text(), Qt.ElideRight, self.width() - dw - 46))
        if self.hasFocus():
            _focus_ring(p, r, 5)


class Facts(QWidget):
    """Two-column read-only list: muted names, values on the right. ``set`` is cheap when nothing changed."""

    def __init__(self, names, parent=None):
        super().__init__(parent)
        g = QGridLayout(self)
        g.setContentsMargins(0, 0, 0, 0)
        g.setVerticalSpacing(5)
        g.setColumnStretch(1, 1)
        self.values = {}
        for i, n in enumerate(names):
            a, b = QLabel(n), QLabel("–")
            a.setProperty("muted", "true")
            b.setAlignment(Qt.AlignRight)
            b.setTextInteractionFlags(Qt.TextSelectableByMouse)
            g.addWidget(a, i, 0)
            g.addWidget(b, i, 1)
            self.values[n] = b

    def set(self, name, text):
        q = self.values.get(name)
        if q is not None and q.text() != text:
            q.setText(text)


def clear_layout(lay):
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget()
        if w:
            w.blockSignals(True)
            w.hide()
            w.setParent(None)
            w.deleteLater()
        elif item.layout():
            clear_layout(item.layout())
            item.layout().deleteLater()


class Panel(QWidget):
    """Base of the side panels: scrolling, detail level, and rebuild-on-structure / refresh-on-value.

    Subclasses implement ``structure()`` (hashable; a change rebuilds), ``build()`` (fill ``self.content``,
    registering updaters with ``bind``) and optionally ``live()`` (at most 15 times a second while visible).
    """
    LIVE_MS = 66

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.mode = "balanced"
        self._binders: list = []
        self._structure = None
        self._stale = False
        self._folds: dict[str, bool] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.outer = outer
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        self.holder = QWidget()
        self.content = QVBoxLayout(self.holder)
        self.content.setContentsMargins(12, 8, 12, 14)
        self.content.setSpacing(8)
        self.scroll.setWidget(self.holder)
        outer.addWidget(self.scroll, 1)
        self.setMinimumWidth(280)
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(self.LIVE_MS)
        self._live_timer.timeout.connect(self._live_tick)
        session.scene_changed.connect(self.sync)
        session.transform_changed.connect(self.sync)
        session.selection_changed.connect(self.sync)
        session.state_changed.connect(self.sync)
        session.frame.connect(self._on_frame)

    # -- to override
    def structure(self):
        return None

    def build(self): ...
    def live(self): ...

    # -- helpers for subclasses
    @property
    def scene(self):
        return self.session.scene

    @property
    def unit(self) -> str:
        return self.session.scene.world.length_unit

    def at_least(self, mode: str) -> bool:
        return MODES.index(self.mode) >= MODES.index(mode)

    def bind(self, fn):
        """``fn`` runs now-ish and after every change of the document."""
        self._binders.append(fn)
        return fn

    def section(self, title, expanded=True, layout=None) -> Section:
        """A section that remembers whether the user folded it."""
        s = Section(title, self._folds.get(title, expanded))
        s.toggled.connect(lambda on: self._folds.__setitem__(title, on))
        (self.content if layout is None else layout).addWidget(s)
        return s

    # -- machinery
    def set_mode(self, mode: str):
        if mode not in MODES:
            raise ValueError(mode)
        if mode != self.mode:
            self.mode = mode
            self.sync()

    def sync(self):
        if not self.isVisible() and self._structure is not None:
            self._stale = True
            return
        self.refresh()

    def refresh(self):
        """Bring the panel up to date now, even when hidden."""
        self._stale = False
        new = (self.mode, self.unit, self.structure())
        if new != self._structure:
            self._structure = new
            self._rebuild()
        for fn in self._binders:
            fn()
        self.live()

    def _rebuild(self):
        focus = self.focusWidget() if self.isAncestorOf(self.focusWidget() or self) else None
        order = [w for w in self.holder.findChildren(QWidget) if w.focusPolicy() & Qt.TabFocus]
        key = None
        if focus in order and focus.hasFocus():
            same = [w for w in order if (type(w), w.accessibleName()) == (type(focus), focus.accessibleName())]
            key = (type(focus), focus.accessibleName(), same.index(focus))
        bar = self.scroll.verticalScrollBar()
        at = bar.value()
        self.setUpdatesEnabled(False)
        self._binders.clear()
        clear_layout(self.content)
        self.build()
        self.content.addStretch(1)
        for _ in range(2):              # settle nested layouts now, or one frame shows everything squashed
            QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        self.setUpdatesEnabled(True)
        if key:
            same = [w for w in self.holder.findChildren(QWidget) if (type(w), w.accessibleName()) == key[:2]
                    and w.focusPolicy() & Qt.TabFocus]
            if key[2] < len(same):
                same[key[2]].setFocus()
        QTimer.singleShot(0, bar, lambda: bar.setValue(at))

    def showEvent(self, e):
        super().showEvent(e)
        if self._stale or self._structure is None:
            self.refresh()

    def _on_frame(self):
        if self.isVisible() and not self._live_timer.isActive():
            self._live_timer.start()

    def _live_tick(self):
        if self.isVisible():
            self.live()
