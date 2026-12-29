"""Things that float over the 3D view: toasts, the "paused" banner and the view buttons."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout, QWidget

from . import icons
from .theme import COLORS, icon

MARGIN = 12
CUBE = 112


class IconLabel(QLabel):
    """A label showing a themed icon that follows theme changes."""

    def __init__(self, name: str, size: int = 18, color: str = "text", parent=None):
        super().__init__(parent)
        self._spec = (name, size, color)
        self.setFixedSize(size, size)
        self._draw()

    def set_icon(self, name: str, color: str | None = None):
        self._spec = (name, self._spec[1], color or self._spec[2])
        self._draw()

    def _draw(self):
        name, size, color = self._spec
        main = COLORS.get(color, color)
        accent = COLORS["accent"] if color == "text" else main
        self.setPixmap(icons.pixmap(name, size, main, accent, max(1.0, self.devicePixelRatioF())))

    def changeEvent(self, e):
        if e.type() == QEvent.StyleChange:
            self._draw()
        super().changeEvent(e)


def label(text="", *, muted=False, heading=False, title=False, wrap=False) -> QLabel:
    w = QLabel(text)
    for name, on in (("muted", muted), ("heading", heading), ("title", title)):
        if on:
            w.setProperty(name, True)
    w.setWordWrap(wrap)
    return w


def tool_button(action=None, *, icon_name=None, tip="", size=18) -> QToolButton:
    b = QToolButton()
    if action is not None:
        b.setDefaultAction(action)
    if icon_name:
        b.setIcon(icon(icon_name))
    if tip:
        b.setToolTip(tip)
        b.setAccessibleName(tip)
    b.setIconSize(QSize(size, size))
    b.setAutoRaise(True)
    return b


class Toast(QFrame):
    closed = Signal(object)
    DURATION = {"info": 4500, "ok": 4000, "warning": 9000, "error": 14000}

    def __init__(self, level: str, text: str, actions=(), sticky=False, parent=None):
        super().__init__(parent)
        self.setObjectName("Toast")
        self.level, self.text = level, text
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 8, 8)
        row.setSpacing(9)
        color = {"info": "accent", "ok": "ok", "warning": "warning", "error": "danger"}[level]
        row.addWidget(IconLabel({"ok": "check"}.get(level, level), 18, color), 0, Qt.AlignTop)
        self._label = label(text, wrap=True)
        self._label.setTextFormat(Qt.PlainText)
        self._label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(self._label, 1)
        for title, slot in actions:
            b = QPushButton(title)
            b.clicked.connect(slot)
            b.clicked.connect(self.dismiss)
            row.addWidget(b)
        x = tool_button(icon_name="close", tip="Dismiss", size=14)
        x.clicked.connect(self.dismiss)
        row.addWidget(x, 0, Qt.AlignTop)
        self._timer = QTimer(self, singleShot=True, interval=self.DURATION[level])
        self._timer.timeout.connect(self.dismiss)
        self.sticky = sticky
        self.renew()

    def renew(self):
        if not self.sticky:
            self._timer.start()

    def enterEvent(self, e):
        self._timer.stop()

    def leaveEvent(self, e):
        self.renew()

    def dismiss(self):
        self._timer.stop()
        self.closed.emit(self)

    def fit(self, width: int):
        self.setFixedWidth(width)
        self.setFixedHeight(max(self.layout().totalHeightForWidth(width), self.layout().minimumSize().height()))


class StatePill(QFrame):
    """Shown while the simulation is on but paused: explains why nothing moves, and what to do."""
    continue_clicked = Signal()
    off_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 6, 8, 6)
        row.setSpacing(8)
        self.text = label("", muted=True)
        row.addWidget(self.text)
        for title, tip, sig in (
            ("Continue", "Let time run again (Shift+Space)", self.continue_clicked),
            ("Turn off", "Keep the parts where they are now and edit them (Space)", self.off_clicked),
        ):
            b = QPushButton(title)
            b.setToolTip(tip)
            b.clicked.connect(sig)
            row.addWidget(b)
        self.hide()


class Workspace(QWidget):
    """Holds the viewport edge to edge and positions whatever floats on top of it."""

    def __init__(self, viewport: QWidget, parent=None):
        super().__init__(parent)
        self.viewport = viewport
        viewport.setParent(self)
        self.setMinimumSize(320, 200)
        self.toasts: list[Toast] = []
        self.pill = StatePill(self)
        self.view_bar = QFrame(self)
        self.view_bar.setObjectName("Card")
        self.view_layout = QHBoxLayout(self.view_bar)
        self.view_layout.setContentsMargins(4, 4, 4, 4)
        self.view_layout.setSpacing(2)
        self.cards: list[QWidget] = []          # docked top left, one visible at a time
        self.centre: QWidget | None = None      # welcome

    def add_card(self, card: QWidget):
        card.setParent(self)
        card.hide()
        card.installEventFilter(self)
        self.cards.append(card)

    def set_centre(self, w: QWidget):
        w.setParent(self)
        w.installEventFilter(self)
        self.centre = w

    def eventFilter(self, obj, e):
        if e.type() in (QEvent.LayoutRequest, QEvent.Show):
            QTimer.singleShot(0, self, self.arrange)
        return False

    def resizeEvent(self, e):
        self.viewport.setGeometry(self.rect())
        self.arrange()

    def arrange(self):
        w, h = self.width(), self.height()
        self.view_bar.adjustSize()
        self.view_bar.move(w - self.view_bar.width() - MARGIN, h - self.view_bar.height() - MARGIN)
        for card in self.cards:
            cw, ch = min(card.maximumWidth(), w - 2 * MARGIN), min(card.sizeHint().height(), h - 2 * MARGIN)
            spot = getattr(card, "spot", None) or QPoint(MARGIN, MARGIN)        # dragged there by the user
            card.setGeometry(max(MARGIN, min(spot.x(), w - cw - MARGIN)), max(MARGIN, min(spot.y(), h - ch - MARGIN)), cw, ch)
        self.pill.adjustSize()
        pw = self.pill.width()
        right = w - CUBE            # the orientation cube owns the top right corner
        x = max(MARGIN, min((w - pw) // 2, right - pw))
        for c in self.cards:
            r = c.geometry()
            if c.isVisible() and r.intersects(QRect(x - MARGIN, MARGIN, pw + 2 * MARGIN, self.pill.height())):
                before, after = r.left() - MARGIN - pw, r.right() + MARGIN
                x = before if after + pw > right and before >= MARGIN else after
        self.pill.move(x, MARGIN)
        if self.centre:
            avail_w, avail_h = max(120, w - 2 * MARGIN), max(120, h - 2 * MARGIN)
            self.centre.setMaximumWidth(avail_w)
            self.centre.adjustSize()
            cw = min(self.centre.width(), avail_w)
            ch = min(self.centre.height(), avail_h)
            self.centre.resize(cw, ch)
            self.centre.adjustSize()
            cw = min(self.centre.width(), avail_w)
            ch = min(self.centre.height(), avail_h)
            self.centre.resize(cw, ch)
            self.centre.move(max(MARGIN, (w - cw) // 2), max(MARGIN, (h - ch) // 2))
        tw = min(460, w - 2 * MARGIN)
        x = (w - tw) // 2
        if x + tw > self.view_bar.x() - 8:
            x = max(MARGIN, self.view_bar.x() - 8 - tw)
            tw = min(tw, self.view_bar.x() - 8 - x)
        y = h - MARGIN
        for t in reversed(self.toasts):
            t.fit(tw)
            y -= t.height()
            t.move(x, y)
            y -= 8

    def toast(self, level: str, text: str, actions=(), sticky=False) -> Toast:
        for t in self.toasts:
            if t.text == text:
                t.renew()
                return t
        t = Toast(level, text, actions, sticky, self)
        t.closed.connect(self._drop)
        self.toasts.append(t)
        while len(self.toasts) > 3:
            self._drop(next((o for o in self.toasts if not o.sticky), self.toasts[0]))
        t.show()
        t.raise_()
        self.arrange()
        return t

    def _drop(self, t):
        if t in self.toasts:
            self.toasts.remove(t)
            t.hide()
            t.deleteLater()
            self.arrange()

    def clear_toasts(self):
        for t in list(self.toasts):
            self._drop(t)


def vbox(parent=None, margins=(0, 0, 0, 0), spacing=8) -> QVBoxLayout:
    v = QVBoxLayout(parent) if parent is not None else QVBoxLayout()
    v.setContentsMargins(*margins)
    v.setSpacing(spacing)
    return v


def hbox(parent=None, margins=(0, 0, 0, 0), spacing=8) -> QHBoxLayout:
    h = QHBoxLayout(parent) if parent is not None else QHBoxLayout()
    h.setContentsMargins(*margins)
    h.setSpacing(spacing)
    return h
