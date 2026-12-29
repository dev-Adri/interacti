"""Hints for an empty scene. Compact, and the view around it stays fully usable."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QPushButton, QScrollArea, QSizePolicy, QWidget

from .overlay import IconLabel, label, vbox


class ChoiceRow(QPushButton):
    """A button with an icon, a title and a one-line explanation."""

    def __init__(self, icon_name: str, title: str, text: str, parent=None, wrap=False):
        super().__init__(parent)
        self.setObjectName("ChoiceRow")
        self.setAccessibleName(f"{title}. {text}")
        self.setAutoDefault(False)
        row = QHBoxLayout(self)
        row.setContentsMargins(11, 8, 14, 8)
        row.setSpacing(11)
        row.addWidget(IconLabel(icon_name, 24), 0, Qt.AlignmentFlag.AlignTop if wrap else Qt.AlignmentFlag.AlignVCenter)
        col = vbox(spacing=1)
        t = label(title)
        t.setStyleSheet("font-weight: 600;")
        col.addWidget(t)
        self.note = label(text, muted=True, wrap=wrap)
        col.addWidget(self.note)
        if wrap:
            col.addStretch(1)
        row.addLayout(col, 1)
        for w in self.findChildren(QFrame):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred if wrap else QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:
        lay = self.layout()
        return lay.sizeHint() if lay is not None else QSize()

    def minimumSizeHint(self) -> QSize:
        lay = self.layout()
        return lay.minimumSize() if lay is not None else QSize()

    def hasHeightForWidth(self):
        lay = self.layout()
        return lay.hasHeightForWidth() if lay is not None else False

    def heightForWidth(self, w):
        lay = self.layout()
        return lay.totalHeightForWidth(w) if lay is not None else -1

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
        else:
            super().keyPressEvent(e)

    def event(self, e):
        if e.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().event(e)


class RecentRow(QPushButton):
    """One compact recent-project row; long names are elided in the middle."""

    ROW_HEIGHT = 27

    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = str(path)
        self.setObjectName("RecentRow")
        self.setAutoDefault(False)
        self.setFixedHeight(self.ROW_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        missing = not Path(self.path).is_file()
        self._full_name = Path(self.path).name or self.path
        self._display = f"{self._full_name}  (missing)" if missing else self._full_name
        tip = self.path if not missing else f"Missing: {self.path}"
        self.setToolTip(tip)
        self.setAccessibleName(f"Open recent project {self._full_name}" + (" (missing)" if missing else ""))
        self._elide()

    def _elide(self):
        width = max(24, self.width() - 18)
        text = self.fontMetrics().elidedText(self._display, Qt.TextElideMode.ElideMiddle, width)
        self.setText(text)

    def sizeHint(self) -> QSize:
        return QSize(120, self.ROW_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.ROW_HEIGHT)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.click()
        else:
            super().keyPressEvent(e)


class Welcome(QFrame):
    add_requested = Signal()
    import_requested = Signal()
    examples_requested = Signal()
    hand_requested = Signal()
    recent_requested = Signal(str)

    MAX_WIDTH = 560
    COMPACT_WIDTH = 430
    RECENT_VISIBLE = 4
    COMPACT_RECENT_VISIBLE = 2

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._columns = 0
        self.recent_buttons: list[RecentRow] = []
        col = vbox(self, (18, 14, 18, 14), 10)
        col.addWidget(label("Start building", title=True))
        self.subtitle = label("Add parts, connect them with joints, then press Space to turn Simulation on.", muted=True, wrap=True)
        col.addWidget(self.subtitle)
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        self.buttons = {}
        for key, ic, title, text, sig in (
            ("add", "add", "Add a part", "Box, sphere, cylinder…", self.add_requested),
            ("import", "import", "Import CAD or mesh", "Or drop a file here", self.import_requested),
            ("examples", "gallery", "Open an example", "Ready-made mechanisms", self.examples_requested),
            ("hand", "hand", "Insert a hand", "Jointed, adjustable size", self.hand_requested),
        ):
            b = ChoiceRow(ic, title, text)
            b.clicked.connect(sig)
            self.buttons[key] = b
        col.addLayout(self.grid)
        self._columns = 0
        self._reflow(self.MAX_WIDTH)

        self.recent_section = QWidget(self)
        recent_col = vbox(self.recent_section, spacing=4)
        recent_col.addWidget(label("Recent projects", heading=True))
        self.recent_scroll = QScrollArea()
        self.recent_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.recent_scroll.setWidgetResizable(True)
        self.recent_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.recent_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.recent_content = QWidget()
        self.recent_layout = vbox(self.recent_content, spacing=4)
        self.recent_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.recent_scroll.setWidget(self.recent_content)
        recent_col.addWidget(self.recent_scroll)
        self.recent_section.hide()
        col.addWidget(self.recent_section)
        self.set_recent([])

    def _reflow(self, width: int):
        columns = 2 if width >= self.COMPACT_WIDTH else 1
        if columns == self._columns:
            return
        self._columns = columns
        lay = self.layout()
        if lay is not None:
            if columns == 1:
                lay.setContentsMargins(14, 8, 14, 8)
                lay.setSpacing(7)
            else:
                lay.setContentsMargins(18, 14, 18, 14)
                lay.setSpacing(10)
        for b in self.buttons.values():
            self.grid.removeWidget(b)
        for i, b in enumerate(self.buttons.values()):
            self.grid.addWidget(b, i // columns, i % columns)
        self.grid.setColumnStretch(0, 1)
        self.grid.setColumnStretch(1, 1 if columns == 2 else 0)
        self._fit_recent()
        self.updateGeometry()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._reflow(self.width())

    def set_recent(self, paths):
        """Fill the compact recent list, newest first, using File > Open recent paths."""
        for b in self.recent_buttons:
            self.recent_layout.removeWidget(b)
            b.setParent(None)
            b.deleteLater()
        self.recent_buttons = []
        seen = set()
        for path in paths or []:
            text = str(path or "").strip()
            if not text or text in seen:
                continue
            seen.add(text)
            b = RecentRow(text)
            b.clicked.connect(lambda _=False, p=text: self.recent_requested.emit(p))
            self.recent_buttons.append(b)
            self.recent_layout.addWidget(b)
        self.recent_section.setVisible(bool(self.recent_buttons))
        self._fit_recent()
        self.updateGeometry()

    def _fit_recent(self):
        count = len(self.recent_buttons)
        if not count:
            return
        limit = self.COMPACT_RECENT_VISIBLE if self._columns == 1 else self.RECENT_VISIBLE
        visible = min(count, limit)
        height = visible * RecentRow.ROW_HEIGHT + max(0, visible - 1) * 4
        self.recent_scroll.setFixedHeight(height)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        lay = self.layout()
        return lay.totalHeightForWidth(w) if lay is not None else -1

    def sizeHint(self) -> QSize:
        lay = self.layout()
        hint = lay.sizeHint() if lay is not None else QSize()
        return QSize(min(hint.width(), self.MAX_WIDTH), hint.height())

    def minimumSizeHint(self) -> QSize:
        lay = self.layout()
        return QSize(200, lay.minimumSize().height() if lay is not None else 0)

    def event(self, e):
        if e.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().event(e)
