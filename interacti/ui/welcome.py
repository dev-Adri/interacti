"""Hints for an empty scene. Compact, and the view around it stays fully usable."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QPushButton, QSizePolicy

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
        row.addWidget(IconLabel(icon_name, 24), 0, Qt.AlignTop if wrap else Qt.AlignVCenter)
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
            w.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred if wrap else QSizePolicy.Fixed)

    def sizeHint(self) -> QSize:
        return self.layout().sizeHint()

    def minimumSizeHint(self) -> QSize:
        return self.layout().minimumSize()

    def hasHeightForWidth(self):
        return self.layout().hasHeightForWidth()

    def heightForWidth(self, w):
        return self.layout().totalHeightForWidth(w)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.click()
        else:
            super().keyPressEvent(e)

    def event(self, e):
        if e.type() == QEvent.LayoutRequest:
            self.updateGeometry()
        return super().event(e)


class Welcome(QFrame):
    add_requested = Signal()
    import_requested = Signal()
    examples_requested = Signal()
    hand_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        col = vbox(self, (18, 16, 18, 16), 12)
        col.addWidget(label("Start building", title=True))
        col.addWidget(label("Add parts, connect them with joints, then press Space to turn Simulation on.", muted=True))
        grid = QGridLayout()
        grid.setSpacing(8)
        self.buttons = {}
        for i, (key, ic, title, text, sig) in enumerate((
            ("add", "add", "Add a part", "Box, sphere, cylinder…", self.add_requested),
            ("import", "import", "Import CAD or mesh", "Or drop a file here", self.import_requested),
            ("examples", "gallery", "Open an example", "Ready-made mechanisms", self.examples_requested),
            ("hand", "hand", "Insert a hand", "Jointed, adjustable size", self.hand_requested),
        )):
            b = ChoiceRow(ic, title, text)
            b.clicked.connect(sig)
            self.buttons[key] = b
            grid.addWidget(b, i // 2, i % 2)
        col.addLayout(grid)
