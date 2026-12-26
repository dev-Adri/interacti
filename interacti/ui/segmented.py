"""A row of mutually exclusive text buttons."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QSizePolicy, QToolButton

from .overlay import hbox


class Segmented(QFrame):
    changed = Signal(str)           # only for user actions

    def __init__(self, options, value=None, stretch=False, parent=None):
        """options: [(key, text, tooltip)]"""
        super().__init__(parent)
        self.setObjectName("Segment")
        row = hbox(self, (2, 2, 2, 2), 1)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: dict[str, QToolButton] = {}
        for key, text, tip in options:
            b = QToolButton(text=text, toolTip=tip, checkable=True)
            b.setAccessibleName(text)
            b.setFocusPolicy(Qt.TabFocus)
            if stretch:
                b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
            self._group.addButton(b)
            self.buttons[key] = b
            row.addWidget(b)
        self.set_value(value)

    def value(self) -> str | None:
        return next((k for k, b in self.buttons.items() if b.isChecked()), None)

    def set_value(self, key: str | None):
        self._group.setExclusive(False)
        for k, b in self.buttons.items():
            b.setChecked(k == key)
        self._group.setExclusive(True)

    def set_available(self, key: str, on: bool):
        self.buttons[key].setEnabled(on)
