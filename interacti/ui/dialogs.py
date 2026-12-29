"""Dialogs. Everything opens window-modal with ``open()`` (never a nested event loop), except the few
functions at the top that must return an answer; tests replace those."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QInputDialog, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QWidget,
)

from .overlay import IconLabel, hbox, label, vbox
from .segmented import Segmented
from .welcome import ChoiceRow

CAD_FILES = {".step", ".stp", ".iges", ".igs", ".brep"}


# -- questions that need an answer before continuing -------------------------------------------
def ask_save(parent, name: str) -> str:
    """"save", "discard" or "cancel"."""
    m = QMessageBox(parent)
    m.setIcon(QMessageBox.NoIcon)
    m.setWindowTitle("Unsaved changes")
    m.setText(f"Save changes to “{name}”?")
    m.setInformativeText("Your changes will be lost if you don't save them.")
    m.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
    m.setDefaultButton(QMessageBox.Save)
    return {QMessageBox.Save: "save", QMessageBox.Discard: "discard"}.get(m.exec(), "cancel")


def ask_open_file(parent, title: str, folder: str, filters: str) -> str:
    return QFileDialog.getOpenFileName(parent, title, folder, filters)[0]


def ask_save_file(parent, title: str, suggestion: str, filters: str) -> str:
    return QFileDialog.getSaveFileName(parent, title, suggestion, filters)[0]


def ask_text(parent, title: str, prompt: str, text: str = "") -> str | None:
    value, ok = QInputDialog.getText(parent, title, prompt, text=text)
    return value.strip() if ok else None


# -- dialogs ---------------------------------------------------------------------------------------
class Dialog(QDialog):
    def __init__(self, parent, title: str, text: str = "", width: int = 420):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setMinimumWidth(width)
        self.body = vbox(self, (20, 18, 20, 16), 14)
        self.body.addWidget(label(title, title=True))
        if text:
            self.body.addWidget(label(text, muted=True, wrap=True))

    def add_buttons(self, accept: str | None, reject: str = "Cancel"):
        box = QDialogButtonBox()
        if accept:
            self.accept_button = box.addButton(accept, QDialogButtonBox.AcceptRole)
            self.accept_button.setDefault(True)
        box.addButton(reject, QDialogButtonBox.RejectRole)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        self.body.addWidget(box)
        return box


def form() -> QFormLayout:
    f = QFormLayout()
    f.setHorizontalSpacing(16)
    f.setVerticalSpacing(10)
    f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
    return f


class ImportDialog(Dialog):
    """Options for one or more files. ``options()`` maps straight onto importers.import_file."""

    def __init__(self, parent, paths: list[Path]):
        names = paths[0].name if len(paths) == 1 else f"{len(paths)} files"
        super().__init__(parent, "Import", names)
        self.paths = paths
        f = form()
        self.unit = QComboBox()
        for text, value in (("Detect automatically", None), ("Millimetres", "mm"), ("Centimetres", "cm"),
                            ("Metres", "m"), ("Inches", "in")):
            self.unit.addItem(text, value)
        self.unit.setToolTip("Mesh files such as STL do not record their unit. Choose it if the part arrives too big or too small.")
        self.up = QComboBox()
        for text, value in (("Detect automatically", "auto"), ("Z is up (CAD, 3D printing)", "z"), ("Y is up (games, animation)", "y")):
            self.up.addItem(text, value)
        f.addRow("File unit", self.unit)
        f.addRow("Up axis", self.up)
        self.body.addLayout(f)
        self.split = QCheckBox("Import separate solids as separate parts")
        self.split.setChecked(True)
        self.decompose = QCheckBox("Precise collisions: keep holes and slots open")
        # CAD parts usually have holes that matter; scans are slow to fit and rarely need it
        self.decompose.setChecked(all(p.suffix.lower() in CAD_FILES for p in paths))
        note = label("Splits each part into convex pieces, so that pegs fit in holes and hooks can catch. "
                     "Slower to import and to simulate. When off, holes are filled in for collisions.", muted=True, wrap=True)
        note.setIndent(22)
        col = vbox(spacing=6)
        for w in (self.split, self.decompose, note):
            col.addWidget(w)
        self.body.addLayout(col)
        self.add_buttons("Import")

    def options(self) -> dict:
        return {"unit": self.unit.currentData(), "up": self.up.currentData(),
                "split": self.split.isChecked(), "decompose": self.decompose.isChecked()}


class ExamplesDialog(Dialog):
    chosen = Signal(str)

    ICONS = ("pendulum", "ball"), ("hand", "hand"), ("exo", "hand"), ("grip", "hand"), ("spring", "spring"), \
            ("slider", "slider"), ("crank", "slider"), ("piston", "slider"), ("gear", "coupling"), ("coupl", "coupling"), \
            ("rope", "distance"), ("chain", "distance"), ("bridge", "distance"), ("door", "hinge"), ("arm", "hinge"), \
            ("link", "hinge"), ("bar", "hinge"), ("stack", "box"), ("domino", "box"), ("tower", "box")

    def __init__(self, parent, examples):
        super().__init__(parent, "Examples", "Each one opens as a new scene, ready to run and to change.", 640)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        grid = QGridLayout(inner)
        grid.setContentsMargins(0, 0, 8, 0)
        grid.setSpacing(10)
        self.cards = {}
        for i, e in enumerate(examples):
            text = f"{e.key} {e.title}".lower()
            ic = next((v for k, v in self.ICONS if k in text), "logo")
            card = ChoiceRow(ic, e.title, e.description, wrap=True)
            card.setObjectName("ExampleCard")
            card.clicked.connect(lambda _=False, k=e.key: self._choose(k))
            self.cards[e.key] = card
            grid.addWidget(card, i // 2, i % 2)
        for c in (0, 1):
            grid.setColumnStretch(c, 1)
            grid.setColumnMinimumWidth(c, 290)
        grid.setRowStretch(len(examples) // 2 + 1, 1)
        area.setWidget(inner)
        self.body.addWidget(area, 1)
        self.add_buttons(None, "Close")
        room = parent.height() - 60 if parent else 640
        self.resize(700, max(320, min(room, 190 + 92 * ((len(examples) + 1) // 2))))

    def _choose(self, key):
        self.accept()
        self.chosen.emit(key)


class HandDialog(Dialog):
    def __init__(self, parent):
        super().__init__(parent, "Insert a hand", "A jointed hand with adjustable poses, added to the current scene.")
        f = form()
        self.side = Segmented((("right", "Right", ""), ("left", "Left", "")), "right", stretch=True)
        self.length = QDoubleSpinBox(decimals=0, minimum=100, maximum=260, value=190, suffix=" mm")
        self.length.setToolTip("Wrist crease to the tip of the middle finger. Adults are usually between 165 and 210 mm.")
        f.addRow("Side", self.side)
        f.addRow("Length", self.length)
        self.body.addLayout(f)
        self.body.addWidget(label("Length is measured from the wrist crease to the tip of the middle finger. "
                                  "The proportions are average; this is not a medical model.", muted=True, wrap=True))
        self.add_buttons("Insert")

    def options(self) -> dict:
        return {"side": self.side.value(), "length": self.length.value() / 1000}


class CouplingDialog(Dialog):
    """Ratio between two joints. Used for both new and existing couplings."""

    def __init__(self, parent, leader, follower, ratio=1.0, offset=0.0, existing=False):
        super().__init__(parent, "Edit coupling" if existing else "Couple two joints",
                         "The second joint follows the first, like gears or a tendon.")
        self.linear = tuple(c.type == "slider" for c in (leader, follower))
        f = form()
        f.addRow("Leader", label(leader.name))
        f.addRow("Follower", label(follower.name))
        self.ratio = QDoubleSpinBox(decimals=4, minimum=-1000, maximum=1000, value=ratio * self._scale(), singleStep=0.1)
        units = {(True, True): "", (False, False): "", (False, True): " mm per °", (True, False): " ° per mm"}
        self.ratio.setSuffix(units[self.linear])
        self.ratio.setToolTip("How far the follower moves for each unit of the leader. Negative reverses the direction.")
        f.addRow("Ratio", self.ratio)
        self._offset = 1000.0 if self.linear[1] else 57.29577951308232
        self.offset = QDoubleSpinBox(decimals=2, minimum=-1e4, maximum=1e4, value=offset * self._offset,
                                     suffix=" mm" if self.linear[1] else " °")
        f.addRow("Offset", self.offset)
        self.body.addLayout(f)
        self.add_buttons("Apply" if existing else "Couple")

    def _scale(self):
        a, b = (1000.0 if x else 57.29577951308232 for x in self.linear)
        return b / a

    def options(self) -> dict:
        return {"ratio": self.ratio.value() / self._scale(), "offset": self.offset.value() / self._offset}


class ProgressDialog(Dialog):
    cancelled = Signal()

    def __init__(self, parent, title: str, text: str):
        from PySide6.QtWidgets import QProgressBar
        super().__init__(parent, title)
        self.text = label(text, muted=True)
        self.text.setMinimumWidth(380)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        self.body.addWidget(self.text)
        self.body.addWidget(self.bar)
        self.add_buttons(None, "Cancel")
        self.rejected.connect(self.cancelled)

    def show_progress(self, fraction, text: str = ""):
        if fraction is not None and fraction >= 0:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(min(1.0, fraction) * 1000))
        if text:
            self.text.setText(self.text.fontMetrics().elidedText(text, Qt.ElideMiddle, 380))


class ShortcutsDialog(Dialog):
    MOUSE = (("Select", "Click"), ("Add to the selection", "Ctrl or Shift + click"), ("Pull a part while simulating", "Drag it"),
             ("Part menu", "Right click"))

    def __init__(self, parent, groups: dict[str, list[tuple[str, str]]]):
        super().__init__(parent, "Keyboard shortcuts", width=720)
        area = QScrollArea()
        area.setWidgetResizable(True)
        inner = QWidget()
        cols = QHBoxLayout(inner)
        cols.setContentsMargins(0, 0, 8, 0)
        cols.setSpacing(34)
        entries = [*groups.items(), ("Mouse", list(self.MOUSE))]
        total, columns, used = sum(len(v) + 2 for _, v in entries), [vbox(spacing=4) for _ in range(2)], 0
        for title, rows in entries:
            col = columns[0 if used < total / 2 else 1]
            used += len(rows) + 2
            t = label(title)
            t.setStyleSheet("font-weight: 600; padding-top: 6px;")
            col.addWidget(t)
            for name, keys in rows:
                row = hbox()
                row.addWidget(label(name, muted=True))
                row.addStretch(1)
                k = label(keys)
                row.addWidget(k)
                col.addLayout(row)
        for c in columns:
            c.addStretch(1)
            cols.addLayout(c, 1)
        area.setWidget(inner)
        self.body.addWidget(area, 1)
        self.add_buttons(None, "Close")
        self.resize(760, min(620, (parent.height() if parent else 700) - 60))


class AboutDialog(Dialog):
    LICENCES = (
        ("PySide6 / Qt", "LGPL v3"), ("MuJoCo", "Apache 2.0"), ("Open CASCADE (via OCP)", "LGPL 2.1 with exception"),
        ("CoACD", "MIT"), ("trimesh, fast-simplification", "MIT"), ("NumPy, SciPy, NetworkX, PyOpenGL", "BSD"),
        ("Pillow", "MIT-CMU"),
    )

    def __init__(self, parent):
        super().__init__(parent, "Interacti", "A workbench for multi-body physics experiments.", 460)
        warn = QFrame()
        warn.setObjectName("Toast")
        row = hbox(warn, (12, 10, 12, 10), 10)
        row.addWidget(IconLabel("warning", 20, "warning"), 0, Qt.AlignTop)
        row.addWidget(label("Not for safety-critical or medical use. Results are approximations, meant for exploring ideas.", wrap=True), 1)
        self.body.addWidget(warn)
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(4)
        grid.addWidget(label("Built with"), 0, 0)
        for i, (name, licence) in enumerate(self.LICENCES, 1):
            grid.addWidget(label(name, muted=True), i, 0)
            grid.addWidget(label(licence, muted=True), i, 1)
        self.body.addLayout(grid)
        self.add_buttons(None, "Close")


class DetailsDialog(Dialog):
    def __init__(self, parent, title: str, text: str, details: str):
        super().__init__(parent, title, text, 640)
        box = QPlainTextEdit(details, readOnly=True)
        box.setMinimumHeight(240)
        box.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.body.addWidget(box, 1)
        b = self.add_buttons(None, "Close")
        copy = QPushButton("Copy")
        copy.clicked.connect(lambda: (box.selectAll(), box.copy()))
        b.addButton(copy, QDialogButtonBox.ActionRole)
