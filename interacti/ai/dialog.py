"""Chat window that turns a description into one editable constraint proposal."""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field, replace

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QFrame,
                               QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
                               QSplitter, QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from ..geometry import body_bounds
from ..model import CONSTRAINT_TYPES, Scene
from . import client
from .context import PickedPoint, build_context
from .prompts import SCHEMA, TASKS, build_messages
from .proposal import (ANGLE_UNITS, DRIVABLE, LENGTH_UNITS, LIMITABLE, LINEAR, LINKS, NEEDS_AXIS, Proposal, build_constraint,
                       parse_reply, retyped, warnings_for)

ENV_KEY = "OPENROUTER_API_KEY"
MODELS = ("anthropic/claude-opus-5.6", "anthropic/claude-sonnet-5.6", "anthropic/claude-haiku-5.5", "openrouter/auto")


@dataclass
class AISettings:
    """Choices shared by all chats until the app closes. Never written to disk."""
    online: bool = False
    key: str = field(default="", repr=False)
    model: str = MODELS[0]
    strict: bool = True
    private: bool = True
    task: str = next(iter(TASKS))
    prompts: dict = field(default_factory=lambda: dict(TASKS))

    def active_key(self) -> str:
        return self.key.strip() or os.environ.get(ENV_KEY, "").strip()


_settings = AISettings()


class _Job(QObject):
    finished = Signal(object, object)            # this job, Completion | AIError

    def __init__(self, send, request, key):
        super().__init__()
        self.cancel = client.CancelToken()
        self._thread = threading.Thread(target=self._run, args=(send, request, key), daemon=True, name="ai-request")

    def start(self):                             # after connecting `finished`, or a fast reply would be lost
        self._thread.start()

    def _run(self, send, request, key):
        try:
            result = send(request, key, self.cancel)
        except client.AIError as e:
            result = e
        except Exception as e:                   # never lose the UI state, never show unknown details
            result = client.AIError(f"The request failed ({type(e).__name__}).")
        try:
            self.finished.emit(self, result)
        except RuntimeError:
            pass                                 # application is shutting down


def _label(text="", muted=False, heading=False):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)                # model output and body names are never rendered as markup
    w.setWordWrap(True)
    w.setProperty("muted", muted)
    w.setProperty("heading", heading)
    return w


def _button(text, slot, primary=False):
    b = QPushButton(text)
    b.setAutoDefault(False)
    b.setProperty("primary", primary)
    b.clicked.connect(lambda: slot())
    return b


class ReviewDialog(QDialog):
    """Shows the whole request. Accepting is the only way anything is sent."""

    def __init__(self, request: client.PreparedRequest, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review before sending")
        self.resize(720, 620)
        self.request = request
        self.view = QPlainTextEdit(request.preview())
        self.view.setReadOnly(True)
        self.view.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.view.setAccessibleName("Complete outgoing request")
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.send_button = buttons.addButton("Send to OpenRouter", QDialogButtonBox.AcceptRole)
        self.send_button.setProperty("primary", True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        box = QVBoxLayout(self)
        box.addWidget(_label("This is everything that will leave your computer", heading=True))
        box.addWidget(_label(f"{len(request.body) / 1024:.1f} KB to {client.HOST}, which passes it to the model provider. "
                             "Only the key is hidden here.", muted=True))
        box.addWidget(self.view, 1)
        box.addWidget(buttons)


class _Number(QDoubleSpinBox):
    """Reports user edits in SI and keeps full precision until edited."""
    edited = Signal(float)

    def __init__(self, low=-1e6, high=1e6, decimals=3, step=1.0, name=""):
        super().__init__()
        self.factor, self._loading = 1.0, False
        self.setRange(low, high)
        self.setDecimals(decimals)
        self.setSingleStep(step)
        self.setKeyboardTracking(False)
        self.setAccessibleName(name)
        self.setMinimumWidth(70)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.valueChanged.connect(lambda v: None if self._loading else self.edited.emit(v * self.factor))

    def show_value(self, si, factor=1.0, suffix=""):
        self._loading, self.factor = True, factor
        self.setSuffix(suffix)
        self.setValue(si / factor)
        self._loading = False

    def textFromValue(self, value):
        text = super().textFromValue(value)
        point = self.locale().decimalPoint()
        return text.rstrip("0").rstrip(point) if point in text else text

    def wheelEvent(self, e):                     # scrolling the form must not change values
        e.ignore()


def _row(*widgets):
    w = QWidget()
    box = QHBoxLayout(w)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(5)
    for x in widgets:
        box.addWidget(x, 1 if isinstance(x, _Number) else 0)
    return w


class ProposalEditor(QWidget):
    changed = Signal()

    def __init__(self, length_unit="mm"):
        super().__init__()
        self.unit = length_unit if length_unit in LENGTH_UNITS else "mm"
        self.proposal: Proposal | None = None
        self.link_end = np.zeros(3)              # suggested second anchor when a joint becomes a link
        self.rows: dict[str, QWidget] = {}
        self.fields: dict[str, _Number] = {}
        self.form = QFormLayout(self)
        self.form.setContentsMargins(8, 0, 8, 0)
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.name = QLineEdit()
        self.name.setMaxLength(80)
        self.name.textEdited.connect(lambda t: self._set("name", t))
        self.form.addRow("Name", self.name)
        self.type = QComboBox()
        for t in CONSTRAINT_TYPES:
            self.type.addItem(t.capitalize(), t)
        self.type.activated.connect(self._retype)
        self.form.addRow("Type", self.type)
        self._vector("anchor_a", "Anchor A")
        self._vector("anchor_b", "Anchor B")
        self._vector("axis", "Axis")
        self._vector("axis2", "Second axis")
        self.limited = self._check("limited", "Limit motion")
        self._numbers("limits", "Range", "lower", "upper")
        self.limited2 = self._check("limited2", "Limit second axis")
        self._numbers("limits2", "Second range", "lower2", "upper2")
        self._numbers("damping", "Damping", "damping", low=0)
        self._numbers("stiffness", "Stiffness", "stiffness", low=0)
        self._numbers("rest", "Rest", "rest")
        self._numbers("rest2", "Second rest", "rest2")
        self._numbers("friction", "Dry friction", "dry_friction", low=0)
        self.drive = QComboBox()
        for t in ("off", "position", "velocity"):
            self.drive.addItem(t.capitalize(), t)
        self.drive.activated.connect(self._set_drive)
        self._add("drive", "Drive", self.drive)
        self._numbers("target", "Target", "target")
        self._numbers("target2", "Second target", "target2")
        self._numbers("gain", "Drive gain", "drive_gain", low=0)
        self._numbers("force", "Maximum effort", "drive_max", low=0)
        self.collide = self._check("collide_connected", "Let these bodies collide")

    # construction
    def _add(self, key, label, w):
        self.rows[key] = w
        self.form.addRow(label, w)

    def _check(self, attr, text):
        w = QCheckBox(text)
        w.toggled.connect(lambda v: self._set(attr, v, True))
        self._add(attr, "", w)
        return w

    def _numbers(self, key, label, *attrs, low=-1e6):
        spins = []
        for a in attrs:
            s = self.fields[a] = _Number(low, 1e9 if low == 0 else 1e6, 4, name=label if len(attrs) == 1 else f"{label} {a}")
            s.edited.connect(lambda v, a=a: self._set(a, v))
            spins.append(s)
        self._add(key, label, _row(*spins))

    def _vector(self, attr, label):
        spins = []
        for i, axis in enumerate("XYZ"):
            unit_axis = attr.startswith("axis")
            s = self.fields[f"{attr}{i}"] = _Number(decimals=4 if unit_axis else 3, step=0.1 if unit_axis else 1.0,
                                                   name=f"{label} {axis}")
            s.setPrefix(f"{axis} ")
            s.setToolTip(f"World {axis}")
            s.edited.connect(lambda v, i=i: self._set_component(attr, i, v))
            spins.append(s)
        self._add(attr, label, _row(*spins))

    # editing
    def _set(self, attr, value, relayout=False):
        if self.proposal is not None and getattr(self.proposal, attr) != value:
            self.proposal = replace(self.proposal, **{attr: value})
            if relayout:
                self._layout()
            self.changed.emit()

    def _set_component(self, attr, i, value):
        v = np.array(getattr(self.proposal, attr), float)
        v[i] = value
        self.proposal = replace(self.proposal, **{attr: v})
        self.changed.emit()

    def _retype(self):
        if self.type.currentData() != self.proposal.type:
            p, kind = self.proposal, self.type.currentData()
            if kind in LINKS and p.type not in LINKS and np.linalg.norm(p.anchor_b - p.anchor_a) < 1e-6:
                p = replace(p, anchor_b=np.array(self.link_end, float))      # a link needs two different points
            self.load(retyped(p, kind))
            self.changed.emit()

    def _set_drive(self):
        self.proposal = replace(self.proposal, drive=self.drive.currentData())
        self.load(self.proposal)
        self.changed.emit()

    def load(self, p: Proposal):
        self.proposal = None                     # silences check boxes while loading
        linear = p.type in LINEAR
        factor, unit = (LENGTH_UNITS[self.unit], f" {self.unit}") if linear else (ANGLE_UNITS["deg"], "°")
        per, effort = ("m", "N") if linear else ("rad", "N·m")
        self.name.setText(p.name)
        self.type.setCurrentIndex(self.type.findData(p.type))
        self.drive.setCurrentIndex(self.drive.findData(p.drive))
        for attr in ("anchor_a", "anchor_b", "axis", "axis2"):
            v = getattr(p, attr)
            for i in range(3):
                point = attr.startswith("anchor")
                self.fields[f"{attr}{i}"].show_value(0.0 if v is None else v[i], LENGTH_UNITS[self.unit] if point else 1.0,
                                                     f" {self.unit}" if point else "")
        for a in ("lower", "upper", "lower2", "upper2", "rest", "rest2"):
            self.fields[a].show_value(getattr(p, a), factor, unit)
        velocity = p.drive == "velocity"
        for a in ("target", "target2"):
            self.fields[a].show_value(getattr(p, a), factor, unit + ("/s" if velocity else ""))
        self.fields["damping"].show_value(p.damping, 1, f" {effort}·s/{per}")
        self.fields["stiffness"].show_value(p.stiffness, 1, f" {effort}/{per}")
        self.fields["dry_friction"].show_value(p.dry_friction, 1, f" {effort}")
        self.fields["drive_gain"].show_value(p.drive_gain, 1, f" {effort}·s/{per}" if velocity else f" {effort}/{per}")
        self.fields["drive_max"].show_value(p.drive_max, 1, f" {effort}")
        for box, attr in ((self.limited, "limited"), (self.limited2, "limited2"), (self.collide, "collide_connected")):
            box.setChecked(getattr(p, attr))
        self.proposal = p
        self._layout()

    def _layout(self):
        p = self.proposal
        k, universal, links = p.type, p.type == "universal", p.type in LINKS
        driven = k in DRIVABLE and p.drive != "off"
        show = {
            "anchor_b": links, "axis": k in NEEDS_AXIS, "axis2": universal,
            "limited": k in LIMITABLE and k != "distance", "limits": k == "distance" or (k in LIMITABLE and p.limited),
            "limited2": universal, "limits2": universal and p.limited2,
            "damping": k != "fixed", "stiffness": k not in ("fixed", "distance"), "rest": k not in ("fixed", "distance"),
            "rest2": universal, "friction": k != "fixed" and not links, "drive": k in DRIVABLE, "target": driven,
            "target2": driven and universal, "gain": driven, "force": driven,
        }
        for key, visible in show.items():
            self.form.setRowVisible(self.rows[key], visible)
        self.fields["lower"].setVisible(k != "ball")
        self.form.labelForField(self.rows["anchor_a"]).setText("Anchor A" if links else "Anchor")
        self.form.labelForField(self.rows["rest"]).setText("Rest length" if k == "spring" else "Rest")


class ConstraintChatDialog(QDialog):
    constraint_ready = Signal(object)
    draft_changed = Signal(object)
    pick_requested = Signal()

    def __init__(self, scene: Scene, body_a: str, body_b: str, *, picks=(), scene_provider=None, validator=None, settings=None,
                 send=None, parent=None):
        super().__init__(parent)
        if body_a == body_b or body_a not in scene.bodies or body_b not in scene.bodies:
            raise ValueError("Select two different bodies")
        self.body_a, self.body_b = body_a, body_b
        self.settings = settings or _settings
        self._send_function, self._scene_provider, self._validator = send or client.send, scene_provider, validator
        self._picks = [PickedPoint(p.body_id, p.point, p.normal) for p in picks]
        self._chat: list[dict] = []
        self._job = self._review = self._constraint = None
        self._confirmed: list[str] | None = None  # physics warnings already shown for the current values
        self._load_scene(scene)
        self.setWindowTitle("AI constraint assistant")
        self.resize(980, 680)
        self.setMinimumSize(720, 480)
        self._build()
        self._new_chat()
        self._refresh_state()

    # -- layout ----------------------------------------------------------------
    def _build(self):
        a, b = (self.scene.bodies[i].name for i in (self.body_a, self.body_b))
        title = _label(f"Join {a} and {b}", heading=True)
        self.new_button = _button("New chat", self._new_chat)
        head = QHBoxLayout()
        head.addWidget(title, 1)
        head.addWidget(self.new_button)

        self.messages = QVBoxLayout()
        self.messages.setSpacing(8)
        self.messages.addStretch(1)
        inner = QWidget()
        inner.setLayout(self.messages)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(inner)
        self.scroll.verticalScrollBar().rangeChanged.connect(lambda _, high: self.scroll.verticalScrollBar().setValue(high))
        self.input = QPlainTextEdit()
        self.input.setPlaceholderText("Describe how these bodies should move, for example: the lid opens 110 degrees around the pin")
        self.input.setAccessibleName("Message")
        self.input.setFixedHeight(84)
        self.input.setTabChangesFocus(True)
        self.input.textChanged.connect(self._refresh_state)
        self.pick_button = _button("Pick a point", self.pick_requested.emit)
        self.pick_button.setToolTip("Click a surface in the 3D view and refer to it as pick1, pick2 and so on")
        self.status = _label(muted=True)
        self.cancel_button = _button("Stop", self._cancel)
        self.send_button = _button("Review and send…", self._review_request, True)
        self.send_button.setToolTip("Ctrl+Enter. You see the full request before it is sent.")
        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self.input, self._review_request, context=Qt.WidgetShortcut)
        actions = QHBoxLayout()
        actions.addWidget(self.pick_button)
        actions.addWidget(self.status, 1)
        actions.addWidget(self.cancel_button)
        actions.addWidget(self.send_button)
        left = QWidget()
        box = QVBoxLayout(left)
        box.setContentsMargins(0, 0, 8, 0)
        box.addWidget(self.scroll, 1)
        box.addWidget(self.input)
        box.addLayout(actions)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._proposal_tab(), "Proposal")
        self.tabs.addTab(self._instructions_tab(), "Instructions")
        self.tabs.addTab(self._connection_tab(), "Connection")
        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.tabs)
        split.setChildrenCollapsible(False)
        split.setSizes([540, 430])
        outer = QVBoxLayout(self)
        outer.addLayout(head)
        outer.addWidget(split, 1)
        if not (self.settings.online and self.settings.active_key()):
            self.tabs.setCurrentIndex(2)

    def _proposal_tab(self):
        empty = _label("A proposal appears here. You can edit every value before applying it.", muted=True)
        empty.setAlignment(Qt.AlignCenter)
        self.editor = ProposalEditor(self.scene.world.length_unit)
        self.editor.changed.connect(self._proposal_changed)
        self.assumptions = _label(muted=True)
        self.assumptions.setContentsMargins(8, 6, 8, 6)
        self.notes = _label()
        self.notes.setContentsMargins(8, 4, 8, 4)
        self.notes.setAccessibleName("Proposal checks")
        content = QWidget()
        box = QVBoxLayout(content)
        box.setContentsMargins(0, 8, 0, 0)
        box.addWidget(self.editor)
        box.addWidget(self.assumptions)
        box.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setWidget(content)
        self.apply_button = _button("Apply", self._apply, True)
        self.discard_button = _button("Discard", self._discard)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.discard_button)
        row.addWidget(self.apply_button)
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(area, 1)
        box.addWidget(self.notes)
        box.addLayout(row)
        self.stack = QStackedWidget()
        self.stack.addWidget(empty)
        self.stack.addWidget(page)
        return self.stack

    def _instructions_tab(self):
        s = self.settings
        self.task = QComboBox()
        self.task.addItems(list(TASKS))
        self.task.setCurrentText(s.task)
        self.prompt = QPlainTextEdit(s.prompts[s.task])
        self.prompt.setAccessibleName("Instructions for this task")

        def switch(name):
            s.task = name
            self.prompt.setPlainText(s.prompts[name])

        self.task.currentTextChanged.connect(switch)
        self.prompt.textChanged.connect(lambda: s.prompts.__setitem__(s.task, self.prompt.toPlainText()))
        page = QWidget()
        box = QVBoxLayout(page)
        box.addWidget(_label("Task"))
        box.addWidget(self.task)
        box.addWidget(_label("Instructions for the model"))
        box.addWidget(self.prompt, 1)
        box.addWidget(_label("Fixed rules about geometry, units and reply format are added after this text. "
                             "Changes last until you close the app.", muted=True))
        box.addWidget(_button("Restore default", lambda: self.prompt.setPlainText(TASKS[s.task])), 0, Qt.AlignRight)
        return page

    def _connection_tab(self):
        s = self.settings
        self.online = QCheckBox("Allow online requests to OpenRouter")
        self.online.setChecked(s.online)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.addItems(MODELS)
        self.model.setCurrentText(s.model)
        self.model.setAccessibleName("Model ID")
        self.key = QLineEdit(s.key)
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setInputMethodHints(Qt.ImhHiddenText | Qt.ImhSensitiveData | Qt.ImhNoPredictiveText | Qt.ImhNoAutoUppercase)
        self.key.setAccessibleName("OpenRouter API key")
        self.key.setPlaceholderText(f"Using {ENV_KEY}" if os.environ.get(ENV_KEY) else "Paste a key")
        self.strict = QCheckBox("Require strict JSON support")
        self.strict.setToolTip("Turn this off for models without structured output. Replies are checked either way.")
        self.strict.setChecked(s.strict)
        self.private = QCheckBox("Only use providers that do not collect data")
        self.private.setChecked(s.private)

        def store(name):
            def f(value):
                setattr(s, name, value)
                self._refresh_state()
            return f

        for w, name in ((self.online, "online"), (self.strict, "strict"), (self.private, "private")):
            w.toggled.connect(store(name))
        self.model.editTextChanged.connect(store("model"))
        self.key.textChanged.connect(store("key"))
        page = QWidget()
        form = QFormLayout(page)
        form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        form.addRow(self.online)
        form.addRow(_label("Off by default. When on, you still review each request before it is sent.", muted=True))
        form.addRow("Model ID", self.model)
        form.addRow("API key", self.key)
        form.addRow(_label("The key stays in memory until you close the app. It is never saved. Usage is billed to your "
                           "OpenRouter account.", muted=True))
        form.addRow(self.strict)
        form.addRow(self.private)
        return page

    # -- scene ------------------------------------------------------------------
    def _load_scene(self, scene):
        self.scene = scene.snapshot()
        self.bounds = {i: body_bounds(self.scene, self.scene.bodies[i]) for i in (self.body_a, self.body_b)}
        self._context = None

    def _sync_scene(self) -> bool:
        """Pick up edits made in the main window. True if one of the two bodies changed."""
        if self._scene_provider is None:
            return False
        scene = self._scene_provider()
        for i in (self.body_a, self.body_b):
            if i not in scene.bodies:
                raise ValueError("One of the two bodies no longer exists")
        geometry = ("shape", "size", "asset", "position", "rotation", "scale")
        changed = any(getattr(scene.bodies[i], n) != getattr(self.scene.bodies[i], n)
                      for i in (self.body_a, self.body_b) for n in geometry)
        self._load_scene(scene)
        if changed and self._picks:              # clicked points no longer lie on the surface
            self._picks = []
            self._add_message("note", "The bodies moved, so earlier picked points were removed.")
        return changed

    def context(self):
        if self._context is None:                # computed on first use, detailed meshes take a moment
            self._context = build_context(self.scene, self.body_a, self.body_b, self._picks)
        return self._context

    def add_pick(self, body_id, point, normal=None) -> None:
        if body_id is not None and body_id not in (self.body_a, self.body_b):
            self._add_message("note", "That point is on another body. Pick a point on one of the two selected bodies.")
            return
        self._picks.append(PickedPoint(body_id, np.array(point, float), None if normal is None else np.array(normal, float)))
        self._context = None
        name = "the ground" if body_id is None else self.scene.bodies[body_id].name
        self._add_message("note", f"pick{len(self._picks)} is a point on {name}.")
        self.input.insertPlainText(f"pick{len(self._picks)} ")
        self.raise_()
        self.activateWindow()
        self.input.setFocus()

    # -- chat ----------------------------------------------------------------------
    def open_chat(self):
        """Also shows a closed chat again, with its messages and proposal."""
        self.setWindowModality(Qt.NonModal)
        self.draft_changed.emit(self._constraint)
        self.show()
        self.raise_()
        self.input.setFocus()

    def note(self, text: str) -> None:
        """Show a line that is not part of the conversation."""
        self._add_message("note", text)

    def _add_message(self, role, text):
        frame = QFrame()
        frame.setObjectName("AIMessage")
        colour = {"user": "palette(light)", "assistant": "palette(alternate-base)"}.get(role)
        frame.setStyleSheet(f"#AIMessage {{ background: {colour}; border-radius: 8px; }}" if colour else "")
        box = QVBoxLayout(frame)
        box.setContentsMargins(12, 8, 12, 8)
        if colour:
            box.addWidget(_label("You" if role == "user" else "Assistant", muted=True))
        label = _label(text, muted=not colour)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
        box.addWidget(label)
        self.messages.insertWidget(self.messages.count() - 1, frame)
        return frame

    def _new_chat(self):
        self._cancel()
        self._chat = []
        while self.messages.count() > 1:
            w = self.messages.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        self._discard()
        self._add_message("note", "Describe the motion you want. You get a question or a proposal, and nothing changes in the "
                                  "scene until you apply it.")

    def _refresh_state(self):
        s, busy = self.settings, self._job is not None
        reason = ("Online requests are off. Turn them on under Connection." if not s.online
                  else "Add an API key under Connection." if not s.active_key()
                  else "Choose a model under Connection." if not s.model.strip() else "")
        self.status.setText("Waiting for the model…" if busy else reason)
        self.send_button.setEnabled(not busy and not reason and bool(self.input.toPlainText().strip()))
        self.send_button.setVisible(not busy)
        self.cancel_button.setVisible(busy)
        self.input.setReadOnly(busy)

    def _review_request(self):
        if not self.send_button.isEnabled() or self._review is not None:
            return
        text, s = self.input.toPlainText().strip(), self.settings
        try:
            key = client.check_key(s.active_key())
            self._sync_scene()
            chat = [*self._chat, {"role": "user", "content": text}]
            messages = build_messages(s.prompts[s.task], self.context().data, chat, include_schema=not s.strict)
            request = client.prepare(s.model, messages, schema=SCHEMA if s.strict else None, private=s.private, key=key)
        except (client.AIError, ValueError) as e:
            self._add_message("note", str(e))
            return
        self._review = ReviewDialog(request, self)
        self._review.setWindowModality(Qt.WindowModal)
        self._review.finished.connect(lambda code: self._reviewed(code, request, key, text))
        self._review.show()

    def _reviewed(self, code, request, key, text):
        review, self._review = self._review, None
        review.deleteLater()
        if code != QDialog.Accepted or not self.settings.online:
            return
        self._chat.append({"role": "user", "content": text})
        self._pending = self._add_message("user", text)
        self.input.clear()
        self._features = self.context().features  # ids in the reply refer to what was sent
        self._job = _Job(self._send_function, request, key)
        self._job.finished.connect(self._received, Qt.QueuedConnection)
        self._job.start()
        self._refresh_state()

    def _unsend(self):
        """Put the last message back in the input so it can be sent again."""
        self.input.setPlainText(self._chat.pop()["content"])
        self._pending.hide()
        self._pending.deleteLater()

    def _cancel(self):
        if self._job is not None:
            self._job.cancel.cancel()
            self._job = None
            self._unsend()
            self._add_message("note", "Request stopped. The provider may still have processed it.")
            self._refresh_state()

    def _received(self, job, result):
        if job is not self._job:                 # stopped or replaced
            return
        self._job = None
        if isinstance(result, client.AIError):
            self._unsend()
            self._add_message("note", str(result))
            self._refresh_state()
            return
        self._chat.append({"role": "assistant", "content": result.content[:20_000]})
        try:
            reply = parse_reply(result.content, self._features)
        except ValueError as e:
            self._add_message("note", f"The reply could not be used. {e}.")
            self.input.setPlainText(f"Your last reply was not valid: {e}. Send a corrected reply.")
            self._refresh_state()
            return
        questions = "\n".join(f"• {q}" for q in reply.questions)
        self._add_message("assistant", "\n\n".join(x for x in (reply.message, questions) if x) or "Here is a proposal.")
        if reply.proposal is not None:
            self._show_proposal(reply.proposal)
        self._refresh_state()
        self.input.setFocus()

    # -- proposal --------------------------------------------------------------------
    def _show_proposal(self, p: Proposal):
        self.editor.link_end = np.mean(self.bounds[self.body_b], axis=0)
        self.editor.load(p)
        self.assumptions.setText("Assumptions\n" + "\n".join(f"• {a}" for a in p.assumptions) if p.assumptions else "")
        self.assumptions.setVisible(bool(p.assumptions))
        self.stack.setCurrentIndex(1)
        self.tabs.setCurrentIndex(0)
        self._proposal_changed()

    def _discard(self):
        self.editor.proposal = self._constraint = None
        self.stack.setCurrentIndex(0)
        self.draft_changed.emit(None)

    def _proposal_changed(self, extra=()):
        self._confirmed = None
        p = self.editor.proposal
        try:
            self._constraint = build_constraint(self.scene, self.body_a, self.body_b, p)
            notes = [*extra, *warnings_for(self.scene, self.body_a, self.body_b, p, self.bounds)]
        except ValueError as e:
            self._constraint, notes = None, [str(e)]
        self._show_notes(notes)
        self.apply_button.setEnabled(self._constraint is not None)
        self.apply_button.setText("Apply")
        self.draft_changed.emit(self._constraint)

    def _show_notes(self, notes):
        self.notes.setText("\n".join(f"⚠ {n}" for n in notes))
        self.notes.setVisible(bool(notes))

    def _apply(self):
        if self._constraint is None:
            return
        try:
            if self._sync_scene():
                self._proposal_changed(["The bodies changed after this proposal was made. Check the values, then apply again."])
                return
            c = self._constraint
            if self._validator is not None and self._confirmed is None:
                found = list(self._validator(c) or ())
                if found:
                    self._confirmed = found
                    self._show_notes(found)
                    self.apply_button.setText("Apply anyway")
                    return
        except ValueError as e:
            self._show_notes([str(e)])
            return
        self._discard()                          # a second click cannot add it twice
        self.accept()
        self.constraint_ready.emit(c)

    def done(self, code):
        self._cancel()                           # keeps the text, in case the chat is shown again
        if self._review is not None:
            self._review.reject()
        self.draft_changed.emit(None)
        super().done(code)
