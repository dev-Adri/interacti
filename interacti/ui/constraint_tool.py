"""Guided creation of joints and links: choose a type, click two parts, adjust with a live preview, create."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QWidget,
)

from ..geometry import body_bounds
from ..mathx import quat_conj, quat_from_z, quat_mul, quat_normalize, quat_rotate, relative
from ..model import Constraint, Scene
from ..viewport.widget import Tool
from .overlay import IconLabel, hbox, label, tool_button, vbox
from .segmented import Segmented

# type -> (title, one-line explanation)
TYPES = {
    "hinge": ("Hinge", "Rotates about one axis, like a door or an elbow"),
    "slider": ("Slider", "Slides along one straight line, like a drawer or piston"),
    "ball": ("Ball joint", "Rotates freely in every direction, like a shoulder"),
    "universal": ("Universal joint", "Bends about two axes, like a wrist or a knuckle"),
    "fixed": ("Fixed", "Glues two parts together"),
    "spring": ("Spring", "Pulls or pushes elastically between two points"),
    "distance": ("Rod or rope", "Keeps two points at, or within, a set distance"),
}
AXIAL = ("hinge", "slider", "universal")
LINKS = ("spring", "distance")
LENGTH = {"mm": (1e3, 1), "cm": (1e2, 2), "m": (1.0, 4), "in": (1 / 0.0254, 3)}
WORLD_AXES = {"x": (1.0, 0, 0), "y": (0, 1.0, 0), "z": (0, 0, 1.0)}


@dataclass
class Pick:
    body: str | None                    # None = world
    point: np.ndarray | None = None     # world coordinates; None = chosen by name rather than by clicking
    normal: np.ndarray | None = None


class NumberField(QDoubleSpinBox):
    def __init__(self, suffix="", decimals=1, low=-1e6, high=1e6, name=""):
        super().__init__()
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSuffix(suffix)
        self.setAccessibleName(name)
        self.setKeyboardTracking(False)
        self.setMinimumWidth(64)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def show_value(self, v):
        with QSignalBlocker(self):
            self.setValue(v)


class StepRow(QPushButton):
    def __init__(self, number: int):
        super().__init__()
        self.setProperty("flat", True)
        self.setAutoDefault(False)
        self.setFixedHeight(32)
        row = hbox(self, (4, 0, 6, 0), 9)
        self.badge = label(str(number))
        self.badge.setFixedSize(20, 20)
        self.badge.setAlignment(Qt.AlignCenter)
        self.label = label("")
        self.value = label("")
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.badge)
        row.addWidget(self.label)
        row.addWidget(self.value, 1)
        for w in (self.badge, self.label, self.value):
            w.setAttribute(Qt.WA_TransparentForMouseEvents)

    def show_state(self, text: str, value: str, state: str):
        """state: "todo" | "now" | "done"."""
        from .theme import COLORS as c
        fill, ink = {"todo": (c["raised"], c["muted"]), "now": (c["accent"], c["accent_text"]),
                     "done": (c["accent_soft"], c["accent"])}[state]
        self.badge.setStyleSheet(f"background: {fill}; color: {ink}; border-radius: 10px; font-weight: 600; font-size: 11px;")
        self.label.setText(text)
        self.label.setStyleSheet(f"color: {c['text'] if state == 'now' else c['muted']};"
                                 + (" font-weight: 600;" if state == "now" else ""))
        self.value.setText(self.value.fontMetrics().elidedText(value, Qt.ElideRight, 150))
        self.setAccessibleName(f"{text} {value}")
        self.setCursor(Qt.PointingHandCursor if state == "done" else Qt.ArrowCursor)
        self.setToolTip("Choose again" if state == "done" else "")


class ConstraintTool(QFrame):
    """The card, and the state behind it. The main window routes picks and keys here while ``active``."""
    created = Signal(str)
    finished = Signal()                 # created, cancelled or re-anchored
    hint_changed = Signal(str)

    def __init__(self, session, viewport, parent=None):
        super().__init__(parent)
        self.session, self.viewport = session, viewport
        self.active = False
        self.mode = "balanced"
        self.type = "hinge"
        self.step = 1
        self.first: Pick | None = None
        self.second: Pick | None = None
        self.clicked: Pick | None = None        # most recent surface click
        self.reanchor: str | None = None        # existing constraint whose anchor is being picked again
        self.anchor_key = "clicked"
        self.anchor = np.zeros(3)
        self.axis_key = "z"
        self.axis = np.array([0.0, 0, 1])
        self.flipped = False
        self._selecting = False
        self.setObjectName("Card")
        self.setMaximumWidth(368)
        self._build()
        session.selection_changed.connect(self._selection)
        session.scene_changed.connect(self._scene_changed)
        session.state_changed.connect(self._state_changed)
        self.hide()

    # -- widgets --------------------------------------------------------------
    def _build(self):
        outer = vbox(self, (14, 12, 10, 12), 8)
        head = hbox(spacing=9)
        self.icon = IconLabel("hinge", 24)
        self.title = label("", heading=True)
        head.addWidget(self.icon)
        head.addWidget(self.title, 1)
        x = tool_button(icon_name="close", tip="Cancel (Esc)", size=16)
        x.clicked.connect(self.cancel)
        head.addWidget(x)
        outer.addLayout(head)
        self.note = label("", muted=True, wrap=True)
        outer.addWidget(self.note)
        self.rows = [StepRow(i) for i in (1, 2, 3)]
        steps = vbox(spacing=0)
        for i, r in enumerate(self.rows):
            r.clicked.connect(lambda _=False, n=i + 1: self._back_to(n))
            steps.addWidget(r)
        outer.addLayout(steps)
        self.prompt = label("", wrap=True)
        outer.addWidget(self.prompt)
        self.world_button = QPushButton("Attach to the world instead")
        self.world_button.setProperty("primary", True)
        self.world_button.setMinimumHeight(34)
        self.world_button.setAutoDefault(False)
        self.world_button.clicked.connect(lambda: self.take(None, None, None))
        outer.addWidget(self.world_button)
        self.world_hint = label("", muted=True, wrap=True)
        outer.addWidget(self.world_hint)
        self.dynamic_warning = label("", wrap=True)
        outer.addWidget(self.dynamic_warning)
        self.make_dynamic_button = QPushButton("Make dynamic and create")
        self.make_dynamic_button.setProperty("primary", True)
        self.make_dynamic_button.setMinimumHeight(34)
        self.make_dynamic_button.setAutoDefault(False)
        self.make_dynamic_button.setAccessibleName("Make dynamic and create")
        self.make_dynamic_button.setToolTip("Make the first part dynamic and create this joint to the World in one undo step")
        self.make_dynamic_button.clicked.connect(self._make_dynamic_and_create)
        outer.addWidget(self.make_dynamic_button)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.form = QWidget()
        self.scroll.setWidget(self.form)
        f = vbox(self.form, (0, 0, 8, 0), 6)
        outer.addWidget(self.scroll, 1)

        def group(title):
            w = QWidget()
            v = vbox(w, spacing=4)
            t = label(title, muted=True)
            v.addWidget(t)
            f.addWidget(w)
            w.title = t
            return w, v

        self.anchor_box, v = group("Anchor point")
        self.anchor_choice = Segmented((
            ("clicked", "Clicked", "The point you clicked. Click a part again to move it"),
            ("a", "Centre 1", "Centre of the first part"),
            ("b", "Centre 2", "Centre of the second part"),
            ("mid", "Midpoint", "Halfway between both centres"),
        ), stretch=True)
        self.anchor_choice.changed.connect(self._choose_anchor)
        v.addWidget(self.anchor_choice)

        self.ends_box, v = group("Attach at")
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        self.end_choice = {}
        for i, (side, text) in enumerate((("a", "First"), ("b", "Second"))):
            s = Segmented((("clicked", "Clicked point", "The point you clicked. Click the part again to move it"),
                           ("centre", "Centre", "Centre of the part")), stretch=True)
            s.changed.connect(lambda _: self.update_draft())
            self.end_choice[side] = s
            grid.addWidget(label(text), i, 0)
            grid.addWidget(s, i, 1)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)

        self.position_box, v = group("Position")
        row = hbox(spacing=5)
        self.position = []
        for ax in "XYZ":
            n = NumberField(name=f"Anchor {ax}")
            n.setPrefix(f"{ax} ")
            n.setButtonSymbols(QDoubleSpinBox.NoButtons)
            n.setStyleSheet("padding-right: 4px;")
            n.valueChanged.connect(self._typed_position)
            self.position.append(n)
            row.addWidget(n)
        v.addLayout(row)

        self.axis_box, v = group("Axis")
        row = hbox(spacing=6)
        self.axis_choice = Segmented((
            ("x", "X", "Along world X"), ("y", "Y", "Along world Y"), ("z", "Z", "Along world Z (up)"),
            ("normal", "Surface", "Straight out of the surface you clicked"),
        ), stretch=True)
        self.axis_choice.changed.connect(self._choose_axis)
        self.flip_button = tool_button(icon_name="flip", tip="Flip the axis: reverses the positive direction", size=18)
        self.flip_button.setCheckable(True)
        self.flip_button.toggled.connect(self._flip)
        row.addWidget(self.axis_choice, 1)
        row.addWidget(self.flip_button)
        v.addLayout(row)

        self.limits_box = QWidget()
        v = vbox(self.limits_box, spacing=4)
        self.limited = QCheckBox("Limit the motion")
        self.limited.toggled.connect(self._toggle_limits)
        v.addWidget(self.limited)
        row = hbox(spacing=6)
        self.lower, self.upper = NumberField(name="Lower limit"), NumberField(name="Upper limit")
        self.to_label = label("to", muted=True)
        self.lower.valueChanged.connect(lambda x: self._limit_edited(self.lower))
        self.upper.valueChanged.connect(lambda x: self._limit_edited(self.upper))
        row.addWidget(self.lower, 1)
        row.addWidget(self.to_label)
        row.addWidget(self.upper, 1)
        v.addLayout(row)
        f.addWidget(self.limits_box)

        self.link_box = QWidget()
        g = QGridLayout(self.link_box)
        g.setContentsMargins(0, 0, 0, 0)
        g.setSpacing(6)
        self.link_kind = Segmented((("rod", "Rigid rod", "Always exactly this long"),
                                    ("rope", "Rope", "Can go slack, but never longer than this")), "rod", stretch=True)
        self.link_kind.changed.connect(lambda _: self.update_draft())
        self.stiffness = NumberField(" N/m", 1, 0, 1e7, "Stiffness")
        self.damping = NumberField(" N·s/m", 2, 0, 1e6, "Damping")
        for n in (self.stiffness, self.damping):
            n.valueChanged.connect(lambda _: self.update_draft())
        self.length_label = label("")
        self._link_rows = [(label("Kind"), self.link_kind), (label("Stiffness"), self.stiffness),
                           (label("Damping"), self.damping), (label("Length"), self.length_label)]
        for i, (a, b) in enumerate(self._link_rows):
            g.addWidget(a, i, 0)
            g.addWidget(b, i, 1)
        g.setColumnStretch(1, 1)
        f.addWidget(self.link_box)

        self.extra_box = QWidget()
        v = vbox(self.extra_box, spacing=6)
        self.name = QLineEdit()
        self.name.setAccessibleName("Name")
        row = hbox(spacing=6)
        row.addWidget(label("Name", muted=True))
        row.addWidget(self.name, 1)
        v.addLayout(row)
        self.collide = QCheckBox("Let the two parts collide with each other")
        v.addWidget(self.collide)
        f.addWidget(self.extra_box)
        f.addStretch(1)

        self.align = QCheckBox("Also align the axis with the surface")
        outer.addWidget(self.align)
        foot = hbox(spacing=8)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip("Esc")
        self.create_button = QPushButton("Create")
        self.create_button.setToolTip("Enter")
        self.create_button.setProperty("primary", True)
        for b in (self.cancel_button, self.create_button):
            b.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.cancel)
        self.create_button.clicked.connect(self.create)
        foot.addStretch(1)
        foot.addWidget(self.cancel_button)
        foot.addWidget(self.create_button)
        outer.addLayout(foot)

    def sizeHint(self):
        hint = super().sizeHint()
        if not self.scroll.isHidden():      # a scroll area under-reports; ask for the whole form
            hint.setHeight(hint.height() - self.scroll.sizeHint().height() + self.form.sizeHint().height() + 2)
        hint.setWidth(self.maximumWidth())
        return hint

    # -- starting and stopping -------------------------------------------------------
    def _ready(self):
        """Joints are placed on parts that stand still."""
        self.session.stop_to_edit()

    def begin(self, type: str) -> None:
        if self.active:
            self._close()
        if not self.session.scene.bodies:
            self.session.message.emit("info", "Add a part first, then connect it to something.")
            return
        self._ready()
        chosen = [b for b in self.session.selected_bodies]
        self.type, self.reanchor = type, None
        self.first = self.second = self.clicked = None
        self.flipped = False
        with QSignalBlocker(self.flip_button):
            self.flip_button.setChecked(False)
        for c in self.end_choice.values():
            c.set_value(None)
        self.link_kind.set_value("rod")
        self.limited.setChecked(False)
        self.collide.setChecked(False)
        self.name.setText(self.session.unique_name(TYPES[type][0], self.session.scene.constraints))
        self.stiffness.show_value(200.0)
        self.damping.show_value(1.0)
        self._setup_limits()
        self.active = True
        if len(chosen) == 2:
            self.first, self.second = Pick(chosen[0]), Pick(chosen[1])
            self._enter_adjust()
        elif len(chosen) == 1:
            self.first = Pick(chosen[0])
            self._go(2)
        else:
            self._go(1)
        self._open()

    def begin_reanchor(self, cid: str) -> None:
        if self.active:
            self._close()
        if cid not in self.session.scene.constraints:
            return
        self._ready()
        self.reanchor, self.active, self.type = cid, True, self.session.scene.constraints[cid].type
        self.align.setChecked(False)
        self._go(1)
        self._open()

    def _open(self):
        self.show()
        self.raise_()
        self.viewport.set_tool(Tool.PICK)
        self.viewport.setFocus()

    def _close(self):
        self.active = False
        self.reanchor = None
        self.viewport.set_draft_constraint(None)
        self.hide()
        self.finished.emit()

    def cancel(self):
        if self.active:
            self._close()

    # -- steps ----------------------------------------------------------------------
    def _part(self, pick: Pick | None) -> str:
        if pick is None:
            return ""
        return self.session.scene.bodies[pick.body].name if pick.body else "World"

    def _back_to(self, n: int):
        if self.reanchor or n >= self.step:
            return
        if n == 1:
            self.first = self.second = None
        else:
            self.second = None
        self.clicked = self.first if self.first and self.first.point is not None else None
        self._go(n)

    def _go(self, step: int):
        self.step = step
        title, text = TYPES[self.type]
        again = self.reanchor is not None
        self.icon.set_icon(self.type)
        self.title.setText(f"Move anchor: {self.session.scene.constraints[self.reanchor].name}" if again else f"New {title.lower()}")
        self.note.setText(text)
        self.note.setVisible(not again and step < 3)
        for i, (r, words, pick) in enumerate(zip(self.rows, ("First part", "Second part", "Adjust and create"),
                                                 (self.first, self.second, None)), 1):
            r.setVisible(not again)
            r.show_state(words, self._part(pick), "now" if i == step else "done" if i < step else "todo")
        link = self.type in LINKS
        if again:
            prompt = "Click the new anchor point on a part. The parts stay where they are."
        elif step == 1:
            prompt = "Click the first part, right where it should be attached." if link else "Click the first part."
        elif step == 2:
            prompt = ("Click where on the second part it attaches, or click the World (no second part needed)." if link else
                      "Click where on the second part the joint goes, or click the World (no second part needed).")
        elif self.second is not None and self.second.body is None:
            name = self._part(self.first)
            prompt = (f"Click {name} to place the anchor exactly on its surface, or create the joint to the World."
                      if link else
                      f"Click {name} to move its anchor point on the surface, or create the joint to the World.")
        else:
            prompt = "Click either part to move its attachment point." if link else "Click either part to move the anchor point."
        self.prompt.setText(prompt)
        self.prompt.setProperty("muted", step == 3)
        self.prompt.style().polish(self.prompt)
        self.hint_changed.emit(prompt)
        world = not again and step == 2 and self.first is not None and self.first.body is not None
        self.world_button.setVisible(world)
        if world:
            title = TYPES[self.type][0]
            text = f"{title} to world"
            self.world_button.setText(text)
            self.world_button.setAccessibleName(text)
            name = self._part(self.first)
            self.world_button.setToolTip(f"No second part needed: attaches {name} to the World in space, not to the ground")
            if self._has_click():
                self.world_hint.setText(f"No second part needed — keeps the exact clicked point on {name}.")
            else:
                self.world_hint.setText(f"No second part needed — create it now, or click {name}'s surface to place the anchor exactly.")
        self.world_hint.setVisible(world)
        static_world = (not again and step in (2, 3) and self.type in ("hinge", "slider")
                        and self.first is not None and self.first.body is not None
                        and (self.second is None or self.second.body is None)
                        and self.session.scene.bodies.get(self.first.body) is not None
                        and self.session.scene.bodies[self.first.body].motion == "static")
        if static_world:
            name = self._part(self.first)
            if step == 3:
                self.dynamic_warning.setText(
                    f"{name} is static, so the joint to the World cannot move. Motion needs a dynamic part — "
                    "make it dynamic to create a moving joint.")
            else:
                self.dynamic_warning.setText(
                    f"{name} is static. A {self.type} to the World on a static part cannot move; it needs a dynamic part.")
        self.dynamic_warning.setVisible(static_world)
        self.make_dynamic_button.setVisible(static_world and step == 3)
        self.scroll.setVisible(not again and step == 3)
        self.align.setVisible(again and self.type in AXIAL)
        self.create_button.setVisible(not again and step == 3)
        self._selecting = True
        if not again:
            self.session.select([p.body for p in (self.first, self.second) if p and p.body])
        self._selecting = False
        if step < 3:
            self.viewport.set_draft_constraint(None)
        self.updateGeometry()
        if self.parentWidget() and hasattr(self.parentWidget(), "arrange"):
            self.parentWidget().arrange()

    def take(self, body: str | None, point, normal) -> None:
        """A part was chosen: by a click on its surface, from the tree (no point), or the world."""
        if not self.active:
            return
        pick = Pick(body, None if point is None else np.array(point, float), None if normal is None else np.array(normal, float))
        if self.reanchor:
            if pick.point is not None:
                self._apply_reanchor(pick)
            return
        if self.step == 1:
            if body is None:
                self.prompt.setText("That is the World. Click a part first; the World can be the second side.")
                return
            self.first = self.clicked = pick
            self._go(2)
        elif self.step == 2:
            if body == self.first.body:
                if pick.point is None:
                    self.prompt.setText(f"{self._part(pick)} is already the first part. Click a different part, or the World.")
                    return
                self.first.point, self.first.normal = pick.point, pick.normal
                self.clicked = pick
                self._go(2)
                return
            if body is None:
                # The button (or a click on the World) makes a one-part joint: body None is the World,
                # never the ground contact, and any clicked point on the first part stays the anchor.
                if self.type in LINKS and pick.point is not None:
                    self.second = Pick(None, pick.point, pick.normal)
                    self.clicked = pick
                else:
                    self.second = Pick(None)
                    if self.first.point is not None and self.clicked is None:
                        self.clicked = self.first
            else:
                self.second = pick
                if pick.point is not None:
                    self.clicked = pick
            self._enter_adjust()
        else:
            for side, current in (("a", self.first), ("b", self.second)):
                if body == current.body and pick.point is not None:
                    current.point, current.normal = pick.point, pick.normal
                    self.clicked = pick
                    if self.type in LINKS:
                        self.end_choice[side].set_value("clicked")
                    else:
                        self.anchor_key = "clicked"
                        if self.axis_key == "normal":
                            self.axis = self._unit(pick.normal)
                    self._show_choices()
                    self.update_draft()
                    return
            self.prompt.setText("That part is not in this joint. Click step 1 or 2 above to choose other parts.")

    # -- adjusting -----------------------------------------------------------------------
    @staticmethod
    def _unit(v):
        n = np.linalg.norm(v) if v is not None else 0
        return np.array(v, float) / n if n > 1e-9 else np.array([0.0, 0, 1])

    def _centre(self, pick: Pick):
        return np.array(self.session.scene.bodies[pick.body].position, float) if pick.body else None

    def _has_click(self) -> bool:
        return self.clicked is not None and self.clicked.point is not None

    def _enter_adjust(self):
        a, b = self._centre(self.first), self._centre(self.second)
        self.anchor_key = "clicked" if self._has_click() else ("mid" if b is not None else "a")
        normal = self.clicked.normal if self._has_click() else None
        ahead = (b if b is not None else self.anchor_point()) - a       # from the first part towards the other
        ahead = ahead / np.linalg.norm(ahead) if np.linalg.norm(ahead) > 1e-6 else np.zeros(3)
        if normal is not None and not (self.type != "slider" and abs(self._unit(normal) @ ahead) > 0.8):
            self.axis_key, self.axis = "normal", self._unit(normal)
        else:                               # a hinge along the line between the parts would only spin in place
            score = [abs(np.dot(v, ahead)) for v in WORLD_AXES.values()]
            pick = int(np.argmax(score) if self.type == "slider" and any(score) else np.argmin(np.round(score, 3)))
            self.axis_key = "xyz"[pick]
            self.axis = np.array(WORLD_AXES[self.axis_key])
        for side, p in (("a", self.first), ("b", self.second)):
            self.end_choice[side].set_value("clicked" if p.point is not None else "centre")
        if self.type in LINKS and self.second.body is None and self.second.point is None:
            lo, hi = body_bounds(self.session.scene, self.session.scene.bodies[self.first.body])
            top = self.first.point if self.first.point is not None else (lo + hi) / 2
            self.second.point = top + [0, 0, max(0.1, float(np.max(hi - lo)))]
            self.end_choice["b"].set_value("clicked")
        t = self.type
        link = t in LINKS
        self.anchor_box.setVisible(not link)
        self.ends_box.setVisible(link)
        self.axis_box.setVisible(t in AXIAL)
        self.limits_box.setVisible(t in ("hinge", "slider", "ball", "universal"))
        self.link_box.setVisible(link)
        for i, (x, y) in enumerate(self._link_rows):
            show = {"spring": (1, 2, 3), "distance": (0, 3)}.get(t, ())
            x.setVisible(i in show)
            y.setVisible(i in show)
        self.position_box.setVisible(self.mode != "simple" and (not link or self.second.body is None))
        self.position_box.title.setText("Point in the world" if link else "Position")
        self.extra_box.setVisible(self.mode == "engineering")
        self._show_choices()
        self._go(3)
        self.update_draft()

    def _show_choices(self):
        self.anchor_choice.set_value(self.anchor_key)
        self.anchor_choice.set_available("clicked", self._has_click())
        for k in ("b", "mid"):
            self.anchor_choice.set_available(k, self.second.body is not None)
        self.axis_choice.set_value(self.axis_key)
        self.axis_choice.set_available("normal", self._has_click() and self.clicked.normal is not None)
        self.end_choice["a"].set_available("clicked", self.first.point is not None)
        self.end_choice["b"].set_available("clicked", self.second.point is not None)
        self.end_choice["b"].set_available("centre", self.second.body is not None)

    def _choose_anchor(self, key):
        self.anchor_key = key
        self.update_draft()

    def _choose_axis(self, key):
        self.axis_key = key
        self.axis = self._unit(self.clicked.normal) if key == "normal" else np.array(WORLD_AXES[key])
        self.update_draft()

    def _flip(self, on):
        self.flipped = on
        self.update_draft()

    def _setup_limits(self):
        scale, decimals = LENGTH.get(self.session.scene.world.length_unit, LENGTH["mm"])
        unit = f" {self.session.scene.world.length_unit}"
        for n in self.position:
            n.setDecimals(decimals)
        if self.type == "slider":
            spec, low, high, values = (unit, decimals), -100 * scale, 100 * scale, (-0.05 * scale, 0.05 * scale)
        else:
            spec, low, high, values = ("°", 1), -360, 360, (-45, 45)
        for n, v in zip((self.lower, self.upper), values):
            with QSignalBlocker(n):
                n.setSuffix(spec[0])
                n.setDecimals(spec[1])
                n.setRange(0 if self.type == "ball" else low, 180 if self.type == "ball" else high)
                n.setSingleStep(5 if spec[0] == "°" else 5 * 10.0 ** (1 - max(1, decimals)))
                n.setValue(v)
        self.limited.setText({"hinge": "Limit the angle", "slider": "Limit the travel", "ball": "Limit the swing to a cone",
                              "universal": "Limit the first angle"}.get(self.type, ""))
        self._toggle_limits(self.limited.isChecked())

    def _toggle_limits(self, on):
        both = self.type != "ball"
        self.lower.setVisible(both)
        self.to_label.setVisible(both)
        for w in (self.lower, self.upper, self.to_label):
            w.setEnabled(on)
        self.update_draft()

    def _limit_edited(self, field):
        if self.lower.value() > self.upper.value():
            (self.upper if field is self.lower else self.lower).show_value(field.value())
        self.update_draft()

    def _typed_position(self, *_):
        scale = LENGTH.get(self.session.scene.world.length_unit, LENGTH["mm"])[0]
        p = np.array([n.value() for n in self.position]) / scale
        if self.type in LINKS:
            self.second.point = p
            self.end_choice["b"].set_value("clicked")
        else:
            self.anchor, self.anchor_key = p, "typed"
            self.anchor_choice.set_value(None)
        self.update_draft()

    def anchor_point(self):
        if self.anchor_key == "typed":
            return self.anchor
        a, b = self._centre(self.first), self._centre(self.second)
        if self.anchor_key == "clicked" and self._has_click():
            return self.clicked.point
        if self.anchor_key == "b" and b is not None:
            return b
        if self.anchor_key == "mid" and b is not None:
            return (a + b) / 2
        return a

    def _end(self, side):
        pick = self.first if side == "a" else self.second
        centre = self._centre(pick)
        if centre is None or (self.end_choice[side].value() == "clicked" and pick.point is not None):
            return pick.point
        return centre

    def build(self) -> Constraint | None:
        """The constraint as currently configured, or None before both parts are chosen."""
        if not self.active or self.step != 3 or self.reanchor:
            return None
        a, b = self.first.body, self.second.body
        poses = Scene(bodies=self.session.scene.bodies)     # borrow connect() without touching the document
        name = self.name.text().strip() or TYPES[self.type][0]
        kw = {"name": name, "collide_connected": self.collide.isChecked()}
        if self.type in LINKS:
            pa, pb = self._end("a"), self._end("b")
            length = float(np.linalg.norm(pb - pa))
            q = quat_from_z(pb - pa)
            if self.type == "spring":
                kw.update(rest=length, stiffness=self.stiffness.value(), damping=self.damping.value())
            else:
                kw.update(limited=True, lower=0.0 if self.link_kind.value() == "rope" else length, upper=length, rest=length)
            c = poses.connect(self.type, a, b, pa, q, **kw)
            p, r = relative(*poses.body_frame(b), pb, q)
            c.pos_b, c.rot_b = p.tolist(), r.tolist()
            return c
        axis = self.axis * (-1 if self.flipped else 1) if self.type in AXIAL else np.array([0.0, 0, 1])
        if self.limited.isChecked() and self.type != "fixed":
            scale = (1 / LENGTH.get(self.session.scene.world.length_unit, LENGTH["mm"])[0] if self.type == "slider"
                     else np.pi / 180)
            kw.update(limited=True, lower=0.0 if self.type == "ball" else float(self.lower.value() * scale),
                      upper=float(self.upper.value() * scale))
        return poses.connect(self.type, a, b, self.anchor_point(), quat_from_z(axis), **kw)

    def update_draft(self):
        c = self.build()
        if c is None:
            return
        scale, decimals = LENGTH.get(self.session.scene.world.length_unit, LENGTH["mm"])
        point = self._end("b") if self.type in LINKS else self.anchor_point()
        for n, v in zip(self.position, point):
            n.show_value(v * scale)
        if self.type in LINKS:
            self.length_label.setText(f"{c.rest * scale:.{decimals}f} {self.session.scene.world.length_unit}"
                                      + (" (as placed now)" if self.type == "spring" else ""))
            self.create_button.setEnabled(c.rest > 1e-6)
        else:
            self.create_button.setEnabled(True)
        self.viewport.set_draft_constraint(c)

    def confirm(self):
        """Enter."""
        focus = self.focusWidget()
        if focus:
            focus.clearFocus()          # commits a value that is still being typed
        if self.step == 3 and self.create_button.isEnabled():
            self.create()

    def create(self):
        c = self.build()
        if c is None:
            return
        self._close()
        self.session.add_constraint(c)
        if c.id in self.session.scene.constraints:
            self.created.emit(c.id)

    def _make_dynamic_and_create(self):
        c = self.build()
        if c is None or self.type not in ("hinge", "slider"):
            return
        if self.first is None or self.first.body is None:
            return
        body = self.first.body
        if self.session.scene.bodies.get(body) is None:
            return
        self._close()
        self.session.stop_to_edit()
        with self.session.edit(f"Add {c.type}") as scene:
            scene.bodies[body].motion = "dynamic"
            scene.constraints[c.id] = c
        if c.id in self.session.scene.constraints:
            self.session.select([], [c.id])
            self.created.emit(c.id)

    # -- existing constraints ---------------------------------------------------------------
    def _apply_reanchor(self, pick: Pick):
        cid, align = self.reanchor, self.align.isChecked() and self.type in AXIAL and pick.normal is not None
        scene = self.session.scene
        c = scene.constraints[cid]
        if pick.body not in (c.body_a, c.body_b):
            names = [scene.bodies[i].name if i else "the World" for i in (c.body_a, c.body_b)]
            self.prompt.setText(f"This joint connects {names[0]} and {names[1]}. Click one of those.")
            return
        with self.session.edit(f"Move anchor of {c.name}") as s:
            c = s.constraints[cid]
            if c.type in LINKS:
                side = "a" if pick.body == c.body_a else "b"
                p, _ = relative(*s.body_frame(pick.body), pick.point, (1, 0, 0, 0))
                setattr(c, f"pos_{side}", p.tolist())
            else:
                # moving both frames together keeps the joint's current value, so nothing jumps
                pa, qa = s.world_frame(c, "a")
                turn = quat_mul(quat_from_z(pick.normal), quat_conj(qa)) if align else np.array([1.0, 0, 0, 0])
                frames = {side: s.world_frame(c, side) for side in "ab"}
                for side, body in (("a", c.body_a), ("b", c.body_b)):
                    p, q = frames[side]
                    p, q = relative(*s.body_frame(body), pick.point + quat_rotate(turn, p - pa), quat_normalize(quat_mul(turn, q)))
                    setattr(c, f"pos_{side}", p.tolist())
                    setattr(c, f"rot_{side}", q.tolist())
        self._close()
        self.session.select([], [cid])

    # -- outside changes -----------------------------------------------------------------------
    def set_mode(self, mode: str):
        self.mode = mode
        if self.active and self.step == 3 and not self.reanchor:
            self.position_box.setVisible(mode != "simple" and (self.type not in LINKS or self.second.body is None))
            self.extra_box.setVisible(mode == "engineering")
            self._go(3)

    def _selection(self):
        """Choosing a part in the tree counts as picking it."""
        if self.active and not self._selecting and not self.reanchor and self.step < 3 and self.session.selected_bodies:
            body = self.session.selected_bodies[-1]
            if self.step == 1 or body != self.first.body:
                self.take(body, None, None)

    def _scene_changed(self):
        if not self.active:
            return
        s = self.session.scene
        gone = [p for p in (self.first, self.second) if p and p.body and p.body not in s.bodies]
        if gone or (self.reanchor and self.reanchor not in s.constraints):
            self.cancel()
        else:
            self.update_draft()

    def _state_changed(self):
        if self.active and self.session.simulating:
            self.cancel()
