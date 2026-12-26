"""Mate parts: click a feature on each of two parts, see them line up, then align them and optionally join them.

The document is only touched by ``apply()``, in one undo step. Until then the result is shown by posing the viewport.
See docs/MATING.md for how to this is connected to the main window.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFrame, QGridLayout, QPushButton, QScrollArea, QWidget

from ..ai.features import body_features, world_mesh
from ..mathx import quat_axis_angle, quat_conj, quat_from_z, quat_mul, quat_normalize, quat_rotate
from ..model import Constraint, Scene
from ..viewport.gizmo import Tool
from .constraint_tool import TYPES, StepRow
from .icons import icon
from .overlay import IconLabel, hbox, label, tool_button, vbox
from .segmented import Segmented
from .widgets import QuantityEdit, SliderRow, format_quantity

JOINTS = ("fixed", "hinge", "slider", "ball", "universal")
LIMITED = {"hinge": "Limit the angle", "slider": "Limit the travel", "ball": "Limit the swing to a cone",
           "universal": "Limit the first angle"}
SAME_POSITION, SAME_ANGLE = 2e-6, 1e-4      # metres, radians: "already lined up"
PLACEMENT = ("shape", "size", "asset", "position", "rotation", "scale")      # changing these invalidates a pick
IDENTITY = np.array([1.0, 0, 0, 0])


# -- geometry -----------------------------------------------------------------------------------------
@dataclass
class Anchor:
    """Something on a part that can be mated. World coordinates."""
    body: str | None                # None = the ground
    kind: str                       # "axis" (hole, shaft), "face" (axis = outward normal) or "point" (ball centre)
    feature: str                    # hole, shaft, sphere, socket, apex, face, surface
    point: np.ndarray
    axis: np.ndarray | None
    click: np.ndarray
    radius: float | None = None
    area: float | None = None

    def reference(self, line_up: str) -> np.ndarray:
        """The point that is brought together with the other part's."""
        if line_up != "clicked" or self.kind == "point":
            return self.point
        along = self.axis * ((self.click - self.point) @ self.axis)
        return self.point + along if self.kind == "axis" else self.click - along

    def describe(self, unit: str) -> str:
        name = {"hole": "Hole", "shaft": "Shaft", "sphere": "Ball", "socket": "Socket", "apex": "Tip", "face": "Flat side",
                "surface": "Clicked surface"}[self.feature]
        if self.body is None:
            return "Ground"
        if self.radius:
            return f"{name} Ø {format_quantity(2 * self.radius, 'length', unit)}"
        if self.area:
            across = format_quantity(float(np.sqrt(self.area)), "length", unit)
            return f"{name}, about {across} across"
        return name


def anchors_at(scene: Scene, body_id: str | None, point, normal) -> list[Anchor]:
    """What a click may have meant, best guess first: what lies under it, the bare surface, then the part's other features."""
    point, normal = np.array(point, float), np.array(normal, float)
    normal = normal / np.linalg.norm(normal)
    bare = Anchor(body_id, "face", "surface", point, normal, point)
    if body_id is None:
        return [bare]
    body = scene.bodies[body_id]
    mesh = world_mesh(scene, body)
    size = float(np.linalg.norm(np.ptp(mesh.bounds, axis=0)))
    under, others = [], []
    for f in body_features(scene, body, "A", mesh)[0]:
        kind = {"hole": "axis", "shaft": "axis", "apex": "axis", "sphere": "point", "socket": "point", "face": "face"}.get(f.kind)
        if kind is None:
            continue
        a = Anchor(body_id, kind, f.kind, np.array(f.point, float), None if f.axis is None else np.array(f.axis, float),
                   point, f.radius, f.area)
        rel = point - a.point
        gap = float(np.linalg.norm(rel))
        hit = False
        if kind == "face":
            hit = normal @ a.axis > 0.99 and abs(rel @ a.axis) < 1e-3 * size
            gap = max(0.0, gap - np.sqrt((a.area or 0.0) / np.pi))      # coplanar sides: the one we are inside
        elif kind == "point":
            gap = abs(gap - a.radius)
            hit = gap < 0.1 * a.radius
        elif f.radius and f.length:
            along = float(rel @ a.axis)
            gap = abs(float(np.linalg.norm(rel - a.axis * along)) - a.radius)
            # the tolerance allows for coarse facets, whose middle is closer to the axis than their corners
            hit = gap < 0.1 * a.radius and abs(along) < 0.51 * f.length + 1e-6 and abs(normal @ a.axis) < 0.35
        (under if hit else others).append((gap, len(under) + len(others), a))
    return [a for *_, a in sorted(under, key=lambda x: x[:2])] + [bare] + [a for *_, a in sorted(others, key=lambda x: x[:2])]


@dataclass
class Motion:
    """A rigid move: turn about ``pivot``, which ends up at ``target``. ``axis`` is the common axis afterwards."""
    pivot: np.ndarray
    turn: np.ndarray
    target: np.ndarray
    axis: np.ndarray

    def apply(self, p, q):
        return self.target + quat_rotate(self.turn, np.asarray(p, float) - self.pivot), quat_normalize(quat_mul(self.turn, q))

    def undo(self, p):
        return self.pivot + quat_rotate(quat_conj(self.turn), np.asarray(p, float) - self.target)

    def still(self) -> bool:
        return (np.linalg.norm(self.target - self.pivot) < SAME_POSITION
                and 2 * np.linalg.norm(quat_normalize(self.turn)[1:]) < SAME_ANGLE)


def _shortest_turn(a, b) -> np.ndarray:
    """Smallest rotation taking direction a onto b. Half turns go about the most vertical axis available."""
    c = float(a @ b)
    if c < -1 + 1e-9:
        up = np.eye(3)[2] - a * a[2]
        if np.linalg.norm(up) < 1e-3:
            up = np.eye(3)[0] - a * a[0]
        return quat_axis_angle(up, np.pi)
    return quat_normalize([1 + c, *np.cross(a, b)])


def mate_motion(moving: Anchor, fixed: Anchor, line_up="centre", flip=False, offset=0.0, twist=0.0) -> Motion:
    """How ``moving`` has to move. line_up: "centre" | "clicked" | "keep" (no sideways, or lengthwise, shift)."""
    turn = IDENTITY
    axis = fixed.axis if fixed.axis is not None else moving.axis if moving.axis is not None else np.array([0.0, 0, 1])
    if moving.axis is not None and fixed.axis is not None:
        faces = moving.kind == fixed.kind == "face"
        same = not faces and moving.axis @ axis >= 0        # sides face each other; axes take the shorter way round
        turn = _shortest_turn(moving.axis, axis if same != flip else -axis)
    turn = quat_normalize(quat_mul(quat_axis_angle(axis, twist), turn))
    p, target = moving.reference(line_up), fixed.reference(line_up)
    if line_up == "keep" and "point" not in (moving.kind, fixed.kind):
        along = axis * ((p - target) @ axis)
        target = p - along if moving.kind == fixed.kind == "face" else target + along
    return Motion(p, turn, target + axis * offset, axis)


def assembly_of(scene: Scene, body_id: str | None) -> tuple[set[str], str]:
    """(everything that has to move along with a part, why it cannot move or "").

    Disabled joints count too: they would be out of place when switched on again.
    """
    if body_id is None:
        return set(), "The ground cannot move."
    seen, todo, tied = {body_id}, [body_id], False
    while todo:
        for c in scene.constraints_of(todo.pop()):
            tied |= None in (c.body_a, c.body_b)
            new = {c.body_a, c.body_b} - seen - {None}
            seen |= new
            todo += new
    name = scene.bodies[body_id].name
    if tied:
        return seen, f"{name} is joined to the world, so it stays put."
    held = [scene.bodies[i].name for i in seen if scene.bodies[i].motion == "static"]
    if held and len(seen) > 1:
        return seen, f"{name} belongs to an assembly held by {held[0]}, so it stays put."
    return seen, ""


# -- the card ------------------------------------------------------------------------------------------
class MateTool(QFrame):
    """The card, and the state behind it. Same protocol as ConstraintTool: begin, take, confirm, cancel."""
    created = Signal(str)               # id of the new joint, if one was asked for
    applied = Signal()                  # parts were aligned and/or joined
    finished = Signal()                 # applied or cancelled
    hint_changed = Signal(str)

    def __init__(self, session, viewport, parent=None):
        super().__init__(parent)
        self.session, self.viewport = session, viewport
        self.active = False
        self.step = 1
        self.first: Anchor | None = None
        self.second: Anchor | None = None
        self.choices: dict[str, list[Anchor]] = {"a": [], "b": []}
        self._moving: str | None = None     # "a" | "b" chosen by the user, None = automatic
        self._joint: str | None = None      # chosen by the user, None = suggested
        self._seen: dict = {}               # the picked bodies as they were when picked
        self._plan = None
        self._busy = False
        self.setObjectName("Card")
        self.setMaximumWidth(330)
        self._build()
        session.scene_changed.connect(self._scene_changed)
        session.state_changed.connect(self._state_changed)
        session.frame.connect(self._later)
        self.hide()

    def _build(self):
        outer = vbox(self, (14, 12, 10, 12), 8)
        head = hbox(spacing=9)
        head.addWidget(IconLabel("mate", 24))
        head.addWidget(label("Mate parts", heading=True), 1)
        x = tool_button(icon_name="close", tip="Cancel (Esc)", size=16)
        x.clicked.connect(self.cancel)
        head.addWidget(x)
        outer.addLayout(head)
        self.rows = [StepRow(i) for i in (1, 2, 3)]
        steps = vbox(spacing=0)
        for i, r in enumerate(self.rows, 1):
            r.clicked.connect(lambda _=False, n=i: self._back_to(n))
            steps.addWidget(r)
        outer.addLayout(steps)
        self.prompt = label("", wrap=True)
        outer.addWidget(self.prompt)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.form = QWidget()
        self.scroll.setWidget(self.form)
        f = vbox(self.form, (0, 0, 8, 0), 7)
        outer.addWidget(self.scroll, 1)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        self.feature_choice = {}
        for i, (side, text) in enumerate((("a", "First"), ("b", "Second"))):
            c = QComboBox()
            c.setAccessibleName(f"{text} part: feature to use")
            c.setToolTip("What to line up. Pick another feature here, or click the part again")
            c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.activated.connect(lambda n, s=side: self._choose_feature(s, n))
            self.feature_choice[side] = c
            grid.addWidget(label(text, muted=True), i, 0)
            grid.addWidget(c, i, 1)
        self.moving_choice = Segmented((("a", "First", "Move the first part to the second"),
                                        ("b", "Second", "Move the second part to the first")), stretch=True)
        self.moving_choice.changed.connect(self.set_moving)
        self.line_up = Segmented((("centre", "Centres", "Bring the middles of both features together"),
                                  ("clicked", "Clicks", "Bring the two places you clicked together"),
                                  ("keep", "Keep", "Holes and shafts: only line up the axes. Flat sides: only make them flush")),
                                 "centre", stretch=True)
        self.line_up.changed.connect(lambda _: self.refresh())
        grid.addWidget(label("Moves", muted=True), 2, 0)
        grid.addWidget(self.moving_choice, 2, 1)
        grid.addWidget(label("Line up", muted=True), 3, 0)
        grid.addWidget(self.line_up, 3, 1)
        grid.setColumnStretch(1, 1)
        f.addLayout(grid)
        self.fit = label("", muted=True, wrap=True)
        f.addWidget(self.fit)

        row = hbox(spacing=6)
        self.offset = QuantityEdit("length", "Offset", tip="Distance along the shared axis. For flat sides: the gap between them")
        self.offset.valueEdited.connect(lambda _: self.refresh())
        self.flip = tool_button(icon_name="flip", tip="Flip: turn the moving part over", size=18)
        self.flip.setCheckable(True)
        self.flip.toggled.connect(lambda _: self.refresh())
        row.addWidget(self.offset, 1)
        row.addWidget(self.flip)
        f.addLayout(row)
        self.twist = SliderRow("Twist", "angle", -np.pi, np.pi, "Turn the moving part about the shared axis", stacked=True)
        self.twist.valueEdited.connect(lambda _: self.refresh())
        quarter = tool_button(icon_name="rotate", tip="Turn by another 90°", size=16)
        quarter.clicked.connect(self._quarter_turn)
        self.twist.corner.addWidget(quarter)
        f.addWidget(self.twist)

        self.joint = QComboBox()
        self.joint.setAccessibleName("Join as")
        self.joint.addItem("Do not join, only align", "none")
        for t in JOINTS:
            self.joint.addItem(icon(t), TYPES[t][0], t)
            self.joint.setItemData(self.joint.count() - 1, TYPES[t][1], Qt.ToolTipRole)
        self.joint.activated.connect(lambda _: self.set_joint(self.joint.currentData()))
        row = hbox(spacing=8)
        row.addWidget(label("Join as", muted=True))
        row.addWidget(self.joint, 1)
        f.addLayout(row)
        self.limited = QCheckBox("")
        self.limited.toggled.connect(lambda _: self.refresh())
        f.addWidget(self.limited)
        self.limit_box = QWidget()
        row = hbox(self.limit_box, spacing=6)
        self.lower, self.upper = QuantityEdit("angle", tip="Lower limit"), QuantityEdit("angle", tip="Upper limit")
        self.to_label = label("to", muted=True)
        for w, name in ((self.lower, "Lower limit"), (self.upper, "Upper limit")):
            w.field.setAccessibleName(name)
            w.valueEdited.connect(lambda _: self.refresh())
        row.addWidget(self.lower, 1)
        row.addWidget(self.to_label)
        row.addWidget(self.upper, 1)
        f.addWidget(self.limit_box)
        f.addStretch(1)

        self.status = label("", wrap=True)
        outer.addWidget(self.status)
        foot = hbox(spacing=8)
        self.cancel_button, self.apply_button = QPushButton("Cancel"), QPushButton("Align")
        self.cancel_button.setToolTip("Esc")
        self.apply_button.setToolTip("Enter")
        self.apply_button.setProperty("primary", True)
        self.cancel_button.clicked.connect(self.cancel)
        self.apply_button.clicked.connect(self.apply)
        foot.addStretch(1)
        for b in (self.cancel_button, self.apply_button):
            b.setAutoDefault(False)
            foot.addWidget(b)
        outer.addLayout(foot)

    def sizeHint(self):
        hint = super().sizeHint()
        if not self.scroll.isHidden():      # a scroll area under-reports; ask for the whole form
            hint.setHeight(hint.height() - self.scroll.sizeHint().height() + self.form.sizeHint().height() + 2)
        hint.setWidth(self.maximumWidth())
        return hint

    # -- starting and stopping ---------------------------------------------------------------------------
    def begin(self) -> None:
        """Entry point: open the card and start picking."""
        if self.active:
            self.cancel()
        if not self.session.scene.bodies:
            self.session.message.emit("info", "Add or import a part first.")
            return
        self.session.stop_to_edit()
        unit = self.session.scene.world.length_unit
        for w in (self.offset, self.lower, self.upper):
            w.setLengthUnit(unit)
        self.offset.setValue(0)
        self.twist.setValue(0)
        for w in (self.flip, self.limited):
            with QSignalBlocker(w):
                w.setChecked(False)
        self.line_up.set_value("centre")
        self._moving = self._joint = None
        self._set_joint_item("none")
        self.active = True
        self._go(1)
        self.show()
        self.raise_()
        self.viewport.setFocus()

    def cancel(self) -> None:
        if self.active:
            self._close()

    def _close(self):
        self.active = False
        self.first = self.second = self._plan = None
        self.viewport.set_draft_constraint(None)
        self.viewport.set_poses(self.session.engine.poses())
        self.viewport.set_tool(Tool.SELECT)
        self.hide()
        self.finished.emit()

    def _back_to(self, n: int):
        if n < self.step:
            self._go(n)

    def _go(self, step: int):
        self.step = step
        if step == 1:
            self.first = None
        if step < 3:
            self.second = self._plan = None
            self._moving = None
            self.viewport.set_poses(self.session.engine.poses())
            self.viewport.set_draft_constraint(self._marker(self.first) if self.first else None)
        for i, (r, text, a) in enumerate(zip(self.rows, ("First part", "Second part", "Adjust and apply"),
                                             (self.first, self.second, None)), 1):
            r.show_state(text, self._name(a) if a else "", "now" if i == step else "done" if i < step else "todo")
        self._say({1: "Click a hole, shaft, ball or flat side on the first part. Loose parts are the ones that move.",
                   2: "Now click what it should line up with on the second part, or click the ground.",
                   3: "Click either part again to use another feature."}[step])
        for w in (self.scroll, self.status, self.apply_button):
            w.setVisible(step == 3)
        self.session.select([a.body for a in (self.first, self.second) if a and a.body])
        self.viewport.set_tool(Tool.PICK)
        self._resize()

    def _say(self, text):
        self.prompt.setText(text)
        self.hint_changed.emit(text)

    def _resize(self):
        self.updateGeometry()
        if hasattr(self.parentWidget(), "arrange"):
            self.parentWidget().arrange()

    def _name(self, a: Anchor) -> str:
        return self.session.scene.bodies[a.body].name if a.body else "Ground"

    # -- picking --------------------------------------------------------------------------------------------
    def take(self, body: str | None, point, normal) -> None:
        """A surface was clicked in the viewport. Connect ``viewport.surface_picked`` here."""
        if not self.active or point is None or normal is None or (body is not None and body not in self.session.scene.bodies):
            return
        self.viewport.set_tool(Tool.PICK)
        if self.step == 3:
            side = next((s for s, a in (("a", self.first), ("b", self.second)) if a.body == body), None)
            if side is None:
                self._say("That part is not being mated. Click step 1 or 2 above to choose other parts.")
                return
            if self._plan and body in self._plan["poses"]:      # it is shown where it will be, not where it is
                motion = self._plan["motion"]
                point, normal = motion.undo(point), quat_rotate(quat_conj(motion.turn), normal)
            self._set(side, anchors_at(self.session.scene, body, point, normal))
            self.refresh()
            return
        if self.step == 2 and body == self.first.body:
            self._say(f"{self._name(self.first)} is already the first part. Click a different one.")
            return
        self._set("ab"[self.step - 1], anchors_at(self.session.scene, body, point, normal))
        self._go(self.step + 1)
        if self.step == 3:
            self.refresh()

    def _set(self, side, anchors):
        self.choices[side] = anchors
        a = anchors[0]
        self._seen[side] = copy.deepcopy(self.session.scene.bodies[a.body]) if a.body else None
        c, unit = self.feature_choice[side], self.session.scene.world.length_unit
        c.clear()
        c.addItems([x.describe(unit) for x in anchors])
        self._choose(side, a)

    def _choose(self, side, a):
        if side == "a":
            self.first = a
        else:
            self.second = a

    def _choose_feature(self, side, n):
        if self.active and self.step == 3 and 0 <= n < len(self.choices[side]):
            self._choose(side, self.choices[side][n])
            self.refresh()

    # -- settings (also usable from code) ------------------------------------------------------------------------
    def set_moving(self, side: str) -> None:
        self._moving = side
        self.refresh()

    def set_line_up(self, key: str) -> None:
        self.line_up.set_value(key)
        self.refresh()

    def set_offset(self, metres: float) -> None:
        self.offset.setValue(metres)
        self.refresh()

    def set_twist(self, radians: float) -> None:
        self.twist.setValue(radians)
        self.refresh()

    def set_flip(self, on: bool) -> None:
        self.flip.setChecked(on)

    def set_joint(self, kind: str) -> None:
        """"none" or one of JOINTS."""
        self._joint = kind
        self.refresh()

    def set_limits(self, lower: float, upper: float) -> None:
        """Radians, or metres for a slider. A ball joint only uses the upper one."""
        self.lower.setValue(lower)
        self.upper.setValue(upper)
        self.limited.setChecked(True)
        self.refresh()

    def _quarter_turn(self):
        v = self.twist.value() + np.pi / 2
        self.set_twist(v - 2 * np.pi if v > np.pi + 1e-9 else v)

    def _set_joint_item(self, kind):
        old, self._shown_joint = getattr(self, "_shown_joint", None), kind
        self.joint.setCurrentIndex(self.joint.findData(kind))
        if kind == old:
            return
        self.limited.setText(LIMITED.get(kind, ""))
        if kind in LIMITED and (old == "slider") != (kind == "slider") or old not in LIMITED:
            length = kind == "slider"
            for w, v in ((self.lower, -1), (self.upper, 1)):
                w.setKind("length" if length else "angle")
                w.setValue(v * (0.02 if length else np.pi / 4))
        self.upper.setRange(0 if kind == "ball" else -np.inf, np.pi if kind == "ball" else np.inf)
        if kind == "ball":
            self.upper.setValue(np.clip(self.upper.value(), 0, np.pi))
        for w in (self.lower, self.to_label):
            w.setVisible(kind != "ball")
        self._resize()

    # -- working out the result --------------------------------------------------------------------------------------
    def _suggested(self) -> str:
        kinds = {self.first.feature, self.second.feature}
        return "hinge" if kinds == {"hole", "shaft"} else "ball" if kinds == {"sphere", "socket"} else "none"

    def _make_plan(self) -> dict:
        """Everything apply() will do, computed from the current document."""
        s = self.session.scene
        ends = {"a": self.first, "b": self.second}
        groups, blocked, rank = {}, {}, {}
        for i, side in enumerate("ab"):
            other = ends["b" if side == "a" else "a"].body
            groups[side], blocked[side] = assembly_of(s, ends[side].body)
            if not blocked[side] and other in groups[side]:
                blocked[side] = f"{self._name(ends[side])} is already joined to {self._name(ends['b' if side == 'a' else 'a'])}."
            static = not blocked[side] and s.bodies[ends[side].body].motion == "static"
            rank[side] = (bool(blocked[side]), static, len(groups[side]) > 1, i)      # prefer moving what is loose
        side = min("ab", key=rank.get)
        if self._moving and not blocked[self._moving]:
            side = self._moving
        moving, fixed = ends[side], ends["b" if side == "a" else "a"]
        motion = mate_motion(moving, fixed, self.line_up.value() or "centre", self.flip.isChecked(), self.offset.value(),
                             self.twist.value())
        still = motion.still()
        poses = {} if still or blocked[side] else {
            i: motion.apply(s.bodies[i].position, s.bodies[i].rotation) for i in groups[side]}
        kind = self._joint or self._suggested()
        joint, problem = None, ""
        if blocked[side] and not still:
            reasons = dict.fromkeys(blocked[k] for k in "ab" if ends[k].body or not ends["a" if k == "b" else "b"].body)
            problem = " ".join(reasons) + " Moving either would break an assembly. Choose another part, or remove a joint first."
        elif kind != "none":
            joint = self._build_joint(kind, moving, fixed, motion, poses)
            if joint.limited and joint.lower > joint.upper:
                problem = "The lower limit is above the upper limit."
        elif still:
            problem = "These parts already line up."
        return dict(side=side, moving=moving, fixed=fixed, motion=motion, poses=poses, kind=kind, joint=joint,
                    problem=problem, blocked=blocked, group=groups[side])

    def _build_joint(self, kind, moving, fixed, motion, poses) -> Constraint:
        s = self.session.scene
        posed = Scene(bodies={i: replace(s.bodies[i], position=list(poses[i][0]), rotation=list(poses[i][1])) if i in poses
                              else s.bodies[i] for i in (moving.body, fixed.body) if i})
        kw = {"name": self.session.unique_name(TYPES[kind][0], s.constraints)}
        if self.limited.isChecked() and kind in LIMITED:
            kw.update(limited=True, lower=0.0 if kind == "ball" else float(self.lower.value()), upper=float(self.upper.value()))
        return posed.connect(kind, fixed.body, moving.body, motion.target, quat_from_z(motion.axis), **kw)

    def _marker(self, a: Anchor) -> Constraint | None:
        """Shows the picked feature while the second one is being chosen."""
        if a.body is None:
            return None
        kind = {"axis": "hinge", "face": "slider", "point": "ball"}[a.kind]
        turn = IDENTITY if a.axis is None else quat_from_z(a.axis)
        return Scene(bodies=self.session.scene.bodies).connect(
            kind, None, a.body, a.point, turn, name=a.describe(self.session.scene.world.length_unit))

    def refresh(self) -> None:
        """Recompute the result and show it. The document is not touched."""
        if not self.active or self.step != 3 or self._busy:
            return
        plan = self._plan = self._make_plan()
        s, unit, kind = self.session.scene, self.session.scene.world.length_unit, plan["kind"]
        self._set_joint_item(kind)
        self.limited.setVisible(kind in LIMITED)
        self.limit_box.setVisible(kind in LIMITED and self.limited.isChecked())
        self.moving_choice.set_value(plan["side"])
        for side in "ab":
            self.moving_choice.set_available(side, not plan["blocked"][side])
            self.moving_choice.buttons[side].setToolTip(plan["blocked"][side] or "Move this part to the other one")
        for side, a in (("a", self.first), ("b", self.second)):
            self.feature_choice[side].setCurrentIndex(next(i for i, x in enumerate(self.choices[side]) if x is a))
        self.flip.setEnabled(self.first.axis is not None and self.second.axis is not None)
        self.fit.setText(self._fit_text(unit))
        self.fit.setVisible(bool(self.fit.text()))
        mover, more = self._name(plan["moving"]), len(plan["group"]) - 1
        if plan["problem"]:
            text = plan["problem"]
        elif not plan["poses"]:
            text = "The parts already line up, so nothing moves."
        else:
            text = f"{mover} moves" + (f" together with {more} joined part{'s' * (more > 1)}" if more else "")
            text += f". {self._name(plan['fixed'])} stays."
        self.status.setText(text)
        self.status.setProperty("muted", not plan["problem"])
        self.status.style().polish(self.status)
        self.apply_button.setEnabled(not plan["problem"])
        self.apply_button.setText("Align" if kind == "none" else "Align and join" if plan["poses"] else "Join")
        self._show()
        self._resize()

    def _fit_text(self, unit) -> str:
        pair = {a.feature: a for a in (self.first, self.second)}
        if set(pair) not in ({"hole", "shaft"}, {"socket", "sphere"}):
            return ""
        inner, outer = (pair[k] for k in (("shaft", "hole") if "hole" in pair else ("sphere", "socket")))
        if not inner.radius or not outer.radius:
            return ""
        gap = 2 * (outer.radius - inner.radius)
        size = format_quantity(abs(gap), "length", unit)
        return f"Fits with {size} clearance on the diameter." if gap >= 0 else f"Too tight: the inner part is {size} thicker."

    def posed(self, poses: dict) -> dict:
        """The given poses with the preview on top. Whoever poses the viewport should pass them through here."""
        return {**poses, **self._plan["poses"]} if self.active and self._plan else poses

    def _show(self):
        self.viewport.set_poses(self.posed(self.session.engine.poses()))
        self.viewport.set_draft_constraint(self._plan["joint"])

    def _later(self):
        """Something else posed the viewport; show the preview again once all listeners have run."""
        if self.active and not self._busy:
            QTimer.singleShot(0, self, self._reshow)

    def _reshow(self):
        if not self.active:
            return
        if self.step == 3 and self._plan:
            self._show()

    # -- finishing ---------------------------------------------------------------------------------------------------
    def confirm(self) -> None:
        """Enter: commit a value that is still being typed, then apply."""
        focus = self.focusWidget()
        if focus:
            focus.clearFocus()
        self.apply()

    def apply(self) -> None:
        """Move the parts and add the joint, as one undo step."""
        if not self.active or self.step != 3:
            return
        self.refresh()
        plan = self._plan
        if plan["problem"]:
            return
        joint, names = plan["joint"], f"{self._name(plan['moving'])} to {self._name(plan['fixed'])}"
        self._busy = True
        try:
            with self.session.edit(f"Join {names}" if joint else f"Align {names}") as s:
                for i, (p, q) in plan["poses"].items():
                    s.bodies[i].position, s.bodies[i].rotation = p.tolist(), q.tolist()
                if joint:
                    s.constraints[joint.id] = joint
        finally:
            self._busy = False
        if self.session.scene is not s:         # refused and rolled back; the session has reported why
            self.refresh()
            return
        self._close()
        if joint:
            self.session.select([], [joint.id])
            self.created.emit(joint.id)
        elif plan["moving"].body:
            self.session.select([plan["moving"].body])
        self.applied.emit()

    # -- outside changes -----------------------------------------------------------------------------------------------
    def _scene_changed(self):
        if not self.active or self._busy:
            return
        bodies = self.session.scene.bodies
        picked = [(self._seen[side], a) for side, a in (("a", self.first), ("b", self.second)) if a and a.body]
        if any(a.body not in bodies for _, a in picked):
            self.cancel()
        elif any(getattr(old, k) != getattr(bodies[a.body], k) for old, a in picked for k in PLACEMENT):
            self._go(1)
            self._say("A chosen part was changed. Click the first part again.")
        else:
            self.refresh()

    def _state_changed(self):
        if self.active and self.session.simulating:
            self.cancel()


def attach_mate_tool(session, viewport, workspace) -> MateTool:
    """Create the tool, dock its card in the workspace and feed it viewport clicks. Start it with ``tool.begin()``."""
    tool = MateTool(session, viewport)
    workspace.add_card(tool)
    viewport.surface_picked.connect(tool.take)
    return tool


__all__ = ["Anchor", "MateTool", "Motion", "anchors_at", "assembly_of", "attach_mate_tool", "mate_motion"]
