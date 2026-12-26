"""Pose panel: sliders and presets that drive many joints at once, plus a target slider for every other driven joint."""
from __future__ import annotations

import math

from PySide6.QtWidgets import QHBoxLayout, QMenu

from ..model import PoseControl
from .widgets import Chip, EmptyState, Flow, LineEdit, Note, Panel, Row, SliderRow, Toggle, button, tool_button

DRIVEN = ("hinge", "slider", "universal")


def driven_axes(scene):
    """(constraint, axis) pairs with a position drive that no pose control and no coupling already commands."""
    taken = {(h["constraint"], h["axis"]) for c in scene.controls.values() for h in c.channels}
    taken |= {(k.follower, k.follower_axis) for k in scene.couplings.values() if k.enabled}
    return [(c, axis) for c in scene.constraints.values()
            if c.enabled and c.type in DRIVEN and c.drive != "off"
            for axis in ((0, 1) if c.type == "universal" else (0,)) if (c.id, axis) not in taken]


class PosePanel(Panel):
    def __init__(self, session, parent=None):
        super().__init__(session, parent)
        self.auto_play = True
        self.sliders: dict[str, SliderRow] = {}             # control id -> row
        self.joint_sliders: dict[tuple, SliderRow] = {}     # (constraint id, axis) -> row
        self.preset_chips: dict[str, Chip] = {}
        self.refresh()

    def structure(self):
        s = self.scene
        return (tuple((c.id, c.name, c.group, c.minimum, c.maximum) for c in s.controls.values()), tuple(s.presets),
                tuple((c.id, c.name, c.type, c.drive, a, *self._travel(c, a)) for c, a in driven_axes(s)), self._candidates())

    def _candidates(self):
        s = self.scene
        return tuple(i for i in self.session.selected_constraints if s.constraints[i].type in DRIVEN)

    @staticmethod
    def _travel(c, axis):
        if c.drive == "velocity":
            top = max(4 * math.pi if c.type != "slider" else 1.0, 2 * abs(c.target2 if axis else c.target))
            return -top, top
        if c.limited2 if axis else c.limited:
            return (c.lower2, c.upper2) if axis else (c.lower, c.upper)
        return (-0.2, 0.2) if c.type == "slider" else (-math.pi, math.pi)

    # -- building ----------------------------------------------------------------------------------
    def build(self):
        s = self.scene
        self.sliders, self.joint_sliders, self.preset_chips = {}, {}, {}
        loose = driven_axes(s)
        if not s.controls and not loose:
            self.content.addWidget(EmptyState("pose", "Nothing to pose yet", "Joints with a drive get a slider here. Select a "
                                              "hinge or slider, turn on its drive in the Inspector, or insert the "
                                              "articulated hand."))
        else:
            if s.controls:
                self._build_presets()
            groups: dict[str, list] = {}
            for c in s.controls.values():
                groups.setdefault(c.group or "Pose", []).append(c)
            for name, controls in groups.items():
                sec = self.section(name.replace("/", " › "))
                for c in controls:
                    sec.add(self._control_row(c))
            if loose:
                sec = self.section("Driven joints")
                for c, axis in loose:
                    sec.add(self._joint_row(c, axis))
            t = Toggle()
            t.setValue(self.auto_play)
            t.edited.connect(lambda on: setattr(self, "auto_play", on))
            self.content.addWidget(Row("Simulate when posing", t, "Turn the simulation on as soon as a slider or preset is "
                                       "used, so that the joints move", stretch=False))
        if self._candidates() and self.at_least("balanced"):
            self._build_creator()

    def _build_presets(self):
        sec = self.section("Presets")
        flow = Flow()
        for name in self.scene.presets:
            chip = Chip(name, removable=self.at_least("balanced"))
            chip.clicked.connect(lambda _=False, n=name: self.use_preset(n))
            chip.removed.connect(lambda n=name: self.delete_preset(n))
            self.preset_chips[name] = flow.add(chip)
        if self.scene.presets:
            sec.add(flow)
        if self.at_least("balanced"):
            row = QHBoxLayout()
            row.setSpacing(6)
            self.preset_name = LineEdit(placeholder="Name for the current pose")
            self.preset_name.setAccessibleName("Preset name")
            self.preset_name.returnPressed.connect(self.save_preset)
            row.addWidget(self.preset_name, 1)
            row.addWidget(button("Save", self.save_preset, tip="Keep the current slider positions as a preset"))
            sec.add(row)

    def _control_row(self, c):
        percent = c.minimum == 0 and c.maximum == 1
        row = SliderRow(c.name, "percent" if percent else "number", c.minimum, c.maximum, stacked=True)
        row.valueEdited.connect(lambda v, i=c.id: self._pose(lambda: self.session.set_control(i, v)))
        self.bind(lambda: c.id in self.scene.controls and row.setValue(self.scene.controls[c.id].value))
        if self.at_least("engineering"):
            more = tool_button("more", None, f"Options for {c.name}")
            more.clicked.connect(lambda _=False, i=c.id, w=more: self._control_menu(i).popup(w.mapToGlobal(w.rect().bottomLeft())))
            row.corner.addWidget(more)
        self.sliders[c.id] = row
        return row

    def _joint_row(self, c, axis):
        speed = c.drive == "velocity"
        kind = ("velocity" if speed else "length") if c.type == "slider" else ("angular_velocity" if speed else "angle")
        text = c.name + (" (side)" if axis else "") + (" speed" if speed else "")
        row = SliderRow(text, kind, *self._travel(c, axis), stacked=True, hard=False, length_unit=self.unit)
        field = "target2" if axis else "target"

        def write(v, i=c.id):
            with self.session.edit("Pose", merge=f"{field}:{i}") as s:
                setattr(s.constraints[i], field, v)
        row.valueEdited.connect(lambda v: self._pose(lambda: write(v)))
        self.bind(lambda i=c.id: i in self.scene.constraints and row.setValue(getattr(self.scene.constraints[i], field)))
        self.joint_sliders[c.id, axis] = row
        return row

    def _build_creator(self):
        n = len(self._candidates())
        sec = self.section("New pose slider")
        sec.add(Note(f"One slider for the {n} selected joints, from their lower to their upper limit." if n > 1
                     else "A named slider for the selected joint, from its lower to its upper limit."))
        row = QHBoxLayout()
        row.setSpacing(6)
        self.control_name = LineEdit(placeholder="Slider name")
        self.control_name.setAccessibleName("Slider name")
        self.control_name.returnPressed.connect(self.create_control)
        row.addWidget(self.control_name, 1)
        row.addWidget(button("Create", self.create_control))
        sec.add(row)

    def _control_menu(self, cid):
        m = QMenu(self)
        m.addAction("Delete slider", lambda: self.delete_control(cid))
        return m

    # -- actions -------------------------------------------------------------------------------------
    def _pose(self, change):
        change()
        if self.auto_play and not self.session.simulating:      # paused stays paused
            self.session.play()

    def use_preset(self, name):
        self._pose(lambda: self.session.apply_preset(name))

    def save_preset(self, name=None):
        name = (name or self.preset_name.text()).strip()
        if name:
            with self.session.edit("Save preset") as s:
                s.presets[name] = {k: c.value for k, c in s.controls.items()}

    def delete_preset(self, name):
        with self.session.edit("Delete preset") as s:
            s.presets.pop(name, None)

    def create_control(self, name=None):
        """Sweeps each selected joint between its limits. Joints without a drive get a position drive."""
        ids = self._candidates()
        name = (name or self.control_name.text()).strip() or "Pose"
        with self.session.edit("New pose slider") as s:
            channels = []
            for i in ids:
                c = s.constraints[i]
                c.drive = "position"
                lo, hi = self._travel(c, 0)
                channels.append({"constraint": i, "axis": 0, "at0": lo, "at1": hi})
            c = s.constraints[ids[0]]
            lo, hi = channels[0]["at0"], channels[0]["at1"]
            ctl = PoseControl(name=name, channels=channels)
            s.controls[ctl.id] = ctl
            s.apply_control(ctl.id, min(1.0, max(0.0, (c.target - lo) / ((hi - lo) or 1.0))))

    def delete_control(self, cid):
        with self.session.edit("Delete pose slider") as s:
            s.controls.pop(cid, None)
            for p in s.presets.values():
                p.pop(cid, None)
