"""World panel: gravity, ground, units, simulation settings and notes."""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QPlainTextEdit

from .widgets import Chip, Combo, Facts, Flow, LineEdit, Panel, QuantityEdit, Row, SliderRow, Toggle, VectorEdit

PLANETS = (("Earth", 9.81), ("Moon", 1.62), ("Mars", 3.72), ("Zero-g", 0.0))
UNITS = (("mm", "Millimetres"), ("cm", "Centimetres"), ("m", "Metres"), ("in", "Inches"))


class NotesEdit(QPlainTextEdit):
    """Writes to the document when the focus leaves."""

    def __init__(self, commit):
        super().__init__()
        self.commit = commit
        self.setTabChangesFocus(True)
        self.setPlaceholderText("What is this experiment about?")
        self.setAccessibleName("Notes")
        self.setMinimumHeight(110)

    def sync(self, text):
        if not self.document().isModified() and text != self.toPlainText():
            self.setPlainText(text)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.flush()

    def flush(self):
        if self.document().isModified():
            self.document().setModified(False)
            self.commit(self.toPlainText())


class WorldPanel(Panel):
    def __init__(self, session, parent=None):
        super().__init__(session, parent)
        self.refresh()

    def _write(self, field, value, label, merge=True):
        with self.session.edit(label, merge=f"world:{field}" if merge else None) as s:
            setattr(s.world, field, value)

    def _toggle(self, field, label, tip):
        t = Toggle()
        t.edited.connect(lambda on: self._write(field, on, label, merge=False))
        self.bind(lambda: t.setValue(getattr(self.scene.world, field)))
        return Row(label, t, tip, stretch=False)

    def _number(self, field, label, kind, lo, hi, tip):
        q = QuantityEdit(kind, label, lo, hi, tip, length_unit=self.unit)
        q.valueEdited.connect(lambda v: self._write(field, v, label))
        self.bind(lambda: q.setValue(getattr(self.scene.world, field)))
        return q

    def set_planet(self, g):
        with self.session.edit("Gravity") as s:
            s.world.gravity_enabled = g > 0
            if g:
                s.world.gravity = g

    def _set_direction(self, v, _axis):
        with self.session.edit("Gravity direction") as s:
            if np.linalg.norm(v) < 1e-6:
                raise ValueError("Gravity needs a direction. To switch it off, use the Gravity switch.")
            s.world.gravity_direction = [float(x) for x in v]

    def build(self):
        full = self.at_least("engineering")
        sec = self.section("Gravity")
        self.gravity_row = sec.add(self._toggle("gravity_enabled", "Gravity", "Pull every movable part in one direction"))
        self.gravity = sec.add(self._number("gravity", "Strength", "acceleration", 0, 200, "Earth is 9.81 m/s². You can also type “0.5 g”."))
        flow = sec.add(Flow())
        self.planets = {}
        for name, g in PLANETS:
            chip = self.planets[name] = flow.add(Chip(name, checkable=True))
            chip.clicked.connect(lambda _=False, g=g: (self.set_planet(g), self.refresh()))

        def mark():
            w = self.scene.world
            g = w.gravity if w.gravity_enabled else 0.0
            for name, value in PLANETS:
                self.planets[name].setChecked(abs(g - value) < 5e-3)
        self.bind(mark)
        if full:
            self.direction = VectorEdit("number", "Direction", tip="Only the direction matters. (0, 0, -1) is straight down.")
            self.direction.valueEdited.connect(self._set_direction)
            self.bind(lambda: self.direction.setValue(self.scene.world.gravity_direction))
            sec.add(self.direction)

        sec = self.section("Ground")
        sec.add(self._toggle("ground", "Solid ground", "An endless floor at height zero"))
        if self.at_least("balanced"):
            sec.add(self._number("ground_friction", "Friction", "number", 0, 5, "0 is ice, about 0.8 is rubber on concrete"))

        sec = self.section("Simulation")
        collide = Toggle()

        def set_collisions(on):
            with self.session.edit("Collisions on" if on else "Collisions off") as s:
                s.collisions_enabled = on
        collide.edited.connect(set_collisions)
        self.bind(lambda: collide.setValue(self.scene.collisions_enabled))
        self.collisions_row = sec.add(Row("Collisions", collide, "Off: parts pass through each other and through the ground",
                                          stretch=False))
        if full:
            speed = self.speed = SliderRow("Speed", "speed_factor", 0.05, 2.0,
                                           "Slow motion or fast forward. Does not change the physics.")
            speed.valueEdited.connect(self.session.set_speed)
            self.bind(lambda: speed.setValue(self.session.speed))
            sec.add(speed)
            self.timestep = sec.add(self._number("timestep", "Time step", "time", .0005, .005, "Smaller is more accurate and slower. "
                                                 "Lower it when stiff springs or very light parts misbehave."))
        units = Combo("How lengths are shown and typed. The model itself does not change.")
        units.picked.connect(lambda u: self._write("length_unit", u, "Length unit", merge=False))
        self.bind(lambda: units.sync(UNITS, self.scene.world.length_unit))
        self.units = units
        sec.add(Row("Length unit", units))

        sec = self.section("About this scene")
        name = self.name = LineEdit(placeholder="Untitled")

        def rename(text):
            with self.session.edit("Rename scene") as s:
                s.name = text or "Untitled"
        name.edited.connect(rename)
        self.bind(lambda: name.sync(self.scene.name))
        sec.add(Row("Name", name))

        def commit(text):
            with self.session.edit("Edit notes") as s:
                s.notes = text
        self.notes = sec.add(NotesEdit(commit))
        self.bind(lambda: self.notes.sync(self.scene.notes))
        if self.at_least("balanced"):
            facts = self.facts = Facts(["Movable parts", "Static parts", "Joints", "Couplings"])
            sec.add(facts)

            def count():
                s = self.scene
                moving = sum(b.motion == "dynamic" for b in s.bodies.values())
                for k, n in zip(facts.values, (moving, len(s.bodies) - moving, len(s.constraints), len(s.couplings))):
                    facts.set(k, str(n))
            self.bind(count)
