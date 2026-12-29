"""Inspector: everything about the current selection. Reads the scene, writes only through Session."""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QVBoxLayout, QWidget

from ..geometry import body_mesh
from ..mathx import euler_to_quat, quat_conj, quat_from_z, quat_mul, quat_rotate, quat_to_euler
from ..model import CONSTRAINT_TYPES, Constraint, Coupling
from .widgets import (LABEL_WIDTH, Banner, Chip, ColorButton, Combo, EmptyState, Facts, LineEdit, LinkRow, Note, Panel,
                      QuantityEdit, RangeEdit, Row, Segmented, SliderRow, Tag, Toggle, Unit, VectorEdit, button,
                      format_quantity, tool_button, unit_for)

JOINTS = ("hinge", "slider", "universal")           # have a coordinate that can be posed, driven and coupled
TYPE_NAMES = {"fixed": "Fixed", "hinge": "Hinge", "slider": "Slider", "ball": "Ball joint", "universal": "Universal",
              "spring": "Spring", "distance": "Distance"}
TYPE_TIPS = {
    "fixed": "Holds two parts together as if glued.",
    "hinge": "Turns about one axis, like a door.",
    "slider": "Moves along one axis, like a drawer.",
    "ball": "Turns freely in every direction about a point.",
    "universal": "Bends about two perpendicular axes, like a cardan joint.",
    "spring": "Pulls or pushes its two ends towards a rest length.",
    "distance": "Keeps two points a set distance apart: a rod, or a rope when the minimum is zero.",
}
MATERIALS = (("Foam", 60), ("Wood (pine)", 520), ("Water / tissue", 1000), ("ABS plastic", 1050), ("PLA plastic", 1240),
             ("Rubber", 1150), ("Carbon fibre", 1600), ("Glass", 2500), ("Aluminium", 2700), ("Titanium", 4500),
             ("Steel", 7850), ("Brass", 8500))
FLIP = [0.0, 1.0, 0.0, 0.0]                         # half a turn about X: reverses Z
UNIVERSAL_SWAP = [0.0, 0.0, math.sqrt(.5), -math.sqrt(.5)]      # maps Z to -Y and Y to -Z


def value_kind(c: Constraint) -> str:
    return "angle" if c.type in ("hinge", "ball", "universal") else "length"


def rate_kind(c: Constraint) -> str:
    return "angular_velocity" if value_kind(c) == "angle" else "velocity"


# -- edits that need more than setting a field. Call inside ``session.edit``. -----------------------------------
def change_type(scene, c: Constraint, new: str) -> list[str]:
    """Convert a constraint without leaving meaningless numbers behind. Returns notes about what was dropped."""
    old, notes = c.type, []
    if new == old:
        return notes
    old_kind = value_kind(c)
    pivot, turn = scene.world_frame(c, "a")
    c.type = new
    if new in ("spring", "distance"):
        if np.linalg.norm(scene.world_frame(c, "b")[0] - pivot) < 1e-5:     # both ends together: spread to the part origins
            if c.body_a:
                c.pos_a = [0.0, 0.0, 0.0]
            else:
                c.pos_b = [0.0, 0.0, 0.0]
            if np.linalg.norm(scene.world_frame(c, "b")[0] - scene.world_frame(c, "a")[0]) < 1e-5:
                c.pos_b = [0.0, 0.0, 0.0] if c.body_b else [*(pivot + [0, 0, .1])]
            if np.linalg.norm(scene.world_frame(c, "b")[0] - scene.world_frame(c, "a")[0]) < 1e-5:
                c.pos_a = (np.array(c.pos_a) + [0, 0, .05]).tolist()
    elif not (old in ("hinge", "universal") and new in ("hinge", "universal")):
        scene.set_world_frame(c, pivot, turn)           # seat both sides: the coordinate starts at zero
    length = float(np.linalg.norm(scene.world_frame(c, "b")[0] - scene.world_frame(c, "a")[0]))
    if value_kind(c) != old_kind or new in ("spring", "distance", "ball") or old in ("spring", "distance", "ball"):
        c.drive, c.target, c.target2, c.rest, c.rest2 = "off", 0.0, 0.0, 0.0, 0.0
        c.stiffness = c.damping = c.dry_friction = 0.0
        if new == "slider":
            c.limited, c.lower, c.upper = False, -0.05, 0.05
        elif new == "spring":
            c.limited, c.rest, c.stiffness, c.damping = False, length, 200.0, 1.0
        elif new == "distance":
            c.limited, c.lower, c.upper = True, length, length
        elif new == "ball":
            c.lower, c.upper = 0.0, max(abs(c.lower), abs(c.upper)) if old in ("hinge", "universal") else math.pi / 4
        elif new in ("hinge", "universal"):
            c.limited, c.lower, c.upper = c.limited and old == "ball", -math.pi / 4, math.pi / 4
    if new not in JOINTS or value_kind(c) != old_kind or (old == "universal" and new != "universal"):
        def gone(axis):
            return new not in JOINTS or value_kind(c) != old_kind or axis == 1
        dead = [k for k, v in scene.couplings.items() if (v.leader == c.id and gone(v.leader_axis))
                or (v.follower == c.id and gone(v.follower_axis))]
        for k in dead:
            del scene.couplings[k]
        channels = 0
        for ctl in scene.controls.values():
            keep = [h for h in ctl.channels if h["constraint"] != c.id or not gone(h["axis"])]
            channels += len(ctl.channels) - len(keep)
            ctl.channels = keep
        empty = {k for k, v in scene.controls.items() if not v.channels}
        scene.controls = {k: v for k, v in scene.controls.items() if k not in empty}
        scene.presets = {n: {k: v for k, v in p.items() if k not in empty} for n, p in scene.presets.items()}
        if dead:
            notes.append(f"{len(dead)} coupling{'s' * (len(dead) > 1)}")
        if channels:
            notes.append("its pose slider link")
    return notes


def retarget(scene, c: Constraint, side: str, body: str | None) -> None:
    """Attach one side to another part. The frame keeps its place in the world."""
    other = c.body_b if side == "a" else c.body_a
    if body == other:
        swap_sides(scene, c)
        return
    from ..mathx import relative
    frame = scene.world_frame(c, side)
    setattr(c, f"body_{side}", body)
    p, q = relative(*scene.body_frame(body), *frame)
    setattr(c, f"pos_{side}", p.tolist())
    setattr(c, f"rot_{side}", q.tolist())


def swap_sides(scene, c: Constraint) -> None:
    """Exchange A and B without changing the mechanism: values, limits and targets keep their meaning.

    B relative to A about +Z equals A relative to B about -Z, so both frames are turned over. For a universal
    joint the order of the two rotations also reverses, so its two axes trade places.
    """
    c.body_a, c.body_b = c.body_b, c.body_a
    c.pos_a, c.pos_b = c.pos_b, c.pos_a
    c.rot_a, c.rot_b = c.rot_b, c.rot_a
    turn = UNIVERSAL_SWAP if c.type == "universal" else FLIP
    c.rot_a, c.rot_b = quat_mul(c.rot_a, turn).tolist(), quat_mul(c.rot_b, turn).tolist()
    if c.type == "universal":
        for x, y in (("limited", "limited2"), ("lower", "lower2"), ("upper", "upper2"), ("rest", "rest2"), ("target", "target2")):
            a, b = getattr(c, x), getattr(c, y)
            setattr(c, x, b)
            setattr(c, y, a)
        for k in scene.couplings.values():
            if k.leader == c.id:
                k.leader_axis = 1 - k.leader_axis
            if k.follower == c.id:
                k.follower_axis = 1 - k.follower_axis
        for ctl in scene.controls.values():
            for h in ctl.channels:
                if h["constraint"] == c.id:
                    h["axis"] = 1 - h["axis"]


def flip_axis(c: Constraint) -> None:
    """Reverse the positive direction. The zero position stays, so limits now apply the other way round."""
    c.rot_a, c.rot_b = quat_mul(c.rot_a, FLIP).tolist(), quat_mul(c.rot_b, FLIP).tolist()


def pose_blocked(scene, c: Constraint) -> str:
    """Why the pose of a joint cannot be set directly ("" = it can)."""
    if c.body_b is None:
        return "Side B is the world, which cannot move. Swap A and B to pose this joint."
    seen, todo = {c.body_b}, [c.body_b]
    links = {}
    for o in scene.constraints.values():
        if o.enabled and o.id != c.id and o.body_a and o.body_b:
            links.setdefault(o.body_a, []).append(o.body_b)
            links.setdefault(o.body_b, []).append(o.body_a)
    while todo:
        for n in links.get(todo.pop(), ()):
            if n not in seen:
                seen.add(n)
                todo.append(n)
    return "This joint is part of a closed loop, so it can only be posed by simulating." if c.body_a in seen else ""


_volumes: dict[str, tuple] = {}


@lru_cache(maxsize=128)
def _primitive_volume(shape, items):
    from ..model import Body
    import trimesh
    v, f = body_mesh(None, Body(shape=shape, size=dict(items)))
    return float(trimesh.Trimesh(v, f, process=False).volume)


def body_volume(scene, b) -> tuple[float, bool]:
    """(m^3, exact). Open meshes fall back to their convex hull."""
    if b.shape == "mesh":
        a = scene.assets[b.asset]
        import trimesh
        hit = _volumes.get(a.id)
        if hit is None or hit[0] is not a.vertices:
            m = trimesh.Trimesh(a.vertices, a.faces, process=True)
            exact = bool(m.is_watertight and m.volume > 0)
            try:
                v = float(m.volume if exact else m.convex_hull.volume)
            except Exception:           # flat or degenerate: no volume
                v = 0.0
            hit = _volumes[a.id] = (a.vertices, v, exact)
        v, exact = hit[1:]
    else:
        v, exact = _primitive_volume(b.shape, tuple(sorted(b.size.items()))), True
    return v * float(np.prod(b.scale)), exact


def plural(n, word, many=None):
    return f"{n:,} {word if n == 1 else many or word + 's'}"


class InspectorPanel(Panel):
    pick_anchor_requested = Signal(str)
    decompose_requested = Signal(str)

    def __init__(self, session, parent=None):
        super().__init__(session, parent)
        self._euler = {}            # body id -> (quaternion, the Euler triple shown for it)
        self.lock_scale = True
        self._show_blocked = ""
        self._limit_cid = None
        self._limit_updater = None
        self._anchor_preview = None
        self.session.limits_changed.connect(self._on_limits_changed)
        self.refresh()

    # -- what is shown -----------------------------------------------------------------------------
    def structure(self):
        s, bodies, cons = self.scene, self.session.selected_bodies, self.session.selected_constraints
        if len(bodies) == 1:
            b = s.bodies[bodies[0]]
            links = tuple((c.id, c.name, c.type, self._other(c, b.id)) for c in s.constraints_of(b.id))
            return "body", b.id, b.shape, b.asset, tuple(b.size), links, len(cons)
        if bodies:
            return "bodies", tuple(bodies), len(cons)
        if len(cons) == 1:
            c = s.constraints[cons[0]]
            topology = tuple((o.id, o.body_a, o.body_b, o.enabled) for o in s.constraints.values())
            couplings = tuple(k.id for k in self._couplings(c.id))
            return "constraint", c.id, c.type, couplings, topology
        if cons:
            return "constraints", tuple((i, s.constraints[i].type) for i in cons)
        return "nothing", bool(s.bodies), tuple(self.session.engine.warnings)

    def build(self):
        self._live_fns = []
        self._limit_cid = None
        self._limit_updater = None
        kind, *rest = self.structure()
        self.kind = kind
        {"nothing": self._build_nothing, "body": lambda: self._build_body(rest[0]),
         "bodies": lambda: self._build_bodies(list(rest[0])), "constraint": lambda: self._build_constraint(rest[0]),
         "constraints": lambda: self._build_constraints([i for i, _ in rest[0]])}[kind]()

    def live(self):
        for fn in self._live_fns:
            fn()

    def _other(self, c, body_id):
        o = c.body_b if c.body_a == body_id else c.body_a
        return self.scene.bodies[o].name if o else "World"

    def _couplings(self, cid):
        return [k for k in self.scene.couplings.values() if cid in (k.leader, k.follower)]

    # -- generic setters ------------------------------------------------------------------------------
    def _set(self, table, ids, field, value, label, merge=True):
        with self.session.edit(label, merge=f"{field}:{','.join(ids)}" if merge else None) as s:
            for i in ids:
                if i in getattr(s, table):
                    setattr(getattr(s, table)[i], field, list(value) if isinstance(value, (list, tuple)) else value)

    def _bind_values(self, w, table, ids, field):
        """Keep a QuantityEdit / SliderRow in step with one field of one or several objects."""
        def update():
            objs = getattr(self.scene, table)
            values = [getattr(objs[i], field) for i in ids if i in objs]
            if values:
                w.setValue(values[-1])
                if len(ids) > 1:
                    w.setMixed(any(abs(v - values[-1]) > 1e-9 * max(1, abs(v)) for v in values))
        self.bind(update)

    def _quantity(self, sec, table, ids, field, label, kind, tip="", lo=0.0, hi=math.inf, undo=None):
        q = QuantityEdit(kind, label, lo, hi, tip, length_unit=self.unit)
        q.valueEdited.connect(lambda v: self._set(table, ids, field, v, undo or label))
        self._bind_values(q, table, ids, field)
        return sec.add(q)

    def _slider(self, sec, table, ids, field, label, kind, lo, hi, tip="", hard=True):
        q = SliderRow(label, kind, lo, hi, tip, hard=hard, length_unit=self.unit)
        q.valueEdited.connect(lambda v: self._set(table, ids, field, v, label))
        self._bind_values(q, table, ids, field)
        return sec.add(q)

    def _toggle(self, add, table, ids, field, label, tip=""):
        t = Toggle(tip)
        t.edited.connect(lambda on: self._set(table, ids, field, on, label, merge=False))

        def update():
            objs = getattr(self.scene, table)
            values = [getattr(objs[i], field) for i in ids if i in objs]
            if values:
                t.setValue(all(values), any(values) and not all(values))
        self.bind(update)
        if add is not None:
            add(Row(label, t, tip, stretch=False))
        else:
            t.setAccessibleName(label)
        return t

    def _name_edit(self, table, id):
        e = LineEdit(placeholder="Name")
        e.setAccessibleName("Name")
        e.setProperty("heading", "true")

        def rename(text):
            if text:
                self._set(table, [id], "name", text, "Rename", merge=False)
            else:
                e.setText(getattr(self.scene, table)[id].name)
        e.edited.connect(rename)
        self.bind(lambda: id in getattr(self.scene, table) and e.sync(getattr(self.scene, table)[id].name))
        return e

    def _start_banner(self, what):
        """Shown while the simulation is on."""
        b = Banner(f"Simulation is on. {what}", [
            ("Turn off", "power", "Edit from here: every part stays where it is now (Space)", self.session.stop),
            ("Reset", "reset", "Turn off and go back to the reference pose (Home)", self.session.reset)])
        self.content.addWidget(b)
        self.banner = b
        self.bind(lambda: b.setVisible(self.session.simulating))
        return b

    # -- nothing selected --------------------------------------------------------------------------------
    def _build_nothing(self):
        s = self.scene
        if not s.bodies:
            self.content.addWidget(EmptyState("box", "An empty scene", "Add a shape, import a model or open an example "
                                              "to begin. Whatever you select is edited here."))
            return
        self.content.addWidget(EmptyState("select", "Nothing selected", "Click a part or a joint in the view or the scene "
                                          "list to edit it. Hold Ctrl or Shift to select several."))
        sec = self.section("This scene")
        facts = sec.add(Facts(["Name", "Parts", "Joints", "Couplings", "Moving mass"]))

        def update():
            s = self.scene
            fixed = sum(b.motion == "static" for b in s.bodies.values())
            facts.set("Name", s.name)
            facts.set("Parts", f"{len(s.bodies)}" + (f"  ({fixed} static)" if fixed else ""))
            facts.set("Joints", str(len(s.constraints)))
            facts.set("Couplings", str(len(s.couplings)))
            facts.set("Moving mass", format_quantity(sum(b.mass for b in s.bodies.values() if b.motion == "dynamic"), "mass"))
        self.bind(update)
        if self.session.engine.warnings:
            sec = self.section("Worth checking")
            for w in self.session.engine.warnings[:8]:
                sec.add(Note(w))

    # -- one body ------------------------------------------------------------------------------------------
    def _build_body(self, id):
        s = self.scene
        b = s.bodies[id]
        head = QHBoxLayout()
        head.setSpacing(6)
        col = ColorButton()
        col.picked.connect(lambda c: self._set("bodies", [id], "color", c, "Colour", merge=False))
        self.bind(lambda: col.setValue(self.scene.bodies[id].color))
        head.addWidget(col)
        head.addWidget(self._name_edit("bodies", id), 1)
        self.content.addLayout(head)
        self._motion([id])
        self._start_banner("Position and size can be edited when it is off.")
        self._transform_section(b)
        self._physics_section([id])
        if b.shape == "mesh":
            self._mesh_section(b)
        self._connections_section(id)

    def _motion(self, ids):
        seg = Segmented([("dynamic", "Moves freely"), ("static", "Fixed in place")],
                        ["Dynamic: gravity, contacts and joints move this part.",
                         "Static: never moves; other parts can rest on it or be joined to it."])
        seg.setAccessibleName("Motion")
        seg.picked.connect(lambda v: self._set("bodies", ids, "motion", v, "Motion", merge=False))

        def update():
            kinds = {self.scene.bodies[i].motion for i in ids if i in self.scene.bodies}
            seg.setValue(kinds.pop() if len(kinds) == 1 else None)
        self.bind(update)
        self.content.addWidget(seg)

    def shown_euler(self, b):
        """Euler angles that stay put while one of them is edited (they are not unique)."""
        q, e = self._euler.get(b.id, (None, None))
        if q is None or abs(abs(float(np.dot(q, b.rotation))) - 1) > 1e-9:
            e = quat_to_euler(b.rotation)
            self._euler = {b.id: (np.array(b.rotation, float), e)}
        return e

    def move_body(self, id, position):
        with self.session.edit("Move", merge=f"move:{id}") as s:
            delta = np.array(position, float) - s.bodies[id].position
            self._with_selection(id, kind="move", translation=delta)

    def rotate_body(self, id, euler_deg):
        with self.session.edit("Rotate", merge=f"rotate:{id}") as s:
            b = s.bodies[id]
            q = euler_to_quat(euler_deg)
            self._with_selection(id, kind="rotate", rotation=quat_mul(q, quat_conj(b.rotation)), pivot=b.position)
        self._euler = {id: (q, np.array(euler_deg, float))}

    def scale_body(self, id, scale, index=None):
        with self.session.edit("Scale", merge=f"scale:{id}") as s:
            b = s.bodies[id]
            new = np.array(scale, float)
            if self.lock_scale and index is not None:
                new = np.array(b.scale) * (scale[index] / b.scale[index])
            self._with_selection(id, kind="scale", scale=new / b.scale, pivot=b.position)

    def _with_selection(self, id, **delta):
        """transform_selection acts on the selection; make sure it is exactly the part being edited."""
        keep = self.session.selected_bodies
        self.session.selected_bodies = [id]
        try:
            self.session.transform_selection(**delta)
        finally:
            self.session.selected_bodies = keep

    def _transform_section(self, b):
        id = b.id
        sec = self.section("Position and size")
        self.position = VectorEdit("length", "Position", tip="Where the part's origin sits in the world at the start",
                                   length_unit=self.unit)
        self.rotation = VectorEdit("angle", "Rotation", tip="Rotation about X, then the part's own Y and Z")
        self.position.valueEdited.connect(lambda v, _i: self.move_body(id, v))
        self.rotation.valueEdited.connect(lambda v, _i: self.rotate_body(id, np.degrees(v)))
        sec.add(self.position)
        sec.add(self.rotation)
        locked = [self.position, self.rotation]
        self.size_edits = {}
        if b.shape == "box":
            box = VectorEdit("length", "Size", minimum=1e-5, tip="Length of each side", length_unit=self.unit)
            box.valueEdited.connect(lambda v, i: self._resize(id, "xyz"[i], v[i]))
            self.bind(lambda: box.setValue([self.scene.bodies[id].size[k] for k in "xyz"]))
            self.size_edits = dict(zip("xyz", box.fields))
            locked.append(sec.add(box))
        else:
            tips = {"radius": "Radius of the round part", "length": "Length along the part's own Z axis"
                    + (", without the round ends" if b.shape == "capsule" else "")}
            for k in b.size:
                q = QuantityEdit("length", k.capitalize(), 1e-5, tip=tips.get(k, ""), length_unit=self.unit)
                q.valueEdited.connect(lambda v, k=k: self._resize(id, k, v))
                self.bind(lambda q=q, k=k: q.setValue(self.scene.bodies[id].size[k]))
                self.size_edits[k] = q
                locked.append(sec.add(q))
        if self.at_least("balanced") or b.shape == "mesh":
            self.scale = VectorEdit("number", "Scale", minimum=1e-3, maximum=1e3, tip="Multiplies the shape's own size")
            self.scale.valueEdited.connect(lambda v, i: self.scale_body(id, v, i))
            lock = tool_button("lock" if self.lock_scale else "unlock", self._set_lock, "Keep proportions", checkable=True)
            lock.setFixedSize(24, 22)
            lock.setChecked(self.lock_scale)
            self.lock_button = lock
            self.scale.head.addWidget(lock)
            self.bind(lambda: self.scale.setValue(self.scene.bodies[id].scale))
            locked.append(sec.add(self.scale))

        def update():
            q = self.scene.bodies[id]
            self.position.setValue(q.position)
            self.rotation.setValue(np.radians(self.shown_euler(q)))
            for w in locked:
                w.setEnabled(self.session.editable)
        self.bind(update)

        live = sec.add(Facts(["Position now", "Speed now"] + (["Turning now"] if self.at_least("engineering") else [])))
        live.setToolTip("Measured values while the simulation is on")
        self.bind(lambda: live.setVisible(self.session.simulating))
        self.live_facts = live

        def show():
            if self.session.editable or id not in self.scene.bodies:
                return
            st = self.session.engine.body_state(id)
            u = unit_for("length", self.unit)
            d = max(1, u.decimals - 1)
            live.set("Position now", "   ".join(f"{v / u.factor:.{d}f}" for v in st.position) + f"  {u.suffix}")
            live.set("Speed now", format_quantity(st.speed, "velocity", self.unit, 1))
            live.set("Turning now", format_quantity(float(np.linalg.norm(st.angular_velocity)), "angular_velocity", decimals=1))
        self._live_fns.append(show)

    def _set_lock(self, on):
        from .theme import icon
        self.lock_scale = on
        self.lock_button.setIcon(icon("lock" if on else "unlock"))

    def _resize(self, id, key, v):
        with self.session.edit("Resize", merge=f"size:{id}:{key}") as s:
            s.bodies[id].size = {**s.bodies[id].size, key: v}

    def _physics_section(self, ids):
        sec = self.section("Physical properties")
        self.mass = self._quantity(sec, "bodies", ids, "mass", "Mass" if len(ids) == 1 else "Mass each", "mass",
                                   "How heavy the part is. Its resistance to turning follows from the mass and the shape.", 1e-6)
        if self.at_least("engineering"):
            row = QuantityEdit("density", "Density", 1e-3, tip="Mass divided by volume. Changing it sets the mass.")
            row.valueEdited.connect(lambda v: self.set_density(ids, v))
            self.density = sec.add(row)

            def update():
                values = []
                for i in ids:
                    v, _ = body_volume(self.scene, self.scene.bodies[i])
                    if v > 0:
                        values.append(self.scene.bodies[i].mass / v)
                row.setEnabled(bool(values))
                if values:
                    row.setValue(values[-1])
                    row.setMixed(max(values) - min(values) > 1e-3 * max(values))
            self.bind(update)
            combo = Combo("Set the mass from the volume and a typical density")
            self.material = combo
            combo.picked.connect(lambda d: self.set_density(ids, d))
            items = [(d, f"{n}  ·  {d}") for n, d in MATERIALS]

            def match():
                now = None if row.isMixed() else next((d for _, d in MATERIALS if abs(d - row.value()) < .005 * d), None)
                combo.sync(items, now, "From a material…")
            self.bind(match)
            sec.add(Row("Material", combo, "Set the mass from the volume and a typical density (kg/m³)"))
        self.friction = self._slider(sec, "bodies", ids, "friction", "Friction", "number", 0, 1.5,
                                     "Grip against other parts: 0 = ice, 0.6 = wood, 1 = rubber", hard="min")
        if self.at_least("balanced"):
            self.bounce = self._slider(sec, "bodies", ids, "restitution", "Bounciness", "number", 0, 1,
                                       "0 = lands dead, 1 = bounces back to nearly the same height")
            self._quantity(sec, "bodies", ids, "linear_damping", "Air drag", "damping",
                           "Slows straight-line motion: resisting force per unit of speed")
        if self.at_least("engineering"):
            self._quantity(sec, "bodies", ids, "angular_damping", "Turning drag", "angular_damping",
                           "Slows spinning: resisting torque per unit of turning speed")
        if self.at_least("balanced"):
            self._toggle(sec.add, "bodies", ids, "collides", "Collides with other parts",
                         "Off: passes through everything, including the ground")
            self._toggle(sec.add, "bodies", ids, "visible", "Visible in the view", "Hidden parts still take part in the simulation")

    def set_density(self, ids, density):
        with self.session.edit("Set density", merge=f"density:{','.join(ids)}") as s:
            for i in ids:
                v, _ = body_volume(s, s.bodies[i])
                if v > 0:
                    s.bodies[i].mass = density * v

    def _mesh_section(self, b):
        a = self.scene.assets[b.asset]
        sec = self.section("Imported mesh")
        names = ["Triangles", "Collision shape"] + (["Source"] if a.source and self.at_least("balanced") else [])
        if self.at_least("engineering"):
            names.append("Volume")
        facts = sec.add(Facts(names))
        facts.set("Triangles", f"{len(a.faces):,}")
        facts.set("Collision shape", f"{len(a.hulls)} convex pieces" if len(a.hulls) > 1 else "One convex hull")
        facts.set("Source", a.source if len(a.source) < 30 else a.source[:14] + "…" + a.source[-14:])

        def volume():
            v, exact = body_volume(self.scene, self.scene.bodies[b.id])
            facts.set("Volume", f"{v * 1e6:,.2f} cm³" + ("" if exact else " (hull)"))
        if self.at_least("engineering"):
            self.bind(volume)
        if len(a.hulls) <= 1:
            sec.add(Note("Holes and hollows are filled in for collisions. Fit a concave shape if other parts must reach into them."))
        self.fit_button = button("Fit concave shape" if len(a.hulls) <= 1 else "Fit again…", lambda: self.decompose_requested.emit(b.id),
                                 "mesh", "Split the collision shape into several convex pieces that follow hollows and holes")
        sec.add(self.fit_button)

    def _connections_section(self, id):
        links = self.scene.constraints_of(id)
        sec = self.section(f"Joints ({len(links)})" if links else "Joints")
        self.links = []
        for c in links:
            r = LinkRow(c.type, c.name, "to " + self._other(c, id), f"{TYPE_NAMES[c.type]}. Click to edit it.")
            r.clicked.connect(lambda _=False, cid=c.id: self.session.select([], [cid]))
            sec.layout_.setSpacing(2)
            self.links.append(sec.add(r))
        if not links:
            sec.add(Note("Not joined to anything yet."))

    # -- several bodies ------------------------------------------------------------------------------------------
    def _build_bodies(self, ids):
        head = QHBoxLayout()
        head.setSpacing(8)
        col = ColorButton("Colour of all selected parts")
        col.picked.connect(lambda c: self._set("bodies", ids, "color", c, "Colour", merge=False))
        self.bind(lambda: col.setValue(self.scene.bodies[ids[-1]].color,
                                       any(self.scene.bodies[i].color != self.scene.bodies[ids[-1]].color for i in ids)))
        head.addWidget(col)
        title = QLabel(f"{len(ids)} parts selected")
        title.setProperty("heading", "true")
        head.addWidget(title, 1)
        self.content.addLayout(head)
        self.content.addWidget(Note("Changes apply to all of them. Use the move and rotate tools to transform them together."))
        self._motion(ids)
        self._physics_section(ids)
        facts = Facts(["Total mass"])
        self.content.addWidget(facts)
        self.bind(lambda: facts.set("Total mass", format_quantity(sum(self.scene.bodies[i].mass for i in ids), "mass")))

    # -- one constraint ------------------------------------------------------------------------------------------
    def _con(self, cid) -> Constraint:
        return self.scene.constraints[cid]

    def _build_constraint(self, cid):
        c = self._con(cid)
        head = QHBoxLayout()
        head.setSpacing(6)
        head.addWidget(self._name_edit("constraints", cid), 1)
        self.enabled = self._toggle(None, "constraints", [cid], "enabled", "Enabled", "Off: the joint is ignored, as if it were not there")
        head.addWidget(self.enabled)
        self.content.addLayout(head)
        self.type_combo = Combo(TYPE_TIPS[c.type])
        self.type_combo.picked.connect(lambda t: self.set_type(cid, t))
        self.bind(lambda: self.type_combo.sync([(t, TYPE_NAMES[t], t) for t in CONSTRAINT_TYPES], self._con(cid).type))
        self.content.addWidget(Row("Type", self.type_combo))
        self._ends(cid)
        if c.type in JOINTS or c.type == "ball" or c.type == "distance":
            self._limits_section(cid)
        if c.type in JOINTS:
            self._pose_section(cid)
        if c.type in JOINTS:
            self._drive_section(cid)
        self._feel_section(cid)
        self._frame_section(cid)
        if c.type in JOINTS and (self.at_least("balanced") or self._couplings(cid)):
            self._coupling_section(cid)
        if self.at_least("engineering"):
            sec = self.section("Advanced")
            self._toggle(sec.add, "constraints", [cid], "collide_connected", "Let A and B touch",
                         "On: the two joined parts also collide with each other. Usually off, because they overlap at the joint.")
            facts = sec.add(Facts(["Joint force", "Separation"]))
            facts.setToolTip("Force carried by the joint, and how far its two sides have been pulled apart")

            def show():
                st = self.session.engine.constraint_state(cid)
                facts.set("Joint force", "–" if st.force is None else f"{st.force:.2f} N")
                facts.set("Separation", format_quantity(st.error, "length", self.unit, 3))
            self._live_fns.append(show)
        self.content.addWidget(button("Delete joint", lambda: self._delete([cid]), "trash", "Remove this joint; the parts stay",
                                      flat=True, danger=True), 0, Qt.AlignLeft)

    def _delete(self, cids):
        with self.session.edit("Delete"):
            for i in cids:
                self.scene.remove_constraint(i)

    def set_type(self, cid, new):
        with self.session.edit("Change joint type") as s:
            notes = change_type(s, s.constraints[cid], new)
        if notes:
            self.session.message.emit("info", f"{self._con(cid).name}: removed {' and '.join(notes)}, which a "
                                              f"{TYPE_NAMES[new].lower()} cannot use.")

    def set_body(self, cid, side, body):
        self.session.stop_to_edit()             # the joint keeps its present place in the world
        with self.session.edit("Reconnect joint") as s:
            retarget(s, s.constraints[cid], side, body)

    def swap(self, cid):
        with self.session.edit("Swap A and B") as s:
            swap_sides(s, s.constraints[cid])

    def _ends(self, cid):
        box = QWidget()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        col = QVBoxLayout()
        col.setSpacing(6)
        tip = "Changing a side keeps the joint where it is in the world"
        self.body_a, self.body_b = Combo(tip), Combo(tip)
        for side, w in (("a", self.body_a), ("b", self.body_b)):
            w.picked.connect(lambda i, side=side: self.set_body(cid, side, i or None))
            col.addWidget(Row(f"Part {side.upper()}", w))
        lay.addLayout(col, 1)
        self.swap_button = tool_button("flip", lambda: self.swap(cid),
                                       "Swap A and B. Limits and values keep their meaning; only which side counts as the base changes.")
        lay.addWidget(self.swap_button)
        self.content.addWidget(box)

        def update():
            items = [("", "World", "world")] + [(b.id, b.name, b.shape) for b in self.scene.bodies.values()]
            c = self._con(cid)
            self.body_a.sync(items, c.body_a or "")
            self.body_b.sync(items, c.body_b or "")
        self.bind(update)

    # limits
    def set_limits(self, cid, lower, upper, second=False):
        self.session.set_limits(cid, lower, upper, second)

    def _on_limits_changed(self, cid):
        """Refresh only the limit controls of the selected joint, in place and without a rebuild."""
        if cid != self._limit_cid or self._limit_updater is None or cid not in self.scene.constraints:
            return
        self._limit_updater()
        self.live()

    def _limits_section(self, cid):
        c = self._con(cid)
        kind = value_kind(c)
        distance, ball = c.type == "distance", c.type == "ball"
        sec = self.section("Length" if distance else "Limits")
        self.limit_tag = Tag()
        sec.corner.addWidget(self.limit_tag)
        if distance:
            seg = Segmented([("rod", "Rod"), ("rope", "Rope"), ("range", "Range")],
                            ["Fixed length", "May go slack but never longer", "Free between two lengths"])
            seg.setAccessibleName("Link kind")
            self.link_kind = seg

            def pick(k):
                c = self._con(cid)
                top = c.upper if c.upper > 1e-6 else self._value(cid)
                self.set_limits(cid, *{"rod": (top, top), "rope": (0, top), "range": (top * .5, top)}[k])
            seg.picked.connect(pick)
            self.bind(lambda: seg.setValue("rod" if self._con(cid).lower == self._con(cid).upper
                                           else "rope" if self._con(cid).lower <= 0 else "range"))
            sec.add(seg)
        else:
            self.limited = self._toggle(None, "constraints", [cid], "limited", "Use limits", "Stop the joint at these values")
            sec.corner.addWidget(self.limited)
        tip = ("How far it may tilt from its zero direction" if ball else "The allowed range. Drag the handles or type.")
        self.range = RangeEdit(kind, self.unit, single=ball, minimum=0.0 if distance else -math.inf, tip=tip,
                               names=("Shortest", "Longest") if distance else None)
        self.range.rangeEdited.connect(lambda lo, hi: self.set_limits(cid, 0.0 if ball else lo, hi))
        sec.add(self.range)
        if c.type == "universal":
            t2 = self._toggle(None, "constraints", [cid], "limited2", "Use second limits", "Stop the second axis at these values")
            row = Row("Second axis (Y)", t2, "The rotation about the joint's Y axis, after the first one", stretch=False)
            sec.add(row)
            self.range2 = RangeEdit("angle", tip="Allowed range of the second axis")
            self.range2.rangeEdited.connect(lambda lo, hi: self.set_limits(cid, lo, hi, True))
            sec.add(self.range2)

        def update():
            c = self._con(cid)
            self.range.setLimited(c.limited or distance)
            self.range.setRange(0.0 if ball else c.lower, c.upper)
            self.range.setRest(c.rest if c.type in JOINTS and c.stiffness > 0 else None)
            if c.type == "universal":
                self.range2.setLimited(c.limited2)
                self.range2.setRange(c.lower2, c.upper2)
                self.range2.setRest(c.rest2 if c.stiffness > 0 else None)
        self.bind(update)
        self._limit_cid = cid
        self._limit_updater = update

        def show():
            st = self.session.engine.constraint_state(cid)
            c = self._con(cid)
            hit = st.at_limit and (c.limited or c.limited2) and not distance
            on1 = hit and c.limited and (st.value <= c.lower + 6e-3 or st.value >= c.upper - 6e-3)
            self.range.setValue(st.value, on1)
            if c.type == "universal":
                self.range2.setValue(st.value2, hit and c.limited2 and (st.value2 <= c.lower2 + 6e-3 or st.value2 >= c.upper2 - 6e-3))
            taut = distance and c.lower < c.upper and st.value >= c.upper - 1e-4
            self.limit_tag.set("At limit" if hit else "Taut" if taut else "", "warning")
        self._live_fns.append(show)
        if self.at_least("balanced"):
            choices = [("lower", "Shortest" if distance else "Lower"), ("upper", "Longest" if distance else "Upper")]
            if ball:
                choices = [("upper", "Cone angle")]
            if c.type in JOINTS:
                choices.append(("rest", "Rest"))
            row = QHBoxLayout()
            row.setSpacing(5)
            row.addWidget(Note("Use current as"))
            row.addStretch(1)
            for which, text in choices:
                chip = Chip(text)
                chip.setToolTip(f"Set “{text.lower()}” to the joint's current value")
                chip.clicked.connect(lambda _=False, w=which: self.set_from_current(cid, w))
                row.addWidget(chip)
            sec.add(row)

    def _value(self, cid):
        return self.session.engine.constraint_state(cid).value

    def set_from_current(self, cid, which):
        """Copy the live value (both axes of a universal joint) to "lower", "upper" or "rest"."""
        st = self.session.engine.constraint_state(cid)
        with self.session.edit(f"Set {which} from current") as s:
            c = s.constraints[cid]
            for n, v in (("", st.value), ("2", st.value2))[:2 if c.type == "universal" else 1]:
                v = round(float(v), 9)
                setattr(c, which + n, v)
                if which == "lower":
                    setattr(c, "upper" + n, max(v, getattr(c, "upper" + n)))
                elif which == "upper":
                    setattr(c, "lower" + n, min(v, getattr(c, "lower" + n)))

    # pose
    def travel(self, c, second=False):
        n = "2" if second else ""
        if getattr(c, "limited" + n):
            lo, hi = getattr(c, "lower" + n), getattr(c, "upper" + n)
            if hi > lo:
                return lo, hi
        if value_kind(c) == "angle":
            return -math.pi, math.pi
        m = max(0.1, 1.5 * abs(c.lower), 1.5 * abs(c.upper))
        return -m, m

    def _pose_section(self, cid):
        c = self._con(cid)
        blocked = pose_blocked(self.scene, c)
        sec = self.section("Pose", expanded=not blocked)
        if blocked:
            sec.add(Note(blocked))
            return
        kind, two = value_kind(c), c.type == "universal"
        tip = "Moves everything on side B of the joint"
        self.pose = SliderRow("First axis" if two else "Angle" if kind == "angle" else "Travel", kind, -1, 1, tip, hard=False,
                              length_unit=self.unit)
        rows = [sec.add(self.pose)]
        if two:
            self.pose2 = SliderRow("Second axis", kind, -1, 1, tip, hard=False)
            rows.append(sec.add(self.pose2))
        hint = sec.add(Note("Turn the simulation off to change this."))
        hint.hide()

        def send(_):
            self.session.set_constraint_value(cid, self.pose.value(), self.pose2.value() if two else None)
        for r in rows:
            r.valueEdited.connect(send)

        def update():
            c, start = self._con(cid), self.session.editable
            st = self.session.engine.constraint_state(cid)
            hint.setVisible(not start)
            for r, second, v in zip(rows, (False, True), (st.value, st.value2)):
                lo, hi = self.travel(c, second)
                r.setRange(min(lo, v) if start else lo, max(hi, v) if start else hi)
                r.setEnabled(start)
                if start:
                    r.setValue(v)
        self.bind(update)

    # drive
    def set_drive(self, cid, mode):
        """The target changes meaning between modes, so it restarts from where the joint is (or at rest)."""
        st = self.session.engine.constraint_state(cid)
        with self.session.edit("Drive") as s:
            c = s.constraints[cid]
            if mode == "position" and c.drive != "position":
                c.target, c.target2 = round(st.value, 6), round(st.value2, 6)
                if c.limited:
                    c.target = min(max(c.target, c.lower), c.upper)
                if c.limited2:
                    c.target2 = min(max(c.target2, c.lower2), c.upper2)
            elif mode == "velocity" and c.drive != "velocity":
                c.target = c.target2 = 0.0
            c.drive = mode

    def _drive_section(self, cid):
        c = self._con(cid)
        turning, two = value_kind(c) == "angle", c.type == "universal"
        sec = self.section("Motor")
        seg = Segmented([("off", "Off"), ("position", "Hold position"), ("velocity", "Keep speed")],
                        ["No motor: the joint moves freely", "Pushes the joint towards a target position",
                         "Keeps the joint moving at a target speed"])
        seg.setAccessibleName("Motor")
        seg.picked.connect(lambda m: self.set_drive(cid, m))
        self.drive = sec.add(seg)
        box = QWidget()
        inner = QVBoxLayout(box)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(8)
        sec.add(box)
        self.target = SliderRow("Target", value_kind(c), -1, 1, "Where, or how fast, the motor drives the joint", hard=False,
                                length_unit=self.unit)
        targets = [("target", self.target)]
        if two:
            self.target2 = SliderRow("Second target", "angle", -1, 1, "Target of the second axis", hard=False)
            targets.append(("target2", self.target2))
        for f, r in targets:
            r.valueEdited.connect(lambda v, f=f: self._set("constraints", [cid], f, v, "Motor target"))
            inner.addWidget(r)
        self.drive_max = self._drive_field(inner, cid, "drive_max", "Strongest push", "torque" if turning else "force",
                                           "The most torque or force the motor can apply. It gives way beyond this.")
        gain = None
        if self.at_least("balanced"):
            gain = self.drive_gain = self._drive_field(inner, cid, "drive_gain", "Firmness", "number",
                                                       "How hard the motor reacts to being off target. Higher is stiffer.")

        def update():
            c = self._con(cid)
            seg.setValue(c.drive)
            box.setVisible(c.drive != "off")
            speed = c.drive == "velocity"
            for f, r in targets:
                r.edit.setKind(rate_kind(c) if speed else value_kind(c))
                if speed:
                    m = 2 * math.pi if turning else 0.5
                    m = max(m, 1.2 * abs(getattr(c, f)))
                    r.setRange(-m, m)
                else:
                    lo, hi = self.travel(c, f == "target2")
                    r.setRange(min(lo, getattr(c, f)), max(hi, getattr(c, f)))
                r.setValue(getattr(c, f))
            if gain:
                gain.setKind(("angular_damping" if turning else "damping") if speed else ("angular_stiffness" if turning else "stiffness"))
        self.bind(update)

        def show():
            c = self._con(cid)
            if c.drive == "off":
                return
            st = self.session.engine.constraint_state(cid)
            pair = (st.value, st.value2) if c.drive == "position" else (st.rate, st.rate2)
            for (_, r), v in zip(targets, pair):
                r.setMarker(None if self.session.editable else v)
        self._live_fns.append(show)

    def _drive_field(self, lay, cid, field, label, kind, tip):
        q = QuantityEdit(kind, label, 0.0, tip=tip, length_unit=self.unit)
        q.valueEdited.connect(lambda v: self._set("constraints", [cid], field, v, label))
        self._bind_values(q, "constraints", [cid], field)
        lay.addWidget(q)
        return q

    # springs and losses
    def _feel_section(self, cid):
        c = self._con(cid)
        ids, turning = [cid], value_kind(c) == "angle"
        if c.type == "spring":
            sec = self.section("Spring")
            self.stiffness = self._quantity(sec, "constraints", ids, "stiffness", "Stiffness", "stiffness",
                                            "Force for each metre of stretch. 100 N/m is a soft spring, 10 000 N/m a hard one.")
            self.rest = self._quantity(sec, "constraints", ids, "rest", "Rest length", "length", "Length at which the spring is relaxed")
            sec.add(button("Relaxed at current length", lambda: self.set_from_current(cid, "rest"),
                           tip="Use the current length as the rest length"))
            self.damping = self._quantity(sec, "constraints", ids, "damping", "Damping", "damping", "Takes energy out of the bouncing")
            facts = sec.add(Facts(["Length now"]))
            self._live_fns.append(lambda: facts.set("Length now", format_quantity(self._value(cid), "length", self.unit, 1)))
            return
        if c.type in ("fixed", "distance") or (c.type != "spring" and not self.at_least("balanced")):
            return
        sec = self.section("Spring and resistance", expanded=self.at_least("engineering") or c.stiffness > 0)
        self.damping = self._quantity(sec, "constraints", ids, "damping", "Damping", "angular_damping" if turning else "damping",
                                      "Resistance that grows with speed, like moving through oil")
        self.dry = self._quantity(sec, "constraints", ids, "dry_friction", "Dry friction", "torque" if turning else "force",
                                  "Constant resistance that must be overcome before the joint moves, like a tight screw")
        self.stiffness = self._quantity(sec, "constraints", ids, "stiffness", "Return spring", "angular_stiffness" if turning else "stiffness",
                                        "Pulls the joint back to its rest value. 0 = no spring.")
        if c.type != "ball":
            self.rest = self._quantity(sec, "constraints", ids, "rest", "Rest value", value_kind(c),
                                       "Where the return spring is relaxed", -math.inf)
            if c.type == "universal":
                self._quantity(sec, "constraints", ids, "rest2", "Second rest", "angle", "Rest value of the second axis", -math.inf)

    # placement
    def _write_anchor(self, s, c, position, side=None):
        from ..mathx import relative
        if side:
            body = c.body_a if side == "a" else c.body_b
            p, _ = relative(*s.body_frame(body), position, (1, 0, 0, 0))
            setattr(c, f"pos_{side}", p.tolist())
        else:
            delta = np.array(position, float) - s.world_frame(c)[0]
            for end in "ab":
                body = c.body_a if end == "a" else c.body_b
                p, q = s.world_frame(c, end)
                p, q = relative(*s.body_frame(body), p + delta, q)
                setattr(c, f"pos_{end}", p.tolist())
                setattr(c, f"rot_{end}", q.tolist())

    def preview_anchor(self, cid, position, side=None):
        """Opt-in live preview while typing an anchor coordinate: no undo entry until commit."""
        if not self.session.editable or cid not in self.scene.constraints:
            return
        if self._anchor_preview is None:
            if not self.session.begin_transform():
                return
            self._anchor_preview = (cid, side)
        c = self.scene.constraints.get(cid)
        if c is None:
            return
        self._write_anchor(self.scene, c, position, side)
        self.session.transform_changed.emit()
        self.session.frame.emit()

    def cancel_anchor_preview(self, cid=None, side=None):
        if self._anchor_preview is None:
            return
        if cid is not None and self._anchor_preview != (cid, side):
            return
        self._anchor_preview = None
        self.session.end_transform(commit=False)

    def move_anchor(self, cid, position, side=None):
        """World position of both sides together, or of one end of a spring or link."""
        if self._anchor_preview is not None:
            self._anchor_preview = None
            self.session.end_transform(commit=False)
        with self.session.edit("Move anchor", merge=f"anchor{side}:{cid}") as s:
            c = s.constraints[cid]
            if side:
                self._write_anchor(s, c, position, side)
            else:
                self._transform_constraint(cid, kind="move", translation=np.array(position, float) - s.world_frame(c)[0])

    def set_axis(self, cid, direction):
        """Point the joint's axis along a world direction, keeping its current value."""
        if np.linalg.norm(direction) < 1e-9:
            return
        with self.session.edit("Joint axis", merge=f"axis:{cid}") as s:
            p, q = s.world_frame(s.constraints[cid])
            here = quat_from_z(quat_rotate(q, [0, 0, 1]))
            self._transform_constraint(cid, kind="rotate", rotation=quat_mul(quat_from_z(direction), quat_conj(here)), pivot=p)

    def flip(self, cid):
        with self.session.edit("Flip axis") as s:
            flip_axis(s.constraints[cid])

    def _transform_constraint(self, cid, **delta):
        ss = self.session
        keep = ss.selected_bodies, ss.selected_constraints
        ss.selected_bodies, ss.selected_constraints = [], [cid]
        try:
            ss.transform_selection(**delta)
        finally:
            ss.selected_bodies, ss.selected_constraints = keep

    def _frame_section(self, cid):
        c = self._con(cid)
        link = c.type in ("spring", "distance")
        sec = self.section("Placement")
        note = sec.add(Note("Placement can be changed when the simulation is off."))
        self.off_link = sec.add(button("Turn simulation off", self.session.stop, "power"))
        locked = []
        if not link:
            pick = self.pick_button = button("Pick on model", lambda: self.pick_anchor_requested.emit(cid), "pick",
                                             "Click a point on a part to put the joint there")
            locked.append(sec.add(pick))
        self.anchors = {}
        if link or self.at_least("balanced"):
            for side in ("a", "b") if link else (None,):
                v = VectorEdit("length", f"End {side.upper()}" if side else "Position", length_unit=self.unit,
                               tip="World position", live_preview=True)
                v.valueEdited.connect(lambda p, _i, side=side: self.move_anchor(cid, p, side))
                v.previewEdited.connect(lambda p, _i, side=side: self.preview_anchor(cid, p, side))
                v.previewCancelled.connect(lambda side=side: self.cancel_anchor_preview(cid, side))
                self.bind(lambda v=v, side=side: v.setValue(self.scene.world_frame(self._con(cid), side or "a")[0]))
                self.anchors[side or "both"] = v
                locked.append(sec.add(v))
        if c.type in JOINTS:
            seg = self.axis = Segmented([(0, "X"), (1, "Y"), (2, "Z")], ["Point the axis along the world's X", "… Y", "… Z"])
            seg.setAccessibleName("Axis")
            seg.picked.connect(lambda i: self.set_axis(cid, np.eye(3)[i]))
            fl = self.flip_button = tool_button("flip", lambda: self.flip(cid),
                                                "Reverse the positive direction. Limits then apply the other way round.")
            row = QHBoxLayout()
            row.setSpacing(8)
            lab = QLabel("Axis")
            lab.setProperty("muted", "true")
            lab.setFixedWidth(LABEL_WIDTH)
            row.addWidget(lab)
            row.addWidget(seg, 1)
            row.addWidget(fl)
            sec.add(row)
            locked += [seg, fl]
            vec = None
            if self.at_least("engineering"):
                vec = self.axis_vector = VectorEdit("number", "Axis direction", tip="World direction of the joint axis; any length")
                vec.valueEdited.connect(lambda v, _i: self.set_axis(cid, v))
                locked.append(sec.add(vec))

            def update():
                z = quat_rotate(self.scene.world_frame(self._con(cid))[1], [0, 0, 1])
                i = int(np.argmax(np.abs(z)))
                seg.setValue(i if abs(z[i]) > .99999 else None)
                if vec:
                    vec.setValue(np.round(z, 6) + 0.0)
            self.bind(update)

        def gate():
            start = self.session.editable
            note.setVisible(not start)
            self.off_link.setVisible(not start)
            for w in locked:
                w.setEnabled(start)
        self.bind(gate)

    # couplings
    def coupling_candidates(self, cid):
        """[(constraint id, axis, text)] that could lead this joint."""
        out = []
        for c in self.scene.constraints.values():
            if c.id != cid and c.type in JOINTS:
                out.append((c.id, 0, c.name + (" · first axis" if c.type == "universal" else "")))
                if c.type == "universal":
                    out.append((c.id, 1, c.name + " · second axis"))
        return out

    def add_coupling(self, cid, leader, axis=0):
        """Make ``cid`` follow ``leader``; starts from the present positions so nothing jumps."""
        a, b = self._con(leader), self._con(cid)
        ratio = {("angle", "length"): 0.01, ("length", "angle"): 100.0}.get((value_kind(a), value_kind(b)), 1.0)
        e = self.session.engine
        lead = e.constraint_state(leader)
        offset = e.constraint_state(cid).value - ratio * (lead.value2 if axis else lead.value)
        return self.session.add_coupling(leader, cid, leader_axis=axis, ratio=ratio, name=f"{b.name} follows {a.name}",
                                         offset=0.0 if abs(offset) < 1e-6 else round(offset, 9))

    def _coupling_section(self, cid):
        ks = self._couplings(cid)
        sec = self.section(f"Couplings ({len(ks)})" if ks else "Couplings", expanded=bool(ks) or self.at_least("engineering"))
        self.coupling_rows = {}
        for k in ks:
            self._coupling_card(sec, cid, k.id)
        options = self.coupling_candidates(cid)
        if not ks:
            sec.add(Note("Like gears or a tendon: this joint can copy the motion of another one."
                         if options else "Add another hinge or slider to couple this joint to it."))
        if options:
            b = self.couple_button = button("Follow another joint…", icon_name="coupling", tip="Choose the joint that leads")
            m = QMenu(b)
            m.aboutToShow.connect(lambda: self._fill_leaders(m, cid))
            b.setMenu(m)
            sec.add(b)

    def _fill_leaders(self, menu, cid):
        menu.clear()
        for i, axis, text in self.coupling_candidates(cid):
            menu.addAction(text, lambda i=i, axis=axis: self.add_coupling(cid, i, axis))

    def _coupling_card(self, sec, cid, kid):
        k = self.scene.couplings[kid]
        follows = k.follower == cid
        table = "couplings"
        if self.coupling_rows:
            sec.layout_.addSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(4)
        title = QLabel("Follows" if follows else "Leads")
        title.setProperty("muted", "true")
        title.setFixedWidth(52)
        head.addWidget(title)
        combo = Combo("The joint at the other end of this coupling")
        combo.setAccessibleName("Leader" if follows else "Follower")
        head.addWidget(combo, 1)
        on = self._toggle(None, table, [kid], "enabled", "Coupling enabled", "Off: the two joints move independently")
        head.addWidget(on)
        head.addWidget(tool_button("trash", lambda: self.delete_coupling(kid), "Remove this coupling", "muted"))
        sec.add(head)

        def rewire(data):
            other, axis = data.rsplit("/", 1)
            with self.session.edit("Change coupling") as s:
                q = s.couplings[kid]
                setattr(q, "leader" if follows else "follower", other)
                setattr(q, "leader_axis" if follows else "follower_axis", int(axis))
        combo.picked.connect(rewire)
        ratio = self._quantity(sec, table, [kid], "ratio", "Ratio", "ratio",
                               "How far the follower moves for each unit of the leader. Negative = opposite direction.", -math.inf)
        offset = self._quantity(sec, table, [kid], "offset", "Offset", "angle", "Value of the follower when the leader is at zero", -math.inf)
        if self.at_least("engineering"):
            self._quantity(sec, table, [kid], "softness", "Softness", "time",
                           "Time the coupling takes to correct itself. Smaller is stiffer.", 1e-3, 1.0)

        def update():
            q = self.scene.couplings.get(kid)
            if not q:
                return
            combo.sync([(f"{i}/{a}", t) for i, a, t in self.coupling_candidates(cid)],
                       f"{q.leader}/{q.leader_axis}" if follows else f"{q.follower}/{q.follower_axis}")
            a, b = value_kind(self._con(q.leader)), value_kind(self._con(q.follower))
            offset.setKind(b)
            if a == b:
                ratio.setUnit(None)
            else:
                ua, ub = unit_for(a, self.unit), unit_for(b, self.unit)
                ratio.setUnit(Unit(f"{ub.suffix}/{ua.suffix}", ub.factor / ua.factor, 4))
        self.bind(update)
        self.coupling_rows[kid] = {"other": combo, "ratio": ratio, "offset": offset, "enabled": on}

    def delete_coupling(self, kid):
        with self.session.edit("Remove coupling") as s:
            s.couplings.pop(kid, None)

    # -- several constraints -------------------------------------------------------------------------------------
    def _build_constraints(self, ids):
        s = self.scene
        cons = [s.constraints[i] for i in ids]
        head = QHBoxLayout()
        title = QLabel(f"{len(ids)} joints selected")
        title.setProperty("heading", "true")
        head.addWidget(title, 1)
        self.enabled = self._toggle(None, "constraints", ids, "enabled", "Enabled", "Turn all selected joints on or off")
        head.addWidget(self.enabled)
        self.content.addLayout(head)
        counts = Counter(c.type for c in cons)
        self.content.addWidget(Note(", ".join(f"{n} × {TYPE_NAMES[t].lower()}" for t, n in counts.items())
                                    + ". Changes apply to all of them."))
        kinds = {value_kind(c) for c in cons}
        types = set(counts)
        same = len(kinds) == 1
        turning = "angle" in kinds
        if same and types <= {"hinge", "slider", "universal"}:
            sec = self.section("Limits")
            self.limited = self._toggle(None, "constraints", ids, "limited", "Use limits", "Stop the joints at these values")
            sec.corner.addWidget(self.limited)
            self.shared = {}
            for f, text in (("lower", "Lower"), ("upper", "Upper")):
                q = QuantityEdit(kinds.copy().pop(), text, tip=f"{text} limit of every selected joint", length_unit=self.unit)
                q.valueEdited.connect(lambda v, f=f: self._shared_limit(ids, f, v))
                self._bind_values(q, "constraints", ids, f)
                self.shared[f] = sec.add(q)
            sec = self.section("Motor")
            seg = self.drive = Segmented([("off", "Off"), ("position", "Hold position"), ("velocity", "Keep speed")])
            seg.setAccessibleName("Motor")
            seg.picked.connect(lambda m: self._shared_drive(ids, m))

            def update():
                modes = {self._con(i).drive for i in ids}
                seg.setValue(modes.pop() if len(modes) == 1 else None)
            self.bind(update)
            sec.add(seg)
            self._quantity(sec, "constraints", ids, "drive_max", "Strongest push", "torque" if turning else "force",
                           "The most the motor can apply")
        if same and not types & {"fixed", "distance"}:
            sec = self.section("Spring and resistance")
            self.damping = self._quantity(sec, "constraints", ids, "damping", "Damping", "angular_damping" if turning else "damping",
                                          "Resistance that grows with speed")
            if self.at_least("balanced"):
                self._quantity(sec, "constraints", ids, "stiffness", "Stiffness", "angular_stiffness" if turning else "stiffness",
                               "Pull towards the rest value")
                if "spring" not in types:
                    self._quantity(sec, "constraints", ids, "dry_friction", "Dry friction", "torque" if turning else "force",
                                   "Constant resistance before the joint moves")
        elif not same:
            self.content.addWidget(Note("Turning and sliding joints use different units, so select one kind to edit their values together."))
        self.content.addWidget(button("Delete joints", lambda: self._delete(ids), "trash", flat=True, danger=True), 0, Qt.AlignLeft)

    def _shared_limit(self, ids, field, v):
        with self.session.edit("Limits", merge=f"{field}:{','.join(ids)}") as s:
            for i in ids:
                c = s.constraints[i]
                setattr(c, field, v)
                c.lower, c.upper = (c.lower, max(c.lower, c.upper)) if field == "lower" else (min(c.lower, c.upper), c.upper)

    def _shared_drive(self, ids, mode):
        with self.session.edit("Drive"):
            for i in ids:
                self.set_drive(i, mode)


__all__ = ["InspectorPanel", "change_type", "retarget", "swap_sides", "flip_axis", "value_kind", "body_volume"]
