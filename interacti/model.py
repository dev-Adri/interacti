"""The Interacti document model: plain data, no Qt, no physics engine.

Everything is SI internally (metres, kilograms, seconds, radians, newtons).
Quaternions are [w, x, y, z]. World is right handed, Z up.
"""
from __future__ import annotations

import copy
import math
import uuid
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from .mathx import compose, relative

SHAPES = ("box", "sphere", "cylinder", "capsule", "cone", "mesh")
# Default size parameters (metres). Lengths run along local Z and are centred on the origin.
# capsule "length" is the straight section, excluding the end caps.
SHAPE_DEFAULTS = {
    "box": {"x": 0.1, "y": 0.1, "z": 0.1},
    "sphere": {"radius": 0.05},
    "cylinder": {"radius": 0.05, "length": 0.1},
    "capsule": {"radius": 0.03, "length": 0.1},
    "cone": {"radius": 0.05, "length": 0.1},
    "mesh": {},
}
# fixed      no relative motion
# hinge      rotation about frame Z.             value = angle (rad)
# slider     translation along frame Z.          value = distance (m)
# ball       free rotation about the anchor.     value = total rotation angle; `upper` limits it
# universal  rotation about Z, then rotated Y.    value = angle Z, value2 = angle Y
# spring     elastic link between both anchors.  value = length; uses stiffness/damping/rest
# distance   inextensible link.                  value = length; lower..upper enforced (rod if equal, rope if lower=0)
CONSTRAINT_TYPES = ("fixed", "hinge", "slider", "ball", "universal", "spring", "distance")

MAX_BREP = 64 * 1024 ** 2       # bytes of exact CAD geometry kept per part


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def same_pose(p, q, p2, q2) -> bool:
    """Equal up to rounding: a tenth of a micrometre and about a thousandth of a degree."""
    q, q2 = np.asarray(q, float), np.asarray(q2, float)
    turn = min(np.abs(q - q2).max(), np.abs(q + q2).max())      # q and -q are the same rotation
    return bool(np.abs(np.subtract(p, p2)).max() < 1e-7 and turn < 1e-5)


@dataclass
class MeshAsset:
    """Immutable after creation: replace, never mutate (undo snapshots share it)."""
    id: str
    name: str
    vertices: np.ndarray            # (N,3) float64, metres, local coordinates
    faces: np.ndarray               # (M,3) int32, counter-clockwise outward
    source: str = ""                # original file name, for information only
    hulls: list = field(default_factory=list)  # convex pieces [(vertices, faces)]; empty = one convex hull
    brep: bytes = b""               # exact CAD shape (OpenCASCADE BREP), local coordinates in mm; empty for plain meshes
    trust_hulls: bool = False       # `hulls` were authored for this mesh: only other meshes need triangle checks against it


@dataclass
class Body:
    id: str = field(default_factory=lambda: new_id("body"))
    name: str = "Body"
    shape: str = "box"
    size: dict = field(default_factory=lambda: dict(SHAPE_DEFAULTS["box"]))
    asset: str | None = None        # MeshAsset id when shape == "mesh"
    position: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rotation: list = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    scale: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    motion: str = "dynamic"         # "dynamic" | "static"
    mass: float = 0.5               # kg; inertia is derived from the shape
    friction: float = 0.6
    restitution: float = 0.1        # 0..1 bounciness
    linear_damping: float = 0.0     # N per m/s
    angular_damping: float = 0.0    # N·m per rad/s
    collides: bool = True
    visible: bool = True
    color: list = field(default_factory=lambda: [0.36, 0.58, 0.85, 1.0])
    group: str = ""                 # tree folder, e.g. "Hand/Index"


@dataclass
class Constraint:
    """Joins body_a and body_b (None = world). Frames are in each body's local, UNSCALED coordinates.

    The coordinate is zero when frame_a and frame_b coincide in the world; positive values move B
    relative to A about/along frame A's +Z (and then about the rotated +Y for `universal`).
    """
    id: str = field(default_factory=lambda: new_id("con"))
    name: str = "Constraint"
    type: str = "hinge"
    body_a: str | None = None
    body_b: str | None = None
    pos_a: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rot_a: list = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    pos_b: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rot_b: list = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    enabled: bool = True
    limited: bool = False           # hinge/slider/universal axis 1, and ball (upper only)
    lower: float = -0.7853981633974483
    upper: float = 0.7853981633974483
    limited2: bool = False          # universal axis 2
    lower2: float = -0.3490658503988659
    upper2: float = 0.3490658503988659
    damping: float = 0.0            # N·s/m or N·m·s/rad
    stiffness: float = 0.0          # N/m or N·m/rad, pulls value towards `rest`
    rest: float = 0.0
    rest2: float = 0.0
    dry_friction: float = 0.0       # N or N·m
    drive: str = "off"              # "off" | "position" | "velocity" (hinge/slider/universal)
    target: float = 0.0             # rad, m, rad/s or m/s
    target2: float = 0.0
    drive_gain: float = 10.0        # N·m/rad or N/m (position); N·m·s/rad or N·s/m (velocity)
    drive_max: float = 10.0         # N·m or N, force ceiling
    collide_connected: bool = False
    group: str = ""


@dataclass
class Coupling:
    """follower value = ratio * leader value + offset."""
    id: str = field(default_factory=lambda: new_id("cpl"))
    name: str = "Coupling"
    leader: str = ""                # Constraint ids
    follower: str = ""
    leader_axis: int = 0            # 0 = value, 1 = value2 (universal)
    follower_axis: int = 0
    ratio: float = 1.0
    offset: float = 0.0
    softness: float = 0.02          # solver time constant in seconds, smaller = stiffer
    enabled: bool = True


@dataclass
class PoseControl:
    """A named slider in the Pose panel. It writes drive targets of several constraints at once.

    channels: [{"constraint": id, "axis": 0|1, "at0": v, "at1": v}] with linear interpolation.
    """
    id: str = field(default_factory=lambda: new_id("pose"))
    name: str = "Control"
    group: str = ""
    minimum: float = 0.0
    maximum: float = 1.0
    value: float = 0.0
    channels: list = field(default_factory=list)


@dataclass
class World:
    gravity_enabled: bool = True
    gravity: float = 9.81                       # magnitude, m/s^2
    gravity_direction: list = field(default_factory=lambda: [0.0, 0.0, -1.0])
    timestep: float = 0.002
    ground: bool = True                         # infinite collision plane at z = 0
    ground_friction: float = 0.8
    length_unit: str = "mm"                     # display only: mm, cm, m, in


@dataclass
class Scene:
    name: str = "Untitled"
    notes: str = ""
    world: World = field(default_factory=World)
    bodies: dict[str, Body] = field(default_factory=dict)
    constraints: dict[str, Constraint] = field(default_factory=dict)
    couplings: dict[str, Coupling] = field(default_factory=dict)
    controls: dict[str, PoseControl] = field(default_factory=dict)
    presets: dict[str, dict[str, float]] = field(default_factory=dict)  # name -> {control id: value}
    exclusions: list = field(default_factory=list)                      # [[body id, body id]] never collide
    assets: dict[str, MeshAsset] = field(default_factory=dict)
    collisions_enabled: bool = True                                     # False: nothing collides, not even with the ground
    # Where Reset puts the parts: body id -> [position, rotation]. A body without an entry has never been simulated,
    # so its present pose still counts as its reference.
    reference: dict[str, list] = field(default_factory=dict)
    # Motor targets changed by dragging: constraint id -> ((origin, origin2), (last, last2)).
    # Reset puts the origin back while the current target is still the last dragged one.
    drag_changes: dict[str, tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=dict)

    # -- reference pose ---------------------------------------------------
    def save_reference(self, missing_only=False) -> None:
        """Remember the present poses as the reference."""
        for i, b in self.bodies.items():
            if not (missing_only and i in self.reference):
                self.reference[i] = [list(b.position), list(b.rotation)]

    def off_reference(self) -> list[str]:
        """Bodies that are not at their recorded reference pose."""
        return [i for i, (p, q) in self.reference.items()
                if i in self.bodies and not same_pose(self.bodies[i].position, self.bodies[i].rotation, p, q)]

    # -- building ---------------------------------------------------------
    def add_body(self, body: Body) -> Body:
        self.bodies[body.id] = body
        return body

    def connect(self, type: str, a: str | None, b: str | None, position, rotation=(1, 0, 0, 0), **kw) -> Constraint:
        """Create a constraint with a WORLD-space frame; both local frames are derived from current poses."""
        c = Constraint(type=type, body_a=a, body_b=b, **kw)
        self.constraints[c.id] = c
        self.set_world_frame(c, position, rotation)
        return c

    def body_frame(self, body_id: str | None):
        if body_id is None:
            return np.zeros(3), np.array([1.0, 0, 0, 0])
        b = self.bodies[body_id]
        return np.array(b.position, float), np.array(b.rotation, float)

    def set_world_frame(self, c: Constraint, position, rotation) -> None:
        for side, body in (("a", c.body_a), ("b", c.body_b)):
            p, q = relative(*self.body_frame(body), position, rotation)
            setattr(c, f"pos_{side}", p.tolist())
            setattr(c, f"rot_{side}", q.tolist())

    def world_frame(self, c: Constraint, side: str = "a"):
        body = c.body_a if side == "a" else c.body_b
        return compose(*self.body_frame(body), getattr(c, f"pos_{side}"), getattr(c, f"rot_{side}"))

    # -- queries / editing --------------------------------------------------
    def constraints_of(self, body_id: str) -> list[Constraint]:
        return [c for c in self.constraints.values() if body_id in (c.body_a, c.body_b)]

    def remove_body(self, body_id: str) -> None:
        self.bodies.pop(body_id, None)
        for c in self.constraints_of(body_id):
            self.remove_constraint(c.id)
        self.exclusions = [p for p in self.exclusions if body_id not in p]
        self.reference.pop(body_id, None)

    def remove_constraint(self, cid: str) -> None:
        self.constraints.pop(cid, None)
        self.drag_changes.pop(cid, None)
        self.couplings = {k: v for k, v in self.couplings.items() if cid not in (v.leader, v.follower)}
        for ctl in self.controls.values():
            ctl.channels = [ch for ch in ctl.channels if ch["constraint"] != cid]
        dead = {k for k, v in self.controls.items() if not v.channels}
        self.controls = {k: v for k, v in self.controls.items() if k not in dead}
        self.presets = {n: {k: v for k, v in p.items() if k not in dead} for n, p in self.presets.items()}

    def connected(self, body_id: str) -> set[str]:
        """Bodies reachable through enabled constraints (never through the world)."""
        seen, todo = {body_id}, [body_id]
        while todo:
            for c in self.constraints_of(todo.pop()):
                for o in (c.body_a, c.body_b):
                    if c.enabled and o is not None and o not in seen:
                        seen.add(o)
                        todo.append(o)
        return seen

    def apply_control(self, control_id: str, value: float) -> None:
        ctl = self.controls[control_id]
        ctl.value = float(value)
        span = (ctl.maximum - ctl.minimum) or 1.0
        t = (ctl.value - ctl.minimum) / span
        for ch in ctl.channels:
            c = self.constraints.get(ch["constraint"])
            if c:
                setattr(c, "target2" if ch["axis"] else "target", ch["at0"] + t * (ch["at1"] - ch["at0"]))

    def merge(self, other: "Scene", offset=(0, 0, 0)) -> list[str]:
        """Insert a copy of another scene's contents (not its world settings or reference pose). Returns new body ids.
        Raises ValueError if ids already exist; use `with_new_ids()` first for templates."""
        other = other.snapshot()
        for name in ("bodies", "constraints", "couplings", "controls", "assets"):
            if set(getattr(self, name)) & set(getattr(other, name)) and name != "assets":
                raise ValueError(f"Duplicate {name} ids")
        for b in other.bodies.values():
            b.position = (np.array(b.position) + offset).tolist()
        for c in other.constraints.values():
            for side in "ab":
                if getattr(c, f"body_{side}") is None:
                    setattr(c, f"pos_{side}", (np.array(getattr(c, f"pos_{side}")) + offset).tolist())
        for name in ("bodies", "constraints", "couplings", "controls", "assets", "presets"):
            getattr(self, name).update(getattr(other, name))
        self.drag_changes.update(other.drag_changes)
        self.exclusions += other.exclusions
        return list(other.bodies)

    def with_new_ids(self) -> "Scene":
        """A copy with fresh ids, so the same template can be inserted twice."""
        s = self.snapshot()
        ids = {}
        for name, prefix in (("bodies", "body"), ("constraints", "con"), ("couplings", "cpl"), ("controls", "pose")):
            old = getattr(s, name)
            new = {}
            for k, v in old.items():
                ids[k] = v.id = new_id(prefix)
                new[v.id] = v
            setattr(s, name, new)
        for c in s.constraints.values():
            c.body_a, c.body_b = ids.get(c.body_a), ids.get(c.body_b)
        for c in s.couplings.values():
            c.leader, c.follower = ids[c.leader], ids[c.follower]
        for c in s.controls.values():
            for ch in c.channels:
                ch["constraint"] = ids[ch["constraint"]]
        s.presets = {n: {ids[k]: v for k, v in p.items()} for n, p in s.presets.items()}
        s.exclusions = [[ids[a], ids[b]] for a, b in s.exclusions]
        s.reference = {ids[k]: v for k, v in s.reference.items() if k in ids}
        s.drag_changes = {ids[k]: v for k, v in s.drag_changes.items() if k in ids}
        return s

    # -- snapshots / serialisation --------------------------------------------
    def snapshot(self) -> "Scene":
        """Deep copy that shares immutable mesh assets."""
        memo = {id(a): a for a in self.assets.values()}
        return copy.deepcopy(self, memo)

    def to_dict(self) -> dict:
        """JSON-compatible, WITHOUT mesh assets (io.project stores those separately)."""
        return {
            "name": self.name, "notes": self.notes, "world": asdict(self.world),
            "bodies": [asdict(b) for b in self.bodies.values()],
            "constraints": [asdict(c) for c in self.constraints.values()],
            "couplings": [asdict(c) for c in self.couplings.values()],
            "controls": [asdict(c) for c in self.controls.values()],
            "presets": copy.deepcopy(self.presets), "exclusions": copy.deepcopy(self.exclusions),
            "collisions_enabled": self.collisions_enabled, "reference": copy.deepcopy(self.reference),
            "drag_changes": {
                cid: [[float(v) for v in origin], [float(v) for v in last]]
                for cid, (origin, last) in self.drag_changes.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict, assets: dict[str, MeshAsset] | None = None) -> "Scene":
        def build(kind, data):
            known = {f.name for f in fields(kind)}
            return kind(**{k: v for k, v in data.items() if k in known})

        s = cls(name=d.get("name", "Untitled"), notes=d.get("notes", ""), world=build(World, d.get("world", {})))
        for name, kind in (("bodies", Body), ("constraints", Constraint), ("couplings", Coupling), ("controls", PoseControl)):
            setattr(s, name, {o.id: o for o in (build(kind, x) for x in d.get(name, []))})
        s.presets = d.get("presets", {})
        s.exclusions = d.get("exclusions", [])
        s.collisions_enabled = d.get("collisions_enabled", True)
        s.reference = {k: v for k, v in d.get("reference", {}).items() if k in s.bodies}
        changes = _drag_changes(d.get("drag_changes", {}))
        s.drag_changes = {k: v for k, v in changes.items() if k in s.constraints}
        s.assets = dict(assets or {})
        s.validate()
        return s

    def validate(self) -> None:
        """Raise ValueError with a readable message if references or values are broken."""
        _drag_changes(self.drag_changes)
        for b in self.bodies.values():
            if b.shape not in SHAPES:
                raise ValueError(f"{b.name}: unknown shape '{b.shape}'")
            if b.shape == "mesh" and b.asset not in self.assets:
                raise ValueError(f"{b.name}: its mesh data is missing")
            numbers = [*b.position, *b.rotation, *b.scale, b.mass, *b.size.values()]
            if not np.all(np.isfinite(numbers)):
                raise ValueError(f"{b.name}: contains a non-finite number")
            if b.mass <= 0 or min(b.scale) <= 0 or any(v <= 0 for v in b.size.values()):
                raise ValueError(f"{b.name}: mass, size and scale must be positive")
        for c in self.constraints.values():
            if c.type not in CONSTRAINT_TYPES:
                raise ValueError(f"{c.name}: unknown constraint type '{c.type}'")
            if c.body_a == c.body_b:
                raise ValueError(f"{c.name}: needs two different bodies")
            for o in (c.body_a, c.body_b):
                if o is not None and o not in self.bodies:
                    raise ValueError(f"{c.name}: refers to a missing body")
            if c.lower > c.upper or c.lower2 > c.upper2:
                raise ValueError(f"{c.name}: lower limit is above the upper limit")
        for c in self.couplings.values():
            if c.leader not in self.constraints or c.follower not in self.constraints:
                raise ValueError(f"{c.name}: refers to a missing constraint")


def _drag_changes(value) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """Validate and normalise the drag-target record to finite float pairs."""
    if not isinstance(value, dict):
        raise ValueError("'drag_changes' has an unexpected value")
    out = {}
    for cid, change in value.items():
        if not isinstance(cid, str) or not isinstance(change, (list, tuple)) or len(change) != 2:
            raise ValueError("'drag_changes' has an unexpected value")
        pairs = []
        for pair in change:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("'drag_changes' has an unexpected value")
            numbers = []
            for v in pair:
                if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                    raise ValueError("'drag_changes' has an unexpected value")
                number = float(v)
                if not math.isfinite(number):
                    raise ValueError("'drag_changes' contains a non-finite number")
                numbers.append(number)
            pairs.append((numbers[0], numbers[1]))
        out[cid] = (pairs[0], pairs[1])
    return out


def new_scene() -> Scene:
    """What the user starts from. Gravity is off, so that parts stay where they are put until it is wanted."""
    return Scene(world=World(gravity_enabled=False))
