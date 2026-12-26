"""Model reply -> validated Proposal -> native Constraint. No Qt, no network."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..mathx import mat_to_quat, quat_from_z, relative, vec
from ..model import CONSTRAINT_TYPES, Constraint, Scene

LENGTH_UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}
ANGLE_UNITS = {"deg": math.pi / 180, "rad": 1.0}
LINKS = ("spring", "distance")                       # two separate anchors, value = length
LINEAR = ("slider", *LINKS)
DRIVABLE = ("hinge", "slider", "universal")
NEEDS_AXIS = ("hinge", "slider", "universal")
LIMITABLE = ("hinge", "slider", "universal", "ball", "distance")
MAX_REPLY = 100_000


@dataclass
class Proposal:
    """World space, SI. Limits are relative to the current pose, except for links (real length)."""
    type: str = "hinge"
    name: str = "Constraint"
    anchor_a: np.ndarray = field(default_factory=lambda: np.zeros(3))
    anchor_b: np.ndarray = field(default_factory=lambda: np.zeros(3))      # used by links only
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0, 1]))
    axis2: np.ndarray | None = None                  # universal second axis
    limited: bool = False
    lower: float = -math.pi / 4
    upper: float = math.pi / 4
    limited2: bool = False
    lower2: float = -math.radians(20)
    upper2: float = math.radians(20)
    damping: float = 0.0
    stiffness: float = 0.0
    dry_friction: float = 0.0
    rest: float = 0.0
    rest2: float = 0.0
    drive: str = "off"
    target: float = 0.0
    target2: float = 0.0
    drive_gain: float = 10.0
    drive_max: float = 10.0
    collide_connected: bool = False
    assumptions: list = field(default_factory=list)


@dataclass
class Reply:
    kind: str                                        # "clarify" | "propose"
    message: str
    questions: list
    proposal: Proposal | None


# -- strict parsing ------------------------------------------------------------
def _no_duplicates(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("The reply repeats a field")
    return d


def _bad_constant(name):
    raise ValueError(f"The reply contains {name}, which is not a number")


def _fields(d, where, *names):
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be an object")
    missing, extra = [n for n in names if n not in d], [str(k)[:40] for k in d if k not in names]
    if missing or extra:
        raise ValueError(f"{where}: " + "; ".join(
            ([f"missing {', '.join(missing)}"] if missing else []) + ([f"unknown {', '.join(extra)}"] if extra else [])))
    return [d[n] for n in names]


def _number(v, where, low=-1e9, high=1e9):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:
        raise ValueError(f"{where} must be a number from {low:g} to {high:g}")
    return float(v)


def _text(v, where, limit):
    if not isinstance(v, str):
        raise ValueError(f"{where} must be text")
    return "".join(ch for ch in v if ch == "\n" or ch.isprintable()).strip()[:limit]


def _texts(v, where):
    if not isinstance(v, list) or len(v) > 20:
        raise ValueError(f"{where} must be a short list")
    return [_text(x, where, 1000) for x in v]


def _bool(v, where):
    if not isinstance(v, bool):
        raise ValueError(f"{where} must be true or false")
    return v


def _xyz(v, where, limit):
    return np.array([_number(x, where, -limit, limit) for x in _fields(v, where, "x", "y", "z")])


def _feature(name, features, where):
    if not isinstance(name, str) or name not in features:
        raise ValueError(f"{where} refers to unknown feature '{str(name)[:60]}'")
    return features[name]


def _anchor(v, features, where):
    name, point = _fields(v, where, "feature", "point_mm")
    if (name is None) == (point is None):
        raise ValueError(f"{where} needs either a feature or a point")
    return vec(_feature(name, features, where).point) if point is None else _xyz(point, where, 1e6) * 1e-3


def _axis(v, features, where):
    name, vector = _fields(v, where, "feature", "vector")
    if (name is None) == (vector is None):
        raise ValueError(f"{where} needs either a feature or a vector")
    if vector is None:
        axis = _feature(name, features, where).axis
        if axis is None:
            raise ValueError(f"{where}: feature '{name}' has no direction")
        return vec(axis)
    axis = _xyz(vector, where, 1e6)
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError(f"{where} has no length")
    return axis / np.linalg.norm(axis)


PROPOSAL_FIELDS = ("type", "name", "anchor_a", "anchor_b", "axis", "secondary_axis", "unit", "limits", "limits2", "rest",
                   "rest2", "damping", "stiffness", "dry_friction", "drive", "collide_connected", "assumptions")


def _proposal(d, features) -> Proposal:
    (kind, name, a, b, axis, axis2, unit, limits, limits2, rest, rest2, damping, stiffness, friction, drive, collide,
     assumptions) = _fields(d, "proposal", *PROPOSAL_FIELDS)
    if kind not in CONSTRAINT_TYPES:
        raise ValueError(f"Unknown constraint type '{str(kind)[:40]}'")
    p = Proposal(type=kind, name=_text(name, "name", 80) or kind.capitalize())
    p.assumptions = _texts(assumptions, "assumptions")
    p.anchor_a = _anchor(a, features, "anchor_a")
    p.anchor_b = p.anchor_a.copy() if b is None else _anchor(b, features, "anchor_b")
    p.collide_connected = _bool(collide, "collide_connected")
    p.damping, p.stiffness, p.dry_friction = (
        _number(v, n, 0) for v, n in ((damping, "damping"), (stiffness, "stiffness"), (friction, "dry_friction")))
    if kind in LINKS and b is None:
        raise ValueError(f"A {kind} needs anchor_b")
    if kind not in LINKS and np.linalg.norm(p.anchor_a - p.anchor_b) > 1e-4:
        p.assumptions.append(f"The two suggested anchors are {np.linalg.norm(p.anchor_a - p.anchor_b) * 1000:.2f} mm apart. "
                             "Bodies are joined where they are now, using anchor A.")
    if axis is not None:
        p.axis = _axis(axis, features, "axis")
    elif kind in NEEDS_AXIS:
        raise ValueError(f"A {kind} needs an axis")
    if axis2 is not None:
        p.axis2 = _axis(axis2, features, "secondary_axis")
    elif kind == "universal":
        raise ValueError("A universal joint needs secondary_axis")

    units = LENGTH_UNITS if kind in LINEAR else ANGLE_UNITS
    uses_unit = any(v is not None for v in (limits, limits2, rest, rest2, drive))
    if unit is None and uses_unit and kind != "fixed":
        raise ValueError("Limits, rest or drive are given without a unit")
    if unit is not None and (not isinstance(unit, str) or unit not in {**LENGTH_UNITS, **ANGLE_UNITS}):
        raise ValueError(f"Unknown unit '{str(unit)[:20]}'")
    if unit is not None and unit not in units and uses_unit and kind != "fixed":
        raise ValueError(f"A {kind} needs values in {' or '.join(units)}, not {unit}")
    scale = units.get(unit, 1.0)

    def value(v, where):
        return _number(v, where, -1e6, 1e6) * scale

    length = float(np.linalg.norm(p.anchor_b - p.anchor_a))
    if limits is not None:
        p.lower, p.upper = (value(v, "limits") for v in _fields(limits, "limits", "lower", "upper"))
        p.limited = kind in LIMITABLE
    elif kind == "distance":
        p.lower = p.upper = length
        p.limited = True
    if limits2 is not None:
        p.lower2, p.upper2 = (value(v, "limits2") for v in _fields(limits2, "limits2", "lower", "upper"))
        p.limited2 = kind == "universal"
    p.rest = value(rest, "rest") if rest is not None else (length if kind == "spring" else 0.0)
    p.rest2 = value(rest2, "rest2") if rest2 is not None else 0.0
    if drive is not None:
        mode, target, target2, gain, ceiling = _fields(drive, "drive", "mode", "target", "target2", "gain", "max_force")
        if mode not in ("position", "velocity"):
            raise ValueError("drive mode must be position or velocity")
        if kind not in DRIVABLE:
            raise ValueError(f"A {kind} cannot be driven")
        p.drive, p.target = mode, value(target, "drive target")
        p.target2 = 0.0 if target2 is None else value(target2, "drive target2")
        p.drive_gain, p.drive_max = _number(gain, "drive gain", 0), _number(ceiling, "drive max_force", 0)
    check(p)
    return p


def parse_reply(text: str, features: dict) -> Reply:
    """Raise ValueError with a readable message unless `text` is exactly one valid reply object."""
    if len(text) > MAX_REPLY:
        raise ValueError("The reply is too long")
    text = text.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:      # one code fence is harmless
        text = text.split("\n", 1)[1][:-3]
    try:
        d = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_bad_constant)
    except RecursionError:
        raise ValueError("The reply is nested too deeply") from None
    except json.JSONDecodeError:
        raise ValueError("The reply is not valid JSON") from None
    kind, message, questions, proposal = _fields(d, "reply", "kind", "message", "questions", "proposal")
    message, questions = _text(message, "message", 6000), _texts(questions, "questions")
    if kind == "clarify":
        if proposal is not None:
            raise ValueError("A question must not include a proposal")
        if not (questions or message):
            raise ValueError("The reply is empty")
        return Reply(kind, message, questions, None)
    if kind != "propose":
        raise ValueError("The reply must be a question or a proposal")
    return Reply(kind, message, questions, _proposal(proposal, features))


# -- proposal -> constraint ----------------------------------------------------
def check(p: Proposal) -> None:
    """Hard errors only. Also used on user edits."""
    if p.type not in CONSTRAINT_TYPES:
        raise ValueError(f"Unknown constraint type '{p.type}'")
    numbers = [*p.anchor_a, *p.anchor_b, *p.axis, *(p.axis2 if p.axis2 is not None else ()), p.lower, p.upper, p.lower2,
               p.upper2, p.damping, p.stiffness, p.dry_friction, p.rest, p.rest2, p.target, p.target2, p.drive_gain,
               p.drive_max]
    if not np.all(np.isfinite(numbers)):
        raise ValueError("A value is not finite")
    if min(p.damping, p.stiffness, p.dry_friction, p.drive_gain, p.drive_max) < 0:
        raise ValueError("Damping, stiffness, friction and drive values cannot be negative")
    if p.type in NEEDS_AXIS and np.linalg.norm(p.axis) < 1e-6:
        raise ValueError("The axis has no length")
    if p.type == "universal":
        if p.axis2 is None or np.linalg.norm(p.axis2) < 1e-6:
            raise ValueError("The second axis has no length")
        if np.linalg.norm(np.cross(p.axis, p.axis2)) < 0.1 * np.linalg.norm(p.axis) * np.linalg.norm(p.axis2):
            raise ValueError("The two universal axes must not be parallel")
        if p.limited2 and p.lower2 > p.upper2:
            raise ValueError("Axis 2: the lower limit is above the upper limit")
    if p.type == "ball" and p.limited and not 0 < p.upper <= math.pi + 1e-9:
        raise ValueError("A ball joint limit must be between 0 and 180 degrees")
    if p.type in ("hinge", "slider", "universal", "distance") and (p.limited or p.type == "distance") and p.lower > p.upper:
        raise ValueError("The lower limit is above the upper limit")
    if p.type == "distance" and (p.lower < 0 or p.upper <= 0):
        raise ValueError("Distances must be positive")
    if p.type == "spring":
        if p.stiffness <= 0:
            raise ValueError("A spring needs a stiffness above zero")
        if p.rest < 0:
            raise ValueError("The spring rest length cannot be negative")


def retyped(p: Proposal, kind: str) -> Proposal:
    """Same proposal as another joint type. Values whose meaning changes return to neutral defaults."""
    q = replace(p, type=kind)
    if (p.type in LINEAR) != (kind in LINEAR) or (p.type in LINKS) != (kind in LINKS) or "ball" in (p.type, kind):
        d = Proposal()
        for n in ("limited", "lower", "upper", "limited2", "lower2", "upper2", "damping", "stiffness", "dry_friction", "rest",
                  "rest2", "drive", "target", "target2", "drive_gain", "drive_max"):
            setattr(q, n, getattr(d, n))
        if kind == "slider":
            q.lower, q.upper = -0.05, 0.05
    if kind in LINKS:
        length = float(np.linalg.norm(q.anchor_b - q.anchor_a))
        if p.type not in LINKS:
            q.rest = q.lower = q.upper = length
        q.limited = kind == "distance"
        if kind == "spring" and q.stiffness <= 0:
            q.stiffness = 100.0
    if kind == "universal" and (q.axis2 is None or np.linalg.norm(np.cross(q.axis, q.axis2)) < 0.1):
        q.axis2 = np.cross(q.axis, np.eye(3)[np.argmin(np.abs(q.axis))])
    if kind not in DRIVABLE:
        q.drive = "off"
    return q


def _rotation(p: Proposal):
    if p.type in LINKS:
        return quat_from_z(p.anchor_b - p.anchor_a)
    if p.type != "universal":
        return quat_from_z(p.axis)
    z = vec(p.axis) / np.linalg.norm(p.axis)
    y = p.axis2 - (p.axis2 @ z) * z
    y /= np.linalg.norm(y)
    return mat_to_quat(np.column_stack([np.cross(y, z), y, z]))


def build_constraint(scene: Scene, body_a: str, body_b: str, p: Proposal) -> Constraint:
    """A new Constraint using the bodies' poses in `scene`, which is not modified."""
    check(p)
    k = p.type
    c = Constraint(name=p.name.strip()[:80] or k.capitalize(), type=k, body_a=body_a, body_b=body_b,
                   collide_connected=bool(p.collide_connected))
    q = _rotation(p)
    scene.set_world_frame(c, p.anchor_a, q)
    if k in LINKS:
        pos, rot = relative(*scene.body_frame(body_b), p.anchor_b, q)
        c.pos_b, c.rot_b = pos.tolist(), rot.tolist()
    if k == "fixed":
        return c
    c.damping = float(p.damping)
    if k != "distance":
        c.stiffness, c.rest = float(p.stiffness), float(p.rest)
    if k not in LINKS:
        c.dry_friction = float(p.dry_friction)
    if k in LIMITABLE:
        c.limited = bool(p.limited) or k == "distance"
        if c.limited:
            c.lower, c.upper = (0.0 if k == "ball" else float(p.lower)), float(p.upper)
        elif k == "slider":
            c.lower, c.upper = -0.05, 0.05          # model defaults are angles
    if k == "universal":
        c.rest2, c.limited2 = float(p.rest2), bool(p.limited2)
        if c.limited2:
            c.lower2, c.upper2 = float(p.lower2), float(p.upper2)
    if k in DRIVABLE and p.drive != "off":
        c.drive, c.target, c.drive_gain, c.drive_max = p.drive, float(p.target), float(p.drive_gain), float(p.drive_max)
        c.target2 = float(p.target2) if k == "universal" else 0.0
    return c


def warnings_for(scene: Scene, body_a: str, body_b: str, p: Proposal, bounds: dict) -> list[str]:
    """Plausible but suspicious choices. `bounds`: body id -> world (min, max)."""
    out = []
    a, b = scene.bodies[body_a], scene.bodies[body_b]
    if a.motion == b.motion == "static":
        out.append("Both bodies are static, so this joint has no effect.")
    if any(c.enabled for c in scene.constraints_of(body_a) if body_b in (c.body_a, c.body_b)):
        out.append("These bodies are already joined. A second joint may over-constrain them.")
    for point, ids, label in ((p.anchor_a, (body_a,) if p.type in LINKS else (body_a, body_b), "Anchor A"),
                              (p.anchor_b, (body_b,) if p.type in LINKS else (), "Anchor B")):
        for i in ids:
            low, high = bounds[i]
            away = np.linalg.norm(np.maximum(0, np.maximum(low - point, point - high)))
            if away > 0.5 * np.linalg.norm(high - low):
                out.append(f"{label} is {away * 1000:.0f} mm outside {scene.bodies[i].name}.")
    if p.type in LINKS:
        length = np.linalg.norm(p.anchor_b - p.anchor_a)
        if length < 1e-6:
            out.append("Both anchors are at the same point.")
        if p.type == "distance" and not p.lower - 1e-6 <= length <= p.upper + 1e-6:
            out.append("The current length is outside the allowed range, so the bodies will be pulled when simulation starts.")
    elif p.type in ("hinge", "slider", "universal") and (
            (p.limited and not p.lower - 1e-9 <= 0 <= p.upper + 1e-9)
            or (p.type == "universal" and p.limited2 and not p.lower2 - 1e-9 <= 0 <= p.upper2 + 1e-9)):
        out.append("The current pose is outside the limits, so the bodies will be pushed when simulation starts.")
    if p.type == "universal" and (not p.limited2 or max(-p.lower2, p.upper2) > math.radians(85)):
        out.append("A universal joint becomes unstable near 90 degrees on axis 2. Consider limiting it.")
    if p.drive != "off" and p.type in DRIVABLE and min(p.drive_gain, p.drive_max) == 0:
        out.append("The drive has zero gain or force, so it will not move.")
    return out


def physics_check(scene: Scene, constraint: Constraint, engine=None) -> list[str]:
    """Try the constraint on a copy of the scene. Returns warnings; raises ValueError if it cannot work."""
    if engine is None:
        from ..physics.engine import PhysicsEngine
        engine = PhysicsEngine()
    trial = scene.snapshot()
    trial.constraints.pop(constraint.id, None)
    try:
        engine.load(trial)
        known = set(engine.warnings)
        trial = trial.snapshot()
        trial.constraints[constraint.id] = constraint
        trial.validate()
        engine.load(trial)
        fresh = [w for w in engine.warnings if w not in known]
        engine.step(0.05)
        poses, state = engine.poses(), engine.constraint_state(constraint.id)
    except Exception as e:
        raise ValueError(f"The physics engine rejected this joint: {e}") from e
    if not all(np.all(np.isfinite(x)) for pose in poses.values() for x in pose):
        raise ValueError("The simulation becomes unstable with this joint")
    if state.error is not None and state.error > 0.005:
        fresh.append(f"The joint is pulled {state.error * 1000:.1f} mm apart in a short test.")
    for i in (constraint.body_a, constraint.body_b):
        if i in poses:
            moved = np.linalg.norm(vec(poses[i][0]) - vec(trial.bodies[i].position))
            if moved > 0.05:                        # free fall covers about 12 mm in this time
                fresh.append(f"{trial.bodies[i].name} jumps {moved * 1000:.0f} mm in a short test.")
    return fresh
