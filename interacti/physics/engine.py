"""Rigid multi-body simulation of a Scene with MuJoCo.

How a constraint graph becomes a MuJoCo model
---------------------------------------------
* A spanning forest of the graph is built. Its edges become native joints, so they cannot drift.
* Every other (loop closing) joint is made exact by *splitting* a body: a massive but shapeless twin of the child
  body hangs on the native joint and is welded to the original. The twin takes over part of the mass, so totals are
  unchanged, and limits, springs, drives and couplings work the same on tree and loop constraints.
* A joint coordinate always equals the model's A->B value. If the tree runs B->A only the axes are negated.
* Collision shapes are convex stand-ins. `mesh_guard` compares the visible triangles after each step and stops what they miss.
* Springs, dampers and drives are solver rows whose regularisation is rewritten every step to be an implicit
  spring-damper (`_soften`). That is stable for any stiffness/inertia and gives drives a hard force ceiling.
"""
from __future__ import annotations

import logging
import math
import time as _time
from dataclasses import dataclass, field

import mujoco as mj
import numpy as np

from ..geometry import body_bounds
from ..mathx import (compose, mat_to_quat, quat_conj, quat_mul, quat_normalize, quat_rotate, quat_to_mat, relative)
from ..model import Constraint, Scene
from .mesh_guard import MeshGuard
from .shapes import MAX_HULL_VERTICES, ShapeCache

log = logging.getLogger(__name__)
# Without a handler MuJoCo appends warnings to MUJOCO_LOG.TXT in the working directory. Those raised while stepping also
# reach `PhysicsEngine.warnings` through `_diagnose`.
mj.set_mju_user_warning(lambda text: log.warning("MuJoCo: %s", text))

JOINTED = ("hinge", "slider", "ball", "universal")
LINKS = ("spring", "distance")
IDENTITY = np.array([1.0, 0, 0, 0])
MAX_SPEED = 1e5             # any generalised velocity above this counts as a blow-up
SNAPSHOT_STEPS = 25
DRIVE_TIME = 0.04           # s, fastest response of a position drive
IMPACT_SPEED = 0.05         # m/s, slower approaches are treated as resting contact
SEPARATION_SPEED = 0.5      # m/s, fastest push-out of bodies that start overlapping
DRAG_TIME = 0.03            # s, time in which the grabbed point closes 63 % of its distance to the mouse
DRAG_ACCELERATION = 300.0   # m/s^2, force ceiling per effective mass
DRAG_SOFTNESS = 0.05        # of contacts and joint stops while dragging, relative to the usual
YIELD_MARGIN = 0.25         # share of its strength with which a motor resists being dragged, on top of its static load
WEAK_NORMAL = 1e-4          # mobility along / across a contact's normal below which it stops parts but does not rub
BLOCKED_NORMAL = 1e-10      # the same ratio below which it is rounding error: the joints alone carry this direction
GEOM = {"box": mj.mjtGeom.mjGEOM_BOX, "sphere": mj.mjtGeom.mjGEOM_SPHERE, "ellipsoid": mj.mjtGeom.mjGEOM_ELLIPSOID,
        "cylinder": mj.mjtGeom.mjGEOM_CYLINDER, "capsule": mj.mjtGeom.mjGEOM_CAPSULE, "mesh": mj.mjtGeom.mjGEOM_MESH}


@dataclass
class BodyState:
    position: np.ndarray
    rotation: np.ndarray
    linear_velocity: np.ndarray     # of the body origin, world
    angular_velocity: np.ndarray    # world
    speed: float
    kinetic_energy: float


@dataclass
class ConstraintState:
    value: float = 0.0
    value2: float = 0.0
    rate: float = 0.0
    rate2: float = 0.0
    at_limit: bool = False
    force: float | None = None      # reaction force (joints) or tension/compression (spring, distance), N
    error: float = 0.0              # distance by which the constraint is violated, m


@dataclass
class Contact:
    """`normal` is the direction in which body_a is pushed. body_b is None for the ground."""
    position: np.ndarray
    normal: np.ndarray
    force: float
    body_a: str
    body_b: str | None


@dataclass
class _Node:
    """One MuJoCo body: an original, or a loop-closing twin of `body`."""
    name: str
    body: str
    parent: str | None = None       # model body id, None = world
    con: Constraint | None = None
    twin: bool = False
    free: bool = False
    joints: list = field(default_factory=list)      # MuJoCo joint names in kinematic order
    index: int = 0
    qadr: int = 0
    vadr: int = 0


@dataclass
class _Link:
    """Runtime record of an active constraint."""
    con: Constraint
    node: _Node | None = None       # joints and fixed tree edges
    weld: int = -1                  # equality id of a fixed loop edge
    tendons: list = field(default_factory=list)     # per axis
    springs: list = field(default_factory=list)     # equality ids per axis
    dofs: list = field(default_factory=list)        # per axis, scalar joints only
    qpos: list = field(default_factory=list)
    joints: list = field(default_factory=list)      # joint ids per axis


def write_targets(scene: Scene, targets: dict) -> None:
    """Store what `PhysicsEngine.end_drag` returned: {constraint id: (target, target2)}.

    Pose sliders that drive a changed axis move to the value that fits all their channels best. That is display only: a
    slider writes its channels again when the user moves it.
    """
    changed = set()
    for cid, values in targets.items():
        c = scene.constraints.get(cid)
        if c is not None:
            changed |= {(cid, i) for i, (old, new) in enumerate(zip((c.target, c.target2), values)) if old != new}
            c.target, c.target2 = map(float, values)
    for control in scene.controls.values():
        if any((ch["constraint"], int(bool(ch["axis"]))) in changed for ch in control.channels):
            above = below = 0.0
            for ch in control.channels:
                c = scene.constraints.get(ch["constraint"])
                if c is not None:
                    span = ch["at1"] - ch["at0"]
                    above += span * ((c.target2 if ch["axis"] else c.target) - ch["at0"])
                    below += span * span
            if below > 0:
                share = min(max(above / below, 0.0), 1.0)
                control.value = float(control.minimum + share * (control.maximum - control.minimum))


@dataclass
class _Yield:
    """A position motor that gives way to the mouse."""
    axis: int
    tendon: int
    wanted: float           # target in the scene
    start: float            # joint value when grabbed
    target: float           # target in use, pushed along by the joint
    ceiling: float          # N or N.m while yielding


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _ball_angle(q):
    """(angle, axis) of a rotation, angle in 0..pi."""
    n = float(np.linalg.norm(q[1:]))
    axis = q[1:] / n if n > 1e-12 else np.array([0.0, 0, 1])
    return 2 * math.atan2(n, abs(q[0])), axis if q[0] >= 0 else -axis


class PhysicsEngine:
    def __init__(self):
        self.warnings: list[str] = []
        self._cache = ShapeCache()
        self._guard = MeshGuard()
        self._drag = None               # [body id, local point, world target, force cap, speed cap]
        self._pulled = False            # whether the present drag has acted for at least one step
        self._yield: dict = {}          # (constraint id, axis) -> _Yield, only while dragging
        self._drag_force = np.zeros(3)  # applied in the last solve
        self._diagnosed: set[int] = set()       # MuJoCo warning types already reported for this model
        self._remainder = 0.0
        self.m = self.d = None
        self.load(Scene())

    # ------------------------------------------------------------------ public state
    @property
    def time(self) -> float:
        return float(self.d.time)

    @property
    def drag_line(self):
        if self._drag is None:
            return None
        return compose(*self._pose(self._drag[0]), self._drag[1], IDENTITY)[0], self._drag[2].copy()

    def poses(self) -> dict:
        p, q = self.d.xpos[self._ids], self.d.xquat[self._ids]      # fancy indexing copies
        return {b: (p[i], q[i]) for i, b in enumerate(self._index)}

    def body_state(self, body_id: str) -> BodyState:
        p, q = self._pose(body_id)
        v, w = self._twist(body_id)
        mass, com, inertia = self._inertial[body_id]
        r = quat_to_mat(q)
        vc, wl = v + np.cross(w, r @ com), r.T @ w
        return BodyState(p, q, v, w, float(np.linalg.norm(v)), float(0.5 * mass * vc @ vc + 0.5 * wl @ inertia @ wl))

    def constraint_state(self, cid: str) -> ConstraintState:
        link = self._links.get(cid)
        c = link.con if link else self._idle.get(cid)
        if c is None:
            return ConstraintState()
        fa, fb = self._world_frame(c, "a"), self._world_frame(c, "b")
        value, rate = self._measure(c, fa, fb)
        if link and link.qpos:          # joint coordinates count full turns
            value[:len(link.qpos)] = self.d.qpos[link.qpos]
            rate[:len(link.dofs)] = self.d.qvel[link.dofs]
        delta = quat_rotate(quat_conj(fa[1]), fb[0] - fa[0])
        if c.type == "slider":
            error = math.hypot(delta[0], delta[1])
        elif c.type == "spring":
            error = 0.0
        elif c.type == "distance":
            error = max(0.0, value[0] - c.upper, c.lower - value[0])
        else:
            error = float(np.linalg.norm(delta))
        tol = 1e-4 if c.type in ("slider", "distance") else 5e-3
        if c.type == "distance":
            limit = value[0] >= c.upper - tol or value[0] <= c.lower + tol
        elif c.type == "ball":
            limit = c.limited and value[0] >= c.upper - tol
        else:
            limit = c.limited and c.type in ("hinge", "slider", "universal") and not c.lower + tol < value[0] < c.upper - tol
            limit |= c.type == "universal" and c.limited2 and not c.lower2 + tol < value[1] < c.upper2 - tol
        return ConstraintState(float(value[0]), float(value[1]), float(rate[0]), float(rate[1]), bool(limit),
                               self._reactions().get(cid) if link else None, float(error))

    def contacts(self) -> list[Contact]:
        geoms, pos, normal, force = self._contact_data
        owner = self._geom_owner
        return [Contact(pos[i], normal[i], float(force[i]), owner[g2], owner[g1])
                for i, (g1, g2) in enumerate(geoms) if force[i] > 1e-9 and owner[g2] is not None]

    def energy(self) -> tuple[float, float]:
        mj.mj_energyPos(self.m, self.d)
        mj.mj_energyVel(self.m, self.d)
        x = self.d.ten_length[self._spring_tendon] - self._spring_x0
        return float(self.d.energy[1]), float(self.d.energy[0] + 0.5 * np.sum(self._spring_k * x * x))

    # ------------------------------------------------------------------ building
    def load(self, scene: Scene, keep_state: bool = False) -> None:
        old = None
        if keep_state and self.m is not None:
            old = {b: (*self._pose(b), *self._twist(b)) for b in self._index}, self.time, \
                {k: self.d.qpos[v.qpos].copy() for k, v in self._links.items() if v.qpos}
        previous = self.__dict__.copy()
        try:
            self._load(scene, old)
        except Exception:
            if self.m is not None:      # keep the running model intact
                self.__dict__.update(previous)
            raise

    def _load(self, scene: Scene, old) -> None:
        self.warnings = []
        self._diagnosed = set()
        self._structure = self._signature(scene)
        bodies = scene.bodies
        h = min(max(float(scene.world.timestep), 1e-5), 0.02)
        self._h = h
        self._design = {b.id: (np.array(b.position, float), quat_normalize(b.rotation)) for b in bodies.values()}
        dynamic = {b.id for b in bodies.values() if b.motion != "static"}
        active, self._idle = {}, {}
        for c in scene.constraints.values():
            c = Constraint(**vars(c))
            if c.enabled and (c.body_a in dynamic or c.body_b in dynamic):
                active[c.id] = c
            else:
                self._idle[c.id] = c
                if c.enabled:
                    self.warnings.append(f"{c.name}: joins two static bodies, so it has no effect")
        nodes, welds = self._plan(scene, active, dynamic)

        # -- bodies, joints, shapes
        spec = mj.MjSpec()
        self._options(spec, h)
        self._cache.keep(set(scene.assets))
        shapes = {b.id: self._cache.shape(scene, b) for b in bodies.values()}
        self._inertial = {}
        for b in bodies.values():
            self.warnings += shapes[b.id].warnings
            self._inertial[b.id] = b.mass, shapes[b.id].com, shapes[b.id].inertia(b.mass)
        twins: dict[str, int] = {}
        for n in nodes:
            twins[n.body] = twins.get(n.body, 0) + n.twin
        specs = {None: spec.worldbody}
        soft: list = []                 # (tendon name, equality name), in creation order
        for n in nodes:
            pose = self._zero_pose(n) if n.con else self._design[n.body]
            body = specs[n.parent].add_body(name=n.name, pos=pose[0], quat=pose[1])
            if not n.twin:
                specs[n.body] = body
                self._add_geoms(spec, body, scene.bodies[n.body], shapes[n.body], h)
            if n.body in dynamic:
                share = 1.0 if not twins[n.body] else 0.5 / twins[n.body] if n.twin else 0.5
                mass, com, inertia = self._inertial[n.body]
                w, v = np.linalg.eigh(inertia * share)
                v[:, 0] *= np.sign(np.linalg.det(v))
                body.explicitinertial, body.mass, body.ipos = True, mass * share, com
                body.inertia, body.iquat = w, mat_to_quat(v)
            if n.free:
                n.joints = [f"j:{n.name}"]
                body.add_freejoint(name=n.joints[0])
            elif n.con:
                self._add_joints(spec, body, n, soft)

        # -- other constraints
        links = {cid: _Link(c) for cid, c in active.items()}
        for n in nodes:
            if n.con:
                links[n.con.id].node = n
        site = mj.mjtObj.mjOBJ_SITE
        stiff = [2.0 * h, 1.0]
        for cid in [c for c in active if active[c].type in LINKS] + welds:
            c = active[cid]
            for side in "ab":
                specs[getattr(c, f"body_{side}")].add_site(
                    name=f"{side}:{cid}", pos=getattr(c, f"pos_{side}"), quat=quat_normalize(getattr(c, f"rot_{side}")))
            if c.type in LINKS:
                t = spec.add_tendon(name=f"t:{cid}:0", range=[0, 1], limited=c.type == "distance",
                                    solref_limit=stiff, solimp_limit=[0.95, 0.99, 0.001, 0.5, 2])
                t.wrap_site(f"a:{cid}")
                t.wrap_site(f"b:{cid}")
                soft.append((t.name, f"e:{cid}:0"))
            else:
                spec.add_equality(name=f"w:{cid}", type=mj.mjtEq.mjEQ_WELD, objtype=site, name1=f"a:{cid}",
                                  name2=f"b:{cid}", solref=stiff, solimp=[0.98, 0.999, 0.001, 0.5, 2])
        for n in nodes:
            if n.twin:
                spec.add_equality(name=f"w:{n.name}", type=mj.mjtEq.mjEQ_WELD, objtype=mj.mjtObj.mjOBJ_BODY,
                                  name1=f"b:{n.body}", name2=n.name, data=[0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],
                                  solref=stiff, solimp=[0.98, 0.999, 0.001, 0.5, 2])
        for t, e in soft:
            spec.add_equality(name=e, type=mj.mjtEq.mjEQ_TENDON, objtype=mj.mjtObj.mjOBJ_TENDON, name1=t, active=False)
        native, self._penalties = [], []
        for k in scene.couplings.values():
            if not k.enabled:
                continue
            ends = links.get(k.leader), links.get(k.follower)
            if None in ends or k.leader == k.follower or any(e.con.type == "fixed" for e in ends):
                self.warnings.append(f"{k.name}: needs two different, enabled, movable constraints, so it is ignored")
                continue
            axes = self._coupling_axes(k, links)
            if all(e.con.type in ("hinge", "slider", "universal") for e in ends):
                spec.add_equality(name=f"c:{k.id}", type=mj.mjtEq.mjEQ_JOINT, objtype=mj.mjtObj.mjOBJ_JOINT,
                                  name1=f"j:{k.follower}:{axes[1]}", name2=f"j:{k.leader}:{axes[0]}",
                                  solimp=[0.98, 0.999, 0.001, 0.5, 2])
                native.append(k.id)
            else:
                self._penalties.append([k.id, k.leader, k.follower, 0.0, 0.0, 0.0, 0.0])
        self._add_exclusions(spec, scene, active)

        # -- compile and index
        m = spec.compile()
        d = mj.MjData(m)
        self.m, self.d = m, d
        self._stale = True
        self._index = {b: m.body(f"b:{b}").id for b in bodies}
        self._ids = np.array(list(self._index.values()), int)
        by_geom = {i: b for b, i in self._index.items()}
        self._geom_owner = [by_geom.get(int(b)) for b in m.geom_bodyid]
        self._geom_ground = np.array([o is None for o in self._geom_owner], bool)
        for n in nodes:
            n.index = m.body(n.name).id
            j = m.body_jntadr[n.index]
            if j >= 0:
                n.qadr, n.vadr = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        self._nodes, self._links = nodes, links
        rows = {}
        for i, (t, e) in enumerate(soft):
            _, rest = t.split(":", 1)
            cid, axis = rest.rsplit(":", 1)
            link = links[cid]
            rows[m.equality(e).id] = i
            link.tendons.append(m.tendon(t).id)
            link.springs.append(i)
            if link.con.type not in LINKS:
                j = m.joint(f"j:{rest}").id
                link.joints.append(j)
                link.qpos.append(int(m.jnt_qposadr[j]))
                link.dofs.append(int(m.jnt_dofadr[j]))
        n = len(soft)
        self._row_of_eq = np.full(m.neq + 1, -1)
        for eq, i in rows.items():
            self._row_of_eq[eq] = i
        self._spring_eq = np.array(list(rows), int)
        self._spring_tendon = np.array([m.tendon(t).id for t, _ in soft], int)
        self._spring_k, self._spring_c, self._spring_x0 = np.zeros((3, n))
        nt = m.ntendon
        self._drive_k, self._drive_c, self._drive_x0, self._drive_v0 = np.zeros((4, nt))
        self._drive_dof = np.zeros(nt, int)
        for l in links.values():
            if l.node is not None and l.con.type == "ball":
                l.joints = [int(m.body_jntadr[l.node.index])]
            for t, v in zip(l.tendons, l.dofs):
                self._drive_dof[t] = v
            if l.con.type == "fixed" and l.node is None:
                l.weld = m.equality(f"w:{l.con.id}").id
        self._coupling_eq = {k: m.equality(f"c:{k}").id for k in native}
        self._diag = m.M_rowadr + m.M_rownnz - 1
        free = [n for n in nodes if n.free]
        self._free = np.array([range(n.vadr, n.vadr + 6) for n in free], int).reshape(-1, 6)
        self._free_body = np.array([n.index for n in free], int)
        i, j = np.tril_indices(6)
        # Addresses of the 6x6 root block in the sparse inertia matrix; rows of simple bodies hold only the diagonal (-1 = zero)
        row = self._free[:, i]
        full = m.M_rownnz[row] == i + 1
        self._free_inertia = np.where(full, m.M_rowadr[row] + j, np.where(i == j, self._diag[row], -1))
        # A drive also moves whatever follows its joint through couplings.
        self._geared = [(links[k.leader].dofs[a], links[k.follower].dofs[b], k.id) for k in scene.couplings.values()
                        if k.id in native for a, b in [self._coupling_axes(k, links)]]

        # -- parameters and state
        self._guard = MeshGuard(self._guard)        # a new one, so that a failed load leaves the running model intact
        self._guard.load(scene, m, self._index)
        self._apply(scene)
        self._start = self._project(self._design)[0]
        d.qpos[:] = self._start
        mj.mj_kinematics(m, d)
        self._check_alignment(scene)
        self._remainder = 0.0
        if old:
            state, when, values = old
            poses = {b: state[b][:2] if b in state else p for b, p in self._design.items()}
            twists = {b: s[2:] for b, s in state.items()}
            self._begin(*self._project(poses, twists, values), when)
        else:
            self._begin(self._start, np.zeros(m.nv), 0.0)
        if self._drag is not None:
            if old and self._drag[0] in dynamic:
                self._tune_drag()
            else:
                self._cancel_drag()

    @staticmethod
    def _coupling_axes(k, links):
        return [int(bool(axis)) if links[c].con.type == "universal" else 0
                for c, axis in ((k.leader, k.leader_axis), (k.follower, k.follower_axis))]

    @staticmethod
    def _options(spec, h: float) -> None:
        o = spec.option
        o.timestep = h
        o.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        o.cone = mj.mjtCone.mjCONE_ELLIPTIC
        o.impratio = 10
        o.fricmix = mj.mjtFricMix.mjFRICMIX_GEOMETRIC
        o.tolerance = 1e-12
        o.iterations = 60
        flags = mj.mjtDisableBit
        # Collision filtering is explicit here; islands and autoreset would bypass our row edits and recovery.
        o.disableflags = int(flags.mjDSBL_FILTERPARENT | flags.mjDSBL_ISLAND | flags.mjDSBL_AUTORESET)
        o.enableflags = int(mj.mjtEnableBit.mjENBL_DIAGEXACT)
        spec.compiler.degree = False
        spec.compiler.inertiafromgeom = mj.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
        spec.compiler.fusestatic = False

    def _plan(self, scene: Scene, active: dict, dynamic: set):
        """Choose the spanning forest. Returns MuJoCo bodies in parent-first order and the fixed loop constraints."""
        coupled = {i for k in scene.couplings.values() if k.enabled for i in (k.leader, k.follower)}

        def priority(c: Constraint):
            loaded = c.limited or c.limited2 or c.drive != "off" or c.stiffness > 0 or c.dry_friction > 0 or c.id in coupled
            return c.type != "fixed", not loaded, c.type == "ball"

        group = {b: b for b in dynamic}

        def find(b):
            if b not in dynamic:
                return None
            while group[b] is not None and group[b] != b:
                b = group[b]
            return group[b]

        near: dict = {}
        loops = []
        for c in sorted((c for c in active.values() if c.type not in LINKS), key=priority):
            ra, rb = find(c.body_a), find(c.body_b)
            if ra == rb:
                loops.append(c)
                continue
            if ra is None:
                group[rb] = None
            else:
                group[ra] = rb
            near.setdefault(c.body_a, []).append((c.body_b, c))
            near.setdefault(c.body_b, []).append((c.body_a, c))

        static = [b for b in scene.bodies if b not in dynamic]
        nodes = [_Node(f"b:{b}", b) for b in static]
        seen = set(static) | {None}
        heavy = sorted(dynamic, key=lambda b: (-scene.bodies[b].mass, b))
        for root in [None, *static, *heavy]:
            if root not in seen:
                nodes.append(_Node(f"b:{root}", root, free=True))
                seen.add(root)
            elif root in dynamic:
                continue
            queue = [root]
            for parent in queue:
                for child, c in near.get(parent, ()):
                    if child not in seen:
                        seen.add(child)
                        nodes.append(_Node(f"b:{child}", child, parent, c))
                        queue.append(child)
        welds = []
        for c in loops:
            if c.type == "fixed":
                welds.append(c.id)
                continue
            ends = [c.body_b, c.body_a]
            ends.sort(key=lambda b: -scene.bodies[b].mass if b in dynamic else 1)
            nodes.append(_Node(f"x:{c.id}", ends[0], ends[1], c, twin=True))
        return nodes, welds

    @staticmethod
    def _frames(n: _Node):
        """(parent frame, child frame, +1 when the tree runs A->B)."""
        c = n.con
        a, b = (np.array(c.pos_a, float), quat_normalize(c.rot_a)), (np.array(c.pos_b, float), quat_normalize(c.rot_b))
        return (a, b, 1) if n.body == c.body_b else (b, a, -1)

    def _zero_pose(self, n: _Node):
        parent, child, _ = self._frames(n)
        return compose(*parent, *relative(*child, np.zeros(3), IDENTITY))

    def _add_joints(self, spec, body, n: _Node, soft: list) -> None:
        c, h = n.con, self._h
        if c.type == "fixed":
            return
        _, (anchor, rot), sign = self._frames(n)
        z, y = sign * quat_rotate(rot, [0, 0, 1]), sign * quat_rotate(rot, [0, 1, 0])
        common = dict(pos=anchor, solref_limit=[2.5 * h, 1.0], solimp_limit=[0.95, 0.99, 0.001, 0.5, 2],
                      solref_friction=[2.0 * h, 1.0], solimp_friction=[0.98, 0.99, 0.001, 0.5, 2], range=[0, 1])
        if c.type == "ball":
            n.joints = [f"j:{c.id}:0"]
            body.add_joint(name=n.joints[0], type=mj.mjtJoint.mjJNT_BALL, limited=True, **common)
            return
        kind = mj.mjtJoint.mjJNT_SLIDE if c.type == "slider" else mj.mjtJoint.mjJNT_HINGE
        axes = [(0, z), (1, y)] if c.type == "universal" else [(0, z)]
        for i, axis in axes[::sign]:        # a universal seen from B turns about Y first
            name = f"j:{c.id}:{i}"
            n.joints.append(name)
            body.add_joint(name=name, type=kind, axis=axis, limited=True, **common)
        for i, _ in axes:
            t = spec.add_tendon(name=f"t:{c.id}:{i}")
            t.wrap_joint(f"j:{c.id}:{i}", 1.0)
            soft.append((t.name, f"e:{c.id}:{i}"))

    @staticmethod
    def _add_geoms(spec, body, b, shape, h: float) -> None:
        for i, (kind, data) in enumerate(shape.geoms):
            opts = {}
            if kind == "mesh":
                name = f"m:{b.id}:{i}"
                spec.add_mesh(name=name, uservert=np.asarray(data, float).ravel(), maxhullvert=MAX_HULL_VERTICES,
                              inertia=mj.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
                opts["meshname"] = name
            else:
                opts["size"] = [*data, 0, 0][:3]
            body.add_geom(type=GEOM[kind], contype=int(b.collides), conaffinity=int(b.collides), condim=4,
                          solref=[max(2.5 * h, 0.004), 1.0], solimp=[0.95, 0.99, 0.0005, 0.5, 2], **opts)

    def _add_exclusions(self, spec, scene: Scene, active: dict) -> None:
        if scene.world.ground:
            h = self._h
            spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], condim=4,
                                    solref=[max(2.5 * h, 0.004), 1.0], solimp=[0.95, 0.99, 0.0005, 0.5, 2])
        pairs = {frozenset(p) for p in scene.exclusions}
        sunk = set()
        for c in active.values():
            if c.collide_connected:
                continue
            if None not in (c.body_a, c.body_b):
                pairs.add(frozenset((c.body_a, c.body_b)))
            elif scene.world.ground:
                # Something mounted through the floor must not fight it; anything else can still land on it.
                b = scene.bodies[c.body_a or c.body_b]
                if b.id not in sunk and body_bounds(scene, b)[0][2] < -1e-3:
                    sunk.add(b.id)
        for p in pairs:
            if len(p) == 2 and all(b in scene.bodies for b in p):
                a, b = p
                spec.add_exclude(bodyname1=f"b:{a}", bodyname2=f"b:{b}")
        for b in sunk:
            spec.add_exclude(bodyname1="world", bodyname2=f"b:{b}")

    @staticmethod
    def _signature(scene: Scene):
        """Everything that needs a recompile when it changes."""
        w = scene.world
        return (
            w.timestep, w.ground,
            [(b.id, b.shape, tuple(b.size.items()), id(scene.assets.get(b.asset)), tuple(b.position), tuple(b.rotation),
              tuple(b.scale), b.motion, b.mass, b.collides) for b in scene.bodies.values()],
            [(c.id, c.type, c.enabled, c.body_a, c.body_b, tuple(c.pos_a), tuple(c.rot_a), tuple(c.pos_b), tuple(c.rot_b),
              c.collide_connected) for c in scene.constraints.values()],
            [(k.id, k.enabled, k.leader, k.follower, k.leader_axis, k.follower_axis) for k in scene.couplings.values()],
            [tuple(p) for p in scene.exclusions])

    # ------------------------------------------------------------------ parameters
    def update_parameters(self, scene: Scene) -> bool:
        if self._signature(scene) != self._structure:
            return False
        self._apply(scene)
        return True

    def set_limits(self, cid: str, lower: float, upper: float, second: bool = False,
                   limited: bool | None = None) -> bool:
        """Apply changed joint limits to the compiled model without rebuilding it or moving time."""
        link = self._links.get(cid)
        if link is None:
            idle = self._idle.get(cid)
            if idle is None:
                return False
            n = "2" if second else ""
            setattr(idle, "lower" + n, float(lower))
            setattr(idle, "upper" + n, float(upper))
            if limited is not None:
                setattr(idle, "limited" + n, bool(limited))
            return True
        c, m = link.con, self.m
        n = "2" if second else ""
        setattr(c, "lower" + n, float(lower))
        setattr(c, "upper" + n, float(upper))
        if limited is not None:
            setattr(c, "limited" + n, bool(limited))
        if c.type == "distance":
            if not second and link.tendons:
                m.tendon_range[link.tendons[0]] = max(c.lower, 0.0) or -1.0, max(c.upper, 0.0)
        elif c.type == "ball":
            if link.joints:
                j = link.joints[0]
                m.jnt_limited[j] = bool(c.limited)
                m.jnt_range[j] = 0.0, max(c.upper, 1e-3)
        elif c.type != "fixed":
            axis = 1 if second and c.type == "universal" else 0
            if axis < len(link.joints):
                j = link.joints[axis]
                on = c.limited2 if axis else c.limited
                lo, hi = ((c.lower2, c.upper2) if axis else (c.lower, c.upper))
                m.jnt_limited[j] = bool(on)
                m.jnt_range[j] = lo, hi
        self._stale = True
        return True

    def _apply(self, scene: Scene) -> None:
        m, d, w = self.m, self.d, scene.world
        # A solver switch rather than a rebuild: motion, shapes and individual exclusions are untouched.
        if getattr(scene, "collisions_enabled", True):
            m.opt.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_CONTACT)
            self._guard.set_enabled(True)
        else:
            m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
            self._guard.set_enabled(False)
            self._contact_data = np.zeros((0, 2), int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        g = np.array(w.gravity_direction, float)
        n = np.linalg.norm(g)
        m.opt.gravity[:] = g / n * w.gravity if w.gravity_enabled and n > 1e-12 else 0.0
        bodies = scene.bodies
        ground = scene.world.ground_friction
        for i, o in enumerate(self._geom_owner):
            mu = max(bodies[o].friction if o else ground, 1e-5)
            m.geom_friction[i] = mu, mu * 0.05 * min(m.geom_rbound[i] or 0.1, 0.1), 1e-5
        self._bounce = np.array([bodies[o].restitution if o else 0.0 for o in self._geom_owner]).clip(0, 1)
        self._damped = np.array([[self._index[b.id], b.linear_damping, b.angular_damping] for b in bodies.values()
                                 if b.motion != "static" and (b.linear_damping > 0 or b.angular_damping > 0)]).reshape(-1, 3)
        for cid, link in self._links.items():
            c = scene.constraints[cid]
            link.con = Constraint(**vars(c))
            limits = (c.limited, c.lower, c.upper), (c.limited2, c.lower2, c.upper2)
            if c.type == "distance":
                m.tendon_range[link.tendons[0]] = max(c.lower, 0.0) or -1.0, max(c.upper, 0.0)
            elif c.type == "ball":
                j = link.joints[0]
                m.jnt_limited[j] = c.limited
                m.jnt_range[j] = 0.0, max(c.upper, 1e-3)
                m.jnt_stiffness[j] = max(c.stiffness, 0.0)
                dofs = slice(link.node.vadr, link.node.vadr + 3)
                m.dof_damping[dofs] = max(c.damping, 0.0)
                m.dof_frictionloss[dofs] = max(c.dry_friction, 0.0)
            elif c.type != "fixed":
                for axis, (j, t) in enumerate(zip(link.joints, link.tendons)):
                    m.jnt_limited[j], m.jnt_range[j] = limits[axis][0], limits[axis][1:]
                    m.dof_frictionloss[link.dofs[axis]] = max(c.dry_friction, 0.0)
                    position, on = c.drive == "position", c.drive != "off"
                    target = c.target2 if axis else c.target
                    m.tendon_frictionloss[t] = max(c.drive_max, 0.0) if on and c.drive_gain > 0 else 0.0
                    self._drive_k[t] = c.drive_gain if position else 0.0
                    self._drive_c[t] = 0.0 if position else c.drive_gain
                    self._drive_x0[t], self._drive_v0[t] = (target, 0.0) if position else (0.0, target)
            for axis, i in enumerate(link.springs):
                self._spring_k[i], self._spring_c[i] = max(c.stiffness, 0.0), max(c.damping, 0.0)
                self._spring_x0[i] = c.rest2 if axis else c.rest
        on = (self._spring_k > 0) | (self._spring_c > 0)
        m.eq_active0[self._spring_eq] = on
        d.eq_active[self._spring_eq] = on
        for k, e in self._coupling_eq.items():
            c = scene.couplings[k]
            m.eq_data[e, :5] = c.offset, c.ratio, 0, 0, 0
            m.eq_solref[e] = max(c.softness, 2 * self._h), 1.0
        for p in self._penalties:
            c = scene.couplings[p[0]]
            p[3:6] = c.ratio, c.offset, max(c.softness, 2 * self._h)
        kept = {}
        for (cid, axis), y in self._yield.items():      # a drag goes on across edits
            c = scene.constraints.get(cid)
            if cid in self._links and c.drive == "position" and c.drive_gain > 0 and y.wanted == (c.target2 if axis else c.target):
                kept[cid, axis] = y
                y.tendon = self._links[cid].tendons[axis]
                y.ceiling = min(y.ceiling, max(c.drive_max, 0.0))
                self._drive_x0[y.tendon], m.tendon_frictionloss[y.tendon] = y.target, y.ceiling
        self._yield = kept
        self._stale = True

    # ------------------------------------------------------------------ poses <-> coordinates
    def _pose(self, b):
        if b is None:
            return np.zeros(3), IDENTITY
        i = self._index[b]
        return self.d.xpos[i].copy(), self.d.xquat[i].copy()

    def _twist(self, b):
        """World velocity of the body origin and angular velocity."""
        if b is None:
            return np.zeros(3), np.zeros(3)
        self._refresh()
        r = np.zeros(6)
        mj.mj_objectVelocity(self.m, self.d, mj.mjtObj.mjOBJ_XBODY, self._index[b], r, 0)
        return r[3:], r[:3]

    def _world_frame(self, c: Constraint, side: str):
        return compose(*self._pose(getattr(c, f"body_{side}")), getattr(c, f"pos_{side}"),
                       quat_normalize(getattr(c, f"rot_{side}")))

    def _measure(self, c: Constraint, fa, fb, twist=None):
        """Coordinates and rates of any constraint from world frames."""
        if twist is None:
            twist = self._twist
        value, rate = np.zeros(2), np.zeros(2)
        if c.type == "fixed":
            return value, rate
        va, wa = twist(c.body_a)
        vb, wb = twist(c.body_b)
        pa = self._pose(c.body_a)[0] if twist == self._twist else twist.origin(c.body_a)
        pb = self._pose(c.body_b)[0] if twist == self._twist else twist.origin(c.body_b)
        w = wb - wa
        z = quat_rotate(fa[1], [0, 0, 1])
        gap = fb[0] - fa[0]
        q = quat_mul(quat_conj(fa[1]), fb[1])
        if c.type == "hinge":
            value[0] = _wrap(2 * math.atan2(q[3], q[0]))
            rate[0] = w @ z
        elif c.type == "slider":
            value[0] = gap @ z
            rate[0] = (vb + np.cross(wb, fb[0] - pb) - va - np.cross(wa, fb[0] - pa)) @ z
        elif c.type == "ball":
            value[0], axis = _ball_angle(q)
            rate[0] = quat_rotate(fa[1], axis) @ w
        elif c.type == "universal":
            r = quat_to_mat(q)
            value[:] = math.atan2(-r[0, 1], r[1, 1]), math.atan2(-r[2, 0], r[2, 2])
            y = quat_rotate(fb[1], [0, 1, 0])
            rate[:] = np.linalg.lstsq(np.column_stack([z, y]), w, rcond=None)[0]
        else:
            value[0] = np.linalg.norm(gap)
            if value[0] > 1e-12:
                rate[0] = (vb + np.cross(wb, fb[0] - pb) - va - np.cross(wa, fa[0] - pa)) @ gap / value[0]
        return value, rate

    def _project(self, poses: dict, twists: dict | None = None, values: dict | None = None):
        """Joint coordinates (qpos, qvel) that best reproduce world poses and twists {id: (v, w)}."""
        m = self.m
        qpos, qvel = np.zeros(m.nq), np.zeros(m.nv)
        zero = np.zeros(3), np.zeros(3)
        world = np.zeros(3), IDENTITY

        def twist(b):
            return (twists or {}).get(b, zero)
        twist.origin = lambda b: poses.get(b, world)[0]
        for n in self._nodes:
            p, q = poses[n.body]
            v, w = twist(n.body)
            if n.free:
                qpos[n.qadr:n.qadr + 3], qpos[n.qadr + 3:n.qadr + 7] = p, q
                qvel[n.vadr:n.vadr + 3], qvel[n.vadr + 3:n.vadr + 6] = v, quat_rotate(quat_conj(q), w)
                continue
            c = n.con
            if c is None or c.type == "fixed":
                continue
            if c.type == "ball":
                _, q0 = self._zero_pose(n)
                parent = poses.get(n.parent, world)[1]
                qpos[n.qadr:n.qadr + 4] = quat_normalize(quat_mul(quat_conj(quat_mul(parent, q0)), q))
                qvel[n.vadr:n.vadr + 3] = quat_rotate(quat_conj(q), w - twist(n.parent)[1])
                continue
            fa, fb = (compose(*poses.get(getattr(c, f"body_{s}"), world), getattr(c, f"pos_{s}"),
                              quat_normalize(getattr(c, f"rot_{s}"))) for s in "ab")
            value, rate = self._measure(c, fa, fb, twist)
            link = self._links[c.id]
            known = (values or {}).get(c.id)
            for axis, (qa, va) in enumerate(zip(link.qpos, link.dofs)):
                x = value[axis]
                if c.type != "slider":
                    lo, hi = (c.lower2, c.upper2) if axis else (c.lower, c.upper)
                    if known is not None and len(known) > axis:
                        x += 2 * math.pi * round((known[axis] - x) / (2 * math.pi))
                    elif (c.limited2 if axis else c.limited) and not lo - 1e-6 <= x <= hi + 1e-6:
                        x += 2 * math.pi * round(((lo + hi) / 2 - x) / (2 * math.pi))
                qpos[qa], qvel[va] = x, rate[axis]
        return qpos, qvel

    def _check_alignment(self, scene: Scene) -> None:
        for n in self._nodes:
            p, q = self._design[n.body]
            gap = float(np.linalg.norm(self.d.xpos[n.index] - p))
            turn = _ball_angle(quat_mul(quat_conj(q), self.d.xquat[n.index]))[0]
            if n.con and (gap > 1e-3 or turn > 0.02):
                self.warnings.append(f"{n.con.name}: its two sides do not line up; {scene.bodies[n.body].name} "
                                     f"is moved by {gap * 1000:.1f} mm / {math.degrees(turn):.1f}° to fit")
        for link in self._links.values():
            c = link.con
            for axis, qa in enumerate(link.qpos):
                on, lo, hi = (c.limited2, c.lower2, c.upper2) if axis else (c.limited, c.lower, c.upper)
                if on and not lo - 1e-3 <= self.d.qpos[qa] <= hi + 1e-3:
                    self.warnings.append(f"{c.name}: starts outside its limits and will move into range")
                    break

    # ------------------------------------------------------------------ stepping
    def _begin(self, qpos, qvel, when: float) -> None:
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:], self.d.qvel[:], self.d.time = qpos, qvel, when
        self._good = [(self.d.qpos.copy(), when)] * 2
        self._count = 0
        for p in self._penalties:
            p[6] = 0.0
        self._drag_force = np.zeros(3)
        self._guard.reset()
        self._stale = True
        self._refresh()
        self._guard.prepare(self.d)
        self._solve()
        self._diagnose()
        self._capture()
        self._stale = True

    def reset(self) -> None:
        self._remainder = 0.0
        self._cancel_drag()
        self._begin(self._start, np.zeros(self.m.nv), 0.0)

    def step(self, seconds: float) -> None:
        """Advance by whole timesteps. Work that cannot be done in real time is dropped, not queued."""
        self._remainder += max(float(seconds), 0.0)
        n = int(self._remainder / self._h + 1e-9)
        self._remainder = max(self._remainder - n * self._h, 0.0)
        deadline = _time.perf_counter() + max(0.05, seconds)
        for i in range(n):
            last = i == n - 1 or _time.perf_counter() > deadline
            self._advance(last)
            if last:
                break

    def step_once(self) -> None:
        self._advance(True)

    def _refresh(self) -> None:
        """Recompute everything that depends on position and velocity only."""
        if self._stale:
            mj.mj_fwdPosition(self.m, self.d)
            self._guard.inject(self.d)
            mj.mj_fwdVelocity(self.m, self.d)
            self._stale = False

    def _solve(self) -> None:
        m, d = self.m, self.d
        self._give_way()
        self._soften()
        self._apply_forces()
        rest = d.xfrc_applied.copy() if self._drag is not None else None
        for repeat in range(4):
            if rest is not None:
                d.xfrc_applied[:] = rest
                if not self._pull(repeat):
                    break
            mj.mj_fwdActuation(m, d)
            mj.mj_fwdAcceleration(m, d)
            mj.mj_fwdConstraint(m, d)
            if rest is None:
                break

    def _advance(self, capture: bool) -> None:
        m, d = self.m, self.d
        if not m.nv:
            d.time += self._h
            return
        try:
            self._refresh()
            self._solve()
            ok = bool(np.isfinite(d.qacc).all())
            if ok:
                if capture:
                    self._capture()
                goal = self._momentum(advance=True) if len(self._free) else None
                before = d.qpos.copy() if self._guard.watching else None
                mj.mj_implicit(m, d)
                self._stale = True
                ok = bool(np.isfinite(d.qpos).all() and np.abs(d.qvel).max() < MAX_SPEED)
                if ok:
                    self._refresh()
                    if goal:
                        self._restore_momentum(*goal)
                    if before is not None and self._guard.advance(d, before, self._rigid_rows):
                        self._stale = True
                        self._refresh()
        except (mj.FatalError, FloatingPointError, np.linalg.LinAlgError) as e:
            log.warning("Physics step failed at t = %.4f s: %s", d.time, e)
            ok = False
        if not ok:
            self._recover()
            return
        self._diagnose()
        self._count += 1
        if self._count % SNAPSHOT_STEPS == 0:
            self._good = [self._good[1], (d.qpos.copy(), d.time)]

    def _diagnose(self) -> None:
        """Pass on what MuJoCo complained about, once per kind and model."""
        if self._guard.problem and self._guard.problem not in self.warnings:
            self.warnings.append(self._guard.problem)
        number = self.d.warning.number
        if number.any():
            for i in np.flatnonzero(number):
                if int(i) not in self._diagnosed:
                    self._diagnosed.add(int(i))
                    self.warnings.append(f"Physics solver: {mj.mju_warningText(int(i), int(self.d.warning.lastinfo[i]))}")

    def _momentum(self, advance: bool = False):
        """Linear momentum and angular momentum about its centre of mass, for every floating assembly.

        With advance=True, as they must be one step later given the external forces just computed.
        The momentum M v and force of a free joint are those of the whole assembly, taken about the root's origin.
        """
        m, d, rows, body = self.m, self.d, self._free, self._free_body
        mv = np.zeros(m.nv)
        mj.mj_mulM(m, d, mv, d.qvel)
        p, l = mv[rows[:, :3]], mv[rows[:, 3:]]
        weight = 0.0
        if advance:
            f = d.qfrc_smooth + d.qfrc_bias + d.qfrc_constraint
            p, l = p + self._h * f[rows[:, :3]], l + self._h * f[rows[:, 3:]]
            weight = self._h * m.body_subtreemass[body, None] * m.opt.gravity
        r = d.xmat[body].reshape(-1, 3, 3)
        l = np.einsum("nij,nj->ni", r, l) + np.cross(d.xpos[body] - d.subtree_com[body], p)
        return p + weight, l

    def _restore_momentum(self, p, l) -> None:
        """Joint-space integration conserves momentum only to first order in the timestep; correct the root velocities."""
        m, d, rows, body = self.m, self.d, self._free, self._free_body
        p0, l0 = self._momentum()
        dp = p - p0
        dl = l - l0 - np.cross(d.xpos[body] - d.subtree_com[body], dp)
        r = d.xmat[body].reshape(-1, 3, 3)
        rhs = np.concatenate([dp, np.einsum("nji,nj->ni", r, dl)], axis=1)
        inertia = np.zeros((len(rows), 6, 6))
        i, j = np.tril_indices(6)
        inertia[:, i, j] = inertia[:, j, i] = np.append(d.M, 0.0)[self._free_inertia]
        d.qvel[rows] += np.linalg.solve(inertia, rhs[..., None])[..., 0]
        mj.mj_fwdVelocity(m, d)

    def _recover(self) -> None:
        when = self.d.time if math.isfinite(self.d.time) else self._good[0][1]
        qpos, good_time = self._good[0]
        text = "The simulation became unstable and was restored to its last good state at rest. " \
               "Try a smaller timestep, softer forces or less extreme masses."
        if text not in self.warnings:
            self.warnings.append(text)
        self._cancel_drag()
        for p in self._penalties:
            p[6] = 0.0
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:], self.d.time = qpos, max(when, good_time)
        self._contact_data = np.zeros((0, 2), int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        self._reaction_cache = {}
        self._guard.reset()
        self._stale = True
        self._refresh()

    def _rigid_rows(self) -> np.ndarray:
        """Jacobian of the welds and couplings, without the springs that `_soften` makes of other equality rows."""
        d, ne = self.d, self.d.ne
        rows = np.flatnonzero(self._row_of_eq[d.efc_id[:ne]] < 0) if ne else ()
        if not len(rows):
            return np.zeros((0, self.m.nv))
        return self._rows_of_jacobian(rows)

    def _rows_of_jacobian(self, rows) -> np.ndarray:
        m, d = self.m, self.d
        if not mj.mj_isSparse(m):
            return d.efc_J.reshape(-1, m.nv)[rows]
        j = np.zeros((len(rows), m.nv))
        for k, row in enumerate(rows):
            a = slice(d.efc_J_rowadr[row], d.efc_J_rowadr[row] + d.efc_J_rownnz[row])
            j[k, d.efc_J_colind[a]] = d.efc_J[a]
        return j

    def _soften(self) -> None:
        """Turn solver rows into implicit spring-dampers and give impacts the wanted rebound.

        A row obeys f = (aref - a) / R. The implicit force f = -k (x - x0 + s h v') - c (v' - v0) with v' = v + h a has
        exactly that form with 1/R = h (k s h + c). s = 0 is symplectic (no artificial loss), s = 1 fully implicit.
        """
        m, d, h = self.m, self.d, self._h
        ne, nf = d.ne, d.nf
        if ne:
            i = self._row_of_eq[d.efc_id[:ne]]
            r = np.flatnonzero(i >= 0)
            if len(r):
                i = i[r]
                t, k, c = self._spring_tendon[i], self._spring_k[i], self._spring_c[i]
                s = np.clip(np.sqrt(k * d.efc_diagA[r]) * h - 0.2, 1e-3, 1.0)
                b = np.maximum(k * s * h + c, 1e-9)
                self._write(r, h * b, -(k * (d.ten_length[t] - self._spring_x0[i]) + b * d.ten_velocity[t]))
        if nf:
            r = ne + np.flatnonzero(d.efc_type[ne:ne + nf] == mj.mjtConstraint.mjCNSTR_FRICTION_TENDON)
            if len(r):
                t = d.efc_id[r]
                k, v0 = self._drive_k[t], self._drive_v0[t]
                inertia = d.M[self._diag]
                for leader, follower, coupling in reversed(self._geared):
                    inertia[leader] += m.eq_data[self._coupling_eq[coupling], 1] ** 2 * inertia[follower]
                inertia = inertia[self._drive_dof[t]]
                c = np.where(k > 0, np.maximum(2 * np.sqrt(k * inertia), DRIVE_TIME * k), self._drive_c[t])
                b = np.maximum(k * h + c, 1e-9)
                self._write(r, h * b, -(k * (d.ten_length[t] - self._drive_x0[t]) + b * d.ten_velocity[t] - c * v0))
        if self._drag is not None and d.nl:         # joint stops: arrive exactly, and give way as little as contacts do
            r = ne + nf + np.flatnonzero(d.efc_type[ne + nf:ne + nf + d.nl] == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
            gap, v, imp = d.efc_pos[r], d.efc_vel[r], d.efc_KBIP[r, 2]
            d.efc_aref[r] = np.where(gap > 0, -(gap / h + v) / (imp * h),
                                     -d.efc_KBIP[r, 1] * v - d.efc_KBIP[r, 0] * imp * gap)
            d.efc_R[r] *= DRAG_SOFTNESS
            d.efc_D[r] /= DRAG_SOFTNESS
        if d.ncon:
            r = d.contact.efc_address
            ok = r >= 0
            r, geom = r[ok], d.contact.geom[ok]
            v, aref, imp = d.efc_vel[r], d.efc_aref[r], d.efc_KBIP[r, 2]
            e = self._bounce[geom].max(axis=1)
            aref = np.minimum(aref, np.maximum(SEPARATION_SPEED - v, 0) / h)
            rebound = -(1 + e) * v / (imp * h)
            hit = v < -IMPACT_SPEED
            ahead = d.contact.includemargin[ok] > 0
            if ahead.any():         # only while dragging, see `_look_ahead`
                gap = d.contact.dist[ok]
                # Harder than usual, or pressing on a surface would store a depth that pushes the part away on release.
                rows = (r[ahead, None] + np.arange(4)).ravel()
                d.efc_R[rows] *= DRAG_SOFTNESS
                d.efc_D[rows] /= DRAG_SOFTNESS
                push = -d.efc_KBIP[r, 1] * v - d.efc_KBIP[r, 0] * imp * np.minimum(gap, 0)
                aref = np.where(ahead, np.minimum(push, np.maximum(SEPARATION_SPEED - v, 0) / h), aref)
                near = ahead & (gap > 0)
                # Still apart: arrive at the surface at the end of this step instead of inside the obstacle.
                aref = np.where(near, -(gap / h + v) / (imp * h), aref)
                hit &= ~near | ((e > 0) & (v < -gap / h))
            d.efc_aref[r] = np.where(hit, rebound, aref)
            self._relieve_blocked()

    def _relieve_blocked(self) -> None:
        """Keep contacts that the joints hardly let open or close from seizing the parts.

        MuJoCo scales the friction rows of a contact by the mobility along its normal. Where joints block that direction,
        as for the side faces of a pin guided in a slot, the mobility is only rounding error. Friction then becomes
        practically rigid, acts across the clearance and blows up. Such a contact keeps its normal row, so it is still a
        stop, but does not rub. If even the normal is blocked, the contact cannot do anything and is left out.
        """
        m, d = self.m, self.d
        r = d.contact.efc_address
        index = np.flatnonzero(r >= 0)
        if not len(index):
            return
        r = r[index]
        # Joints only reduce mobility, so that of the free bodies is an upper bound that rules out most contacts cheaply.
        body = m.geom_bodyid[d.contact.geom[index]]
        arm = d.contact.pos[index, None] - d.xipos[body]
        free = 1 / np.maximum(m.body_mass[body], 1e-15) \
            + np.sum(arm * arm, axis=2) / np.maximum(m.body_inertia[body].min(axis=2), 1e-15)
        bound = np.where(m.body_weldid[body] > 0, free, 0.0).sum(axis=1)
        r = r[d.efc_diagA[r] < WEAK_NORMAL * bound]
        if not len(r):
            return
        sparse = mj.mj_isSparse(m)
        rows = (r[:, None] + np.arange(3)).ravel()      # the normal and both tangents
        j = self._rows_of_jacobian(rows)
        y = np.zeros_like(j)
        mj.mj_solveM(m, d, y, j)
        mobility = np.sum(j * y, axis=1).reshape(-1, 3)
        across = mobility[:, 1:].max(axis=1)
        for row, along, side in zip(r, mobility[:, 0], across):
            if along < WEAK_NORMAL * side:
                first, last = row if along < BLOCKED_NORMAL * side else row + 1, row + 3
                if sparse:
                    d.efc_J[d.efc_J_rowadr[first]:d.efc_J_rowadr[last] + d.efc_J_rownnz[last]] = 0
                else:
                    d.efc_J[first * m.nv:(last + 1) * m.nv] = 0
                d.efc_aref[first:last + 1] = 0

    def _write(self, rows, stiffness, force) -> None:
        self.d.efc_D[rows] = stiffness
        self.d.efc_R[rows] = 1 / stiffness
        self.d.efc_aref[rows] = force / stiffness

    def _apply_forces(self) -> None:
        m, d, h = self.m, self.d, self._h
        d.qfrc_applied[:] = 0
        d.xfrc_applied[:] = 0
        if len(self._damped):
            i = self._damped[:, 0].astype(int)
            lin, ang = self._damped[:, 1:2], self._damped[:, 2:3]
            w = d.cvel[i, :3]
            v = d.cvel[i, 3:] + np.cross(w, d.xipos[i] - d.subtree_com[m.body_rootid[i]])
            # c / (1 + h c / m) is the implicit damper of a single body, stable for any c
            d.xfrc_applied[i, :3] = -lin / (1 + h * lin / m.body_mass[i, None]) * v
            r = d.ximat[i].reshape(-1, 3, 3)
            local = np.einsum("nji,nj->ni", r, w)
            d.xfrc_applied[i, 3:] = np.einsum("nij,nj->ni", r, -ang / (1 + h * ang / m.body_inertia[i]) * local)
        for p in self._penalties:       # PI control of the coupling's velocity error; the leak limits wind-up
            _, leader, follower, ratio, offset, tau, load = p
            (xl, jl), (xf, jf) = self._row(leader), self._row(follower)
            j = jf - ratio * jl
            y = np.zeros((1, m.nv))
            mj.mj_solveM(m, d, y, j[None])
            compliance = float(y[0] @ j)
            if compliance > 1e-12:
                error = xf - ratio * xl - offset
                push = (j @ d.qvel + error / tau) / (compliance * h)
                p[6] = 0.98 * load + 0.1 * push
                d.qfrc_applied[:] -= j * (0.5 * push + p[6])

    def _row(self, cid: str):
        """Value of a constraint's first axis and its gradient with respect to the generalised velocities."""
        m, d, link = self.m, self.d, self._links[cid]
        c, j = link.con, np.zeros(m.nv)
        if link.dofs:
            j[link.dofs[0]] = 1
            return d.qpos[link.qpos[0]], j
        if c.type == "ball":
            n = link.node
            angle, axis = _ball_angle(d.qpos[n.qadr:n.qadr + 4])
            j[n.vadr:n.vadr + 3] = axis
            return angle, j
        a, b = self._world_frame(c, "a")[0], self._world_frame(c, "b")[0]
        length = float(np.linalg.norm(b - a))
        for p, body, sign in ((a, c.body_a, -1), (b, c.body_b, 1)):
            if body is not None and length > 1e-12:
                j += sign * (b - a) / length @ self._jacobian(body, p)
        return length, j

    def _jacobian(self, body: str, point) -> np.ndarray:
        j = np.zeros((3, self.m.nv))
        mj.mj_jac(self.m, self.d, j, None, point, self._index[body])
        return j

    # ------------------------------------------------------------------ dragging
    def begin_drag(self, body_id: str, world_point) -> None:
        """Grab a movable body. Position motors between it and its support give way until `end_drag`."""
        self.end_drag()
        self._drag_force = np.zeros(3)
        if body_id not in self._index or not any(n.body == body_id and (n.free or n.con) for n in self._nodes):
            return
        point = np.array(world_point, float)
        self._yield = self._yielding(body_id)
        self._drag = [body_id, relative(*self._pose(body_id), point, IDENTITY)[0], point, 0.0, 0.0]
        self._tune_drag()

    def move_drag(self, world_point) -> None:
        if self._drag is not None and np.all(np.isfinite(world_point)):
            self._drag[2] = np.array(world_point, float)

    def end_drag(self) -> dict:
        """Let go: the grabbed body stops, and from then on only physical forces move it.

        Returns {constraint id: (target, target2)} for the position motors that were moved. The engine already uses these
        targets; pass them to `write_targets` so that the scene agrees, or the next `update_parameters` restores the old
        ones and the part goes back.
        """
        drag, pulled, yielding = self._drag, self._pulled, self._yield
        self._cancel_drag()
        if drag is None or not pulled:
            return {}
        self._arrest(drag[0])
        moved = {}
        for key, y in yielding.items():
            now, strength = self.d.ten_length[y.tendon], self.m.tendon_frictionloss[y.tendon]
            if y.target != y.wanted or self._drive_k[y.tendon] * abs(now - y.start) > 0.01 * strength:
                moved[key] = y
        load = self._static_load([y.tendon for y in moved.values()])
        targets = {}
        for ((cid, axis), y), f in zip(moved.items(), load):
            c = self._links[cid].con
            x = float(self.d.ten_length[y.tendon] + f / self._drive_k[y.tendon])
            on, lo, hi = (c.limited2, c.lower2, c.upper2) if axis else (c.limited, c.lower, c.upper)
            x = min(max(x, lo), hi) if on else x
            self._drive_x0[y.tendon] = x
            setattr(c, "target2" if axis else "target", x)
            targets[cid] = c.target, c.target2
        return targets

    def _cancel_drag(self) -> None:
        """Forget the drag and give every motor its own target and strength back."""
        for (cid, _), y in self._yield.items():
            self._drive_x0[y.tendon] = y.wanted
            self.m.tendon_frictionloss[y.tendon] = max(self._links[cid].con.drive_max, 0.0)
            self._stale = True
        self._look_ahead((), 0.0)
        self._drag, self._pulled, self._yield = None, False, {}

    def _supports(self, body_id: str) -> set:
        """Velocity coordinates that carry a body: its joint chain, loops closed over it, and coupled joints."""
        m = self.m

        def chain(i):
            out = set()
            while i > 0:
                out.update(range(m.body_dofadr[i], m.body_dofadr[i] + m.body_dofnum[i]))
                i = m.body_parentid[i]
            return out
        rings = [{leader, follower} for leader, follower, _ in self._geared]
        rings += [chain(n.index) ^ chain(self._index[n.body]) for n in self._nodes if n.twin]
        for link in self._links.values():
            if link.weld >= 0:
                a, b = (chain(self._index[x]) if x is not None else set() for x in (link.con.body_a, link.con.body_b))
                rings.append(a ^ b)
        found, size = chain(self._index[body_id]), -1
        while len(found) != size:
            size = len(found)
            for ring in rings:
                if ring & found:
                    found |= ring
        return found

    def _yielding(self, body_id: str) -> dict:
        self._refresh()
        dofs = self._supports(body_id)
        keys = [(cid, axis, t) for cid, link in self._links.items() for axis, (t, v) in enumerate(zip(link.tendons, link.dofs))
                if v in dofs and self._drive_k[t] > 0]
        out = {}
        for (cid, axis, t), f in zip(keys, self._static_load([t for _, _, t in keys])):
            strength, x = self.m.tendon_frictionloss[t], float(self._drive_x0[t])
            out[cid, axis] = _Yield(axis, t, x, float(self.d.ten_length[t]), x,
                                    float(min(abs(f) + YIELD_MARGIN * strength, strength)))
        for y in out.values():
            self.m.tendon_frictionloss[y.tendon] = y.ceiling
        self._stale = True
        return out

    def _give_way(self) -> None:
        """Like a slipping clutch: a motor pushed beyond its ceiling takes its target along."""
        for y in self._yield.values():
            x, reach = self.d.ten_length[y.tendon], y.ceiling / self._drive_k[y.tendon]
            y.target = self._drive_x0[y.tendon] = float(min(max(y.target, x - reach), x + reach))

    def _static_load(self, tendons: list) -> np.ndarray:
        """Force each of these motors needs to hold the present pose against gravity, springs and contacts."""
        if not tendons:
            return np.zeros(0)
        m, d = self.m, self.d
        saved = [(a, a.copy()) for a in (d.qvel, d.qacc, d.qacc_warmstart, self._drive_k, self._drive_c, self._drive_v0)]
        integrals = [p[6] for p in self._penalties]
        d.qvel[:] = 0
        self._stale = True
        self._refresh()
        self._drive_k[tendons], self._drive_v0[tendons] = 0.0, 0.0
        self._drive_c[tendons] = 1e4 * d.M[self._diag][self._drive_dof[tendons]] / self._h     # practically rigid
        self._soften()
        self._apply_forces()
        mj.mj_fwdActuation(m, d)
        mj.mj_fwdAcceleration(m, d)
        mj.mj_fwdConstraint(m, d)
        rows = np.flatnonzero(d.efc_type == mj.mjtConstraint.mjCNSTR_FRICTION_TENDON)
        force = np.zeros(m.ntendon)
        force[d.efc_id[rows]] = d.efc_force[rows]
        for a, old in saved:
            a[:] = old
        for p, old in zip(self._penalties, integrals):
            p[6] = old
        self._stale = True
        self._refresh()
        return np.nan_to_num(force[tendons])

    def _arrest(self, body_id: str) -> None:
        """Stop the grabbed body with the smallest possible impulse, as the hand that held it would."""
        m, d = self.m, self.d
        self._refresh()
        rows = []
        for n in self._nodes:
            if n.body == body_id:
                j = np.zeros((6, m.nv))
                mj.mj_jacBody(m, d, j[:3], j[3:], n.index)
                rows.append(j)
        j = np.vstack(rows)
        y = np.zeros_like(j)
        mj.mj_solveM(m, d, y, j)
        d.qvel[:] -= y.T @ (np.linalg.pinv(j @ y.T, rcond=1e-9, hermitian=True) @ (j @ d.qvel))
        self._stale = True
        self._refresh()

    def _drag_point(self):
        """Grabbed point, its Jacobian and the 3x3 inverse mass felt there."""
        point = self.drag_line[0]
        j = self._jacobian(self._drag[0], point)
        y = np.zeros_like(j)
        mj.mj_solveM(self.m, self.d, y, j)
        return point, j, j @ y.T

    def _tune_drag(self) -> None:
        """Strength follows the whole assembly, but stays gentle on a light part of a heavy machine."""
        m = self.m
        if not m.nv:
            return
        self._refresh()
        seen, queue = {self._drag[0]}, [self._drag[0]]
        for b in queue:
            for link in self._links.values():
                ends = link.con.body_a, link.con.body_b
                if link.con.type not in LINKS and b in ends:
                    o = ends[ends[0] == b]
                    if o is not None and o not in seen and any(n.body == o and (n.free or n.con) for n in self._nodes):
                        seen.add(o)
                        queue.append(o)
        total = sum(self._inertial[b][0] for b in seen)
        compliance = np.trace(self._drag_point()[2]) / 3
        mass = min(total, 20 / compliance) if compliance > 1e-12 else total
        # The speed limit keeps a step well below the size of the part, so that thin obstacles are not jumped over.
        geoms = m.geom_bodyid == self._index[self._drag[0]]
        half = float(m.geom_aabb[geoms, 3:].min()) if geoms.any() else 0.01
        self._drag[3:] = mass * DRAG_ACCELERATION, max(min(max(3.0, 20 * half), 0.5 * half / self._h), 0.1)

        self._look_ahead(seen, 1.5 * self._drag[4] * self._h)

    def _look_ahead(self, bodies, distance: float) -> None:
        """Let contacts and joint stops of the dragged assembly act early, so that fast parts stop exactly there."""
        m = self.m
        carried = set(bodies)
        for link in self._links.values():
            if link.con.type not in LINKS and link.joints:
                near = link.con.body_a in carried or link.con.body_b in carried
                m.jnt_margin[link.joints] = 0.0 if not near else distance if link.con.type == "slider" else 60 * self._h
        ids = [self._index[b] for b in bodies]
        m.geom_margin[:], m.body_margin[:] = 0.0, 0.0
        m.geom_margin[np.isin(m.geom_bodyid, ids)] = distance
        m.body_margin[ids] = distance
        self._stale = True

    def _pull(self, repeat: int) -> bool:
        """Force that gives the grabbed point the velocity (target - point) / DRAG_TIME, up to the force ceiling.

        Commanding a velocity instead of stretching a spring means that nothing is stored while the part is blocked, and
        that there is no overshoot. The velocity it would have without the pull follows from the last solve, so weight,
        joints and contacts are accounted for. If they let go of the part suddenly, it comes out too fast; then the force
        is corrected and the step solved again. Returns False when a repeated solve is not needed.
        """
        d, h = self.d, self._h
        body, _, target, cap, fastest = self._drag
        point, j, w = self._drag_point()
        want = (target - point) / DRAG_TIME
        want *= min(1.0, fastest / max(np.linalg.norm(want), 1e-12))
        v = j @ (d.qvel + h * d.qacc)
        if repeat and np.linalg.norm(v) <= np.linalg.norm(want) + 0.02:
            return False
        size, axes = np.linalg.eigh(w)
        # Directions in which the joints hardly let the point move get no force
        gain = size / (size ** 2 + (0.01 * max(size[-1], 1e-12)) ** 2)
        f = axes @ (gain * (axes.T @ ((want - v) / h + w @ self._drag_force)))
        f *= min(1.0, cap / max(np.linalg.norm(f), 1e-12))
        self._drag_force, self._pulled = f, True
        i = self._index[body]
        inertia = self.m.body_inertia[i]
        r = d.ximat[i].reshape(3, 3)
        spin = r @ (inertia * (r.T @ d.cvel[i, :3])) * 5.0      # calms swinging about the grabbed point
        d.xfrc_applied[i, :3] += f
        d.xfrc_applied[i, 3:] += np.cross(point - d.xipos[i], f) - spin
        return True

    # ------------------------------------------------------------------ results of the last solve
    def _capture(self) -> None:
        m, d = self.m, self.d
        r = d.contact.efc_address
        ok = r >= 0
        self._contact_data = d.contact.geom[ok].copy(), d.contact.pos[ok].copy(), d.contact.frame[ok, :3].copy(), \
            d.efc_force[r[ok]].copy()
        self._reaction_cache = {}
        if not self._links:
            return
        tension = np.zeros(m.ntendon)
        kind, ident = d.efc_type, d.efc_id
        limit = np.flatnonzero(kind == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON)
        lower = d.ten_length[ident[limit]] < m.tendon_range[ident[limit]].mean(axis=1)
        np.add.at(tension, ident[limit], np.where(lower, 1, -1) * d.efc_force[limit])
        i = self._row_of_eq[ident[:d.ne]]
        np.add.at(tension, self._spring_tendon[i[i >= 0]], d.efc_force[:d.ne][i >= 0])
        for cid, link in self._links.items():
            c = link.con
            if c.type in LINKS:         # hand link forces to the reaction computation below
                f = float(tension[link.tendons[0]])
                self._reaction_cache[cid] = abs(f)
                a, b = d.site(f"a:{cid}").xpos, d.site(f"b:{cid}").xpos
                n = np.linalg.norm(b - a)
                if f and n > 1e-12:
                    for p, body, s in ((a, c.body_a, -f), (b, c.body_b, f)):
                        if body is not None:
                            k = self._index[body]
                            d.xfrc_applied[k, :3] += s * (b - a) / n
                            d.xfrc_applied[k, 3:] += np.cross(p - d.xipos[k], s * (b - a) / n)
            elif link.weld >= 0:
                r = np.flatnonzero(ident[:d.ne] == link.weld)[:3]
                self._reaction_cache[cid] = float(np.linalg.norm(d.efc_force[r]))
        mj.mj_rnePostConstraint(m, d)
        for cid, link in self._links.items():
            if link.node is not None:
                self._reaction_cache[cid] = float(np.linalg.norm(d.cfrc_int[link.node.index, 3:]))

    def _reactions(self) -> dict:
        return self._reaction_cache
