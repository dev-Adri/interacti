"""Session: the single place where the UI changes things. Owns undo, selection and simulation state."""
from __future__ import annotations

import time as _time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal

from .geometry import body_bounds, body_mesh
from .mathx import compose, quat_axis_angle, quat_conj, quat_mul, quat_normalize, quat_rotate, quat_to_mat, relative
from .model import SHAPE_DEFAULTS, Body, Constraint, Coupling, Scene, new_scene

UNDO_LIMIT = 100
MERGE_SECONDS = 1.0


class Session(QObject):
    scene_changed = Signal()            # anything in the document changed (including undo/redo/open)
    scene_replaced = Signal()           # a different document was opened or created
    selection_changed = Signal()
    state_changed = Signal()            # simulation on / paused / off / reset / speed / move mode
    frame = Signal()                    # poses changed (simulation tick, reset or edit)
    transform_changed = Signal()        # live interactive transform update (no engine reload or scene rebuild)
    history_changed = Signal()          # undo stack or dirty flag
    limits_changed = Signal(str)        # one joint's limits changed quickly (no scene rebuild)
    message = Signal(str, str)          # level "info" | "warning" | "error", text

    def __init__(self, engine=None, parent=None):
        super().__init__(parent)
        if engine is None:
            from .physics.engine import PhysicsEngine
            engine = PhysicsEngine()
        self.engine = engine
        self.scene = new_scene()
        self.path: Path | None = None
        self.selected_bodies: list[str] = []        # last one is the primary
        self.selected_constraints: list[str] = []
        self.simulating = False                     # the Simulation switch
        self.playing = False                        # simulating, and time is running (not paused)
        self.run_ended = False                      # off, and the last run was kept rather than reset
        self._run_start = None                      # revision when the simulation was turned on
        self._run_redo = 0                          # redo steps that are older than this run
        self._turns: dict[str, np.ndarray] = {}     # full turns of joints in the pose that was kept
        self._quiet = False
        self.speed = 1.0
        self.move_assembly = False                  # False: move the part and re-seat its joints; True: carry everything joined
        self._undo: list[tuple[str, Scene, object]] = []
        self._redo: list[tuple[str, Scene, object]] = []
        self._revision = object()                   # identity of the current document state
        self._clean = self._revision                # identity of the last saved state
        self._merge = (None, 0.0)
        self._editing = False
        self._transform = None
        self._limit_gesture = None                  # explicit limit-handle drag boundary
        self._warned: set[str] = set()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._last = 0.0
        self.engine.load(self.scene)

    # -- document -----------------------------------------------------------
    def replace_scene(self, scene: Scene, path=None) -> None:
        scene.validate()
        self._turn_off()
        self._turns, self.run_ended = {}, False
        self.scene = scene
        self.path = Path(path) if path else None
        self._undo.clear()
        self._redo.clear()
        self._clean = self._revision = object()
        self._merge = (None, 0.0)
        self._transform = None
        self._limit_gesture = None
        self._warned.clear()
        self.selected_bodies, self.selected_constraints = [], []
        self.engine.load(self.scene)
        self.scene_replaced.emit()
        self.selection_changed.emit()
        self._announce()
        self.state_changed.emit()

    def new(self) -> None:
        self.replace_scene(new_scene())

    def open(self, path) -> None:
        from .io.project import load_project
        self.replace_scene(load_project(path), path)

    def save(self, path=None) -> None:
        from .io.project import save_project
        self.stop()                                 # the file holds what is on the screen
        path = Path(path or self.path)
        save_project(self.scene, path)
        self.path = path
        self._clean = self._revision
        self._merge = (None, 0.0)
        self.history_changed.emit()

    @property
    def dirty(self) -> bool:
        return self._revision is not self._clean

    # -- editing and undo ------------------------------------------------------
    @contextmanager
    def edit(self, label: str, merge: str | None = None):
        """All document changes happen inside ``with session.edit("Label"):``.

        ``merge``: consecutive edits with the same key within a second become one undo step (sliders, spin boxes).
        If the body raises, or leaves the scene invalid, the document is rolled back; ValueError is
        reported through ``message`` and swallowed, anything else propagates.
        """
        if self._editing:           # nested edits join the outer one
            yield self.scene
            return
        before = self.scene.snapshot()
        self._editing = True
        try:
            yield self.scene
            self.scene.validate()
            self._pin_static(before)
            self._sync_engine()
        except Exception as e:
            self.scene = before
            self._sync_engine(force=True)
            self._announce()
            if not isinstance(e, ValueError):
                raise
            self.message.emit("error", str(e))
            return
        finally:
            self._editing = False
        self._push(label, before, merge)
        self._announce()

    def _push(self, label, before, merge=None):
        now = _time.monotonic()
        same = merge is not None and self._merge[0] == merge and now - self._merge[1] < MERGE_SECONDS
        if not (same and self._undo and self._revision is not self._clean):
            self._undo.append((label, before, self._revision))
            del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._run_redo = 0
        self._merge = (merge, now)
        self._revision = object()

    def _announce(self):
        self._prune_selection()
        self.scene_changed.emit()
        self.history_changed.emit()
        self.frame.emit()

    def _pin_static(self, before):
        """A part made static during a run stays where it is now, not where the run began."""
        if self.simulating:
            for i, b in self.scene.bodies.items():
                old = before.bodies.get(i)
                if old and b.motion == "static" != old.motion:
                    p, q = self.engine.poses()[i]
                    b.position, b.rotation = p.tolist(), q.tolist()

    def _sync_engine(self, force=False):
        if not self.simulating:
            self._rest()
        elif force or not self.engine.update_parameters(self.scene):
            self.engine.load(self.scene, keep_state=True)
        self._report_warnings()

    def _report_warnings(self):
        current = set(self.engine.warnings)
        for w in self.engine.warnings:
            if w not in self._warned and not self._quiet:
                self.message.emit("warning", w)
        self._warned = current

    def _swap(self, source, target):
        if self._transform or not source:
            return
        label, scene, revision = source.pop()
        target.append((label, self.scene, self._revision))
        self.scene, self._revision = scene, revision
        self._merge = (None, 0.0)
        self._sync_engine(force=True)
        self._announce()

    @property
    def _run_is_last(self) -> bool:
        """On, and nothing was edited since: the run itself is what undo takes back."""
        return self.simulating and self._revision is self._run_start

    def undo(self) -> None:
        """Edits made during a run are undone live. After those comes the run itself: off, and back to where it began."""
        if self._run_is_last:
            self.stop()
        if not self.simulating:
            self._turns = {}
        self._swap(self._undo, self._redo)

    def redo(self) -> None:
        if self.redo_label is not None:
            if not self.simulating:
                self._turns = {}
            self._swap(self._redo, self._undo)

    @property
    def undo_label(self) -> str | None:
        if self._limit_gesture is not None and self._limit_gesture["changed"]:
            return "Limits"
        if self._run_is_last and not self.at_start:
            return "Simulation"
        return self._undo[-1][0] if self._undo else None

    @property
    def redo_label(self) -> str | None:
        if self._limit_gesture is not None and self._limit_gesture["changed"]:
            return None                                 # a drag in progress hides, but keeps, old redo
        newer = len(self._redo) > (self._run_redo if self.simulating else 0)
        return self._redo[-1][0] if newer else None     # older steps would move parts under a running simulation

    # -- selection ---------------------------------------------------------------
    def select(self, bodies=(), constraints=(), additive=False) -> None:
        bodies, constraints = list(bodies), list(constraints)
        if additive:
            def toggle(old, new):
                return [i for i in old if i not in new] + [i for i in new if i not in old]
            bodies = toggle(self.selected_bodies, bodies)
            constraints = toggle(self.selected_constraints, constraints)
        if (bodies, constraints) != (self.selected_bodies, self.selected_constraints):
            self.selected_bodies, self.selected_constraints = bodies, constraints
            self._prune_selection()
            self.selection_changed.emit()

    def _prune_selection(self):
        b = [i for i in self.selected_bodies if i in self.scene.bodies]
        c = [i for i in self.selected_constraints if i in self.scene.constraints]
        if (b, c) != (self.selected_bodies, self.selected_constraints):
            self.selected_bodies, self.selected_constraints = b, c
            self.selection_changed.emit()

    def select_all(self) -> None:
        self.select(self.scene.bodies)

    # -- simulation ----------------------------------------------------------------
    # OFF: the scene is edited freely and time stands still; engine poses = scene poses.
    # ON:  the engine moves the parts, running or paused; scene poses stay those of the moment it was turned on.
    @property
    def editable(self) -> bool:
        """Parts can be placed and joined by hand."""
        return not self.simulating

    @property
    def paused(self) -> bool:
        return self.simulating and not self.playing

    @property
    def at_start(self) -> bool:
        """True while no time has been simulated since the simulation was last turned on, and whenever it is off."""
        return self.engine.time <= 0

    def set_simulating(self, on: bool) -> None:
        self.play() if on else self.stop()

    def toggle_simulation(self) -> None:
        self.set_simulating(not self.simulating)

    def _turn_on(self) -> bool:
        if self._transform is not None:
            return False
        if not self.simulating:
            self.simulating, self.run_ended = True, False
            self._run_start, self._run_redo = self._revision, len(self._redo)
            self._merge = (None, 0.0)
        return True

    def _turn_off(self) -> None:
        """Leaves the pose to the caller."""
        self.simulating = self.playing = False
        self._timer.stop()
        self.engine.end_drag()

    def play(self) -> None:
        """Turn on if necessary, and let time run."""
        if not self.playing and self._turn_on():
            self.playing = True
            self._last = _time.perf_counter()
            self._timer.start()
            self.state_changed.emit()

    def pause(self) -> None:
        """Hold time while staying on. Does nothing when off."""
        if self.playing:
            self.playing = False
            self._timer.stop()
            targets = self.engine.end_drag()
            if targets:
                self._write_drag_targets(targets)
            self.state_changed.emit()

    def toggle_pause(self) -> None:
        if self.simulating:
            self.pause() if self.playing else self.play()

    def step(self, count: int = 1) -> None:
        """Advance by single time steps, paused. Turns the simulation on if necessary."""
        self.pause()
        if not self._turn_on():
            return
        for _ in range(count):
            self.engine.step_once()
        self._report_warnings()
        self.frame.emit()
        self.state_changed.emit()

    def stop(self) -> None:
        """Turn off. Every part stays exactly where it is, at rest, as one undoable change of the scene."""
        if not self.simulating:
            return
        targets = self.engine.end_drag()
        poses, moved = self.engine.poses(), self.engine.time > 0
        if moved:
            self._turns = self._read_turns()
        self._turn_off()
        if moved:
            changes = self._drag_change_map(targets)
            self.run_ended = self._quiet = True         # a pose held against a limit is not news
            try:
                with self.edit("Simulation") as s:
                    s.save_reference(missing_only=True)     # the arrangement that was built, before the first run moved it
                    if targets:
                        self._write_targets(s, targets)
                    for i, (p, q) in poses.items():
                        s.bodies[i].position, s.bodies[i].rotation = p.tolist(), q.tolist()
                    if changes:
                        self._remember_drag_changes(s, changes)
            finally:
                self._quiet = False
        elif targets:
            self._write_drag_targets(targets)
        self.state_changed.emit()

    def stop_to_edit(self) -> None:
        """For commands that place or join parts: they work on the pose that is on the screen."""
        if self.simulating:
            self.stop()
            self.message.emit("info", "Simulation is off for editing. The parts stay where they are.")

    @property
    def can_reset(self) -> bool:
        return self.simulating and not self.at_start or bool(self.scene.off_reference())

    @property
    def can_save_reference(self) -> bool:
        s = self.scene
        return bool(s.bodies) and (self.simulating and not self.at_start or not s.bodies.keys() <= s.reference.keys()
                                   or bool(s.off_reference()))

    def reset(self) -> None:
        """Turn off and put every part back to its reference pose. Everything else that was edited is kept."""
        self._turn_off()
        self._turns, self.run_ended = {}, False
        targets = self._reset_drag_targets(self.scene)
        if self.scene.off_reference():
            with self.edit("Reset pose") as s:
                for i, (p, q) in s.reference.items():
                    s.bodies[i].position, s.bodies[i].rotation = list(p), list(q)
                if targets:
                    self._write_targets(s, targets)
                    self._drop_drag_changes(s, targets)
                self._fit_reference(s)
        elif targets:
            with self.edit("Reset pose") as s:
                self._write_targets(s, targets)
                self._drop_drag_changes(s, targets)
        else:
            self._rest()
        self._warned = set(self.engine.warnings)
        self.frame.emit()
        self.state_changed.emit()

    def _fit_reference(self, s: Scene) -> None:
        """Joints added since the reference was saved may not allow it any more: go to the nearest pose that they do."""
        self.engine.load(s)
        moved = 0
        for i, (p, q) in self.engine.poses().items():
            b = s.bodies[i]
            if np.abs(p - b.position).max() > 1e-4 or 1 - abs(q @ quat_normalize(b.rotation)) > 1e-6:
                b.position, b.rotation = p.tolist(), q.tolist()
                if i in s.reference:
                    s.reference[i] = [p.tolist(), q.tolist()]
                moved += 1
        if moved:
            self.message.emit("info", f"{moved} part{'s' * (moved != 1)} moved from the reference pose to fit the present joints.")

    def save_reference(self) -> None:
        """Make the pose on the screen the one that Reset returns to. The simulation goes on if it is on."""
        with self.edit("Save reference pose") as s:
            s.save_reference()
            if self.simulating:
                s.reference.update({i: [p.tolist(), q.tolist()] for i, (p, q) in self.engine.poses().items()})
            s.drag_changes.clear()
        self.state_changed.emit()

    def _read_turns(self) -> dict:
        """Joints that went past half a turn. Poses alone cannot tell 270 from -90 degrees, but drives and gears can."""
        out = {}
        for c in self.scene.constraints.values():
            if c.enabled and c.type in ("hinge", "universal"):
                st = self.engine.constraint_state(c.id)
                if max(abs(st.value), abs(st.value2)) > np.pi:
                    out[c.id] = np.array([st.value, st.value2])
        return out

    def _rest(self) -> None:
        """Load the scene as it is: time zero and no motion."""
        e = self.engine
        e.load(self.scene)
        if self._turns:
            e._start = e._project(e._design, None, self._turns)[0]
            e.reset()

    def set_speed(self, speed: float) -> None:
        self.speed = float(speed)
        self.state_changed.emit()

    def advance(self, seconds: float) -> None:
        """Deterministic advance without the wall clock (tests, scripting). Turns the simulation on, paused."""
        first = not self.simulating or self.at_start
        if not self._turn_on():
            return
        self.engine.step(seconds)
        self._report_warnings()
        self.frame.emit()
        if first:
            self.state_changed.emit()

    def _tick(self):
        now = _time.perf_counter()
        elapsed, self._last = min(now - self._last, 0.05), now
        self.advance(elapsed * self.speed)

    def poses(self):
        """Current poses: the engine while simulating, the scene while editing."""
        if self.simulating:
            return self.engine.poses()
        return {i: self.scene.body_frame(i) for i in self.scene.bodies}

    def pose(self, body_id):
        """Current (simulated) pose."""
        if not self.simulating:
            return self.scene.body_frame(body_id)
        return self.engine.poses().get(body_id) or self.scene.body_frame(body_id)

    def constraint_world_frame(self, cid: str, side="a"):
        """Current (simulated) world frame of a constraint."""
        c = self.scene.constraints[cid]
        body = c.body_a if side == "a" else c.body_b
        base = (np.zeros(3), np.array([1.0, 0, 0, 0])) if body is None else self.pose(body)
        return compose(*base, getattr(c, f"pos_{side}"), getattr(c, f"rot_{side}"))

    # -- interactive transforms (gizmo). Only while the simulation is off. ------------------------
    def begin_transform(self) -> bool:
        if self.simulating:
            self.message.emit("info", "Turn the simulation off to move parts with the handles.")
            return False
        if self._transform is None and (self.selected_bodies or self.selected_constraints):
            self._transform = self.scene.snapshot()
        return self._transform is not None

    @property
    def transforming(self) -> bool:
        return self._transform is not None

    def update_transform(self, kind: str, translation=(0, 0, 0), rotation=(1, 0, 0, 0), scale=(1, 1, 1), pivot=(0, 0, 0)):
        """Apply a TOTAL delta relative to begin_transform()."""
        if self._transform is None:
            return
        self.scene = self._transform.snapshot()
        self._apply_transform(kind, translation, rotation, scale, pivot)
        self.transform_changed.emit()
        self.frame.emit()

    def end_transform(self, commit=True) -> None:
        before, self._transform = self._transform, None
        if before is None:
            return
        if commit and before.to_dict() != self.scene.to_dict():
            try:
                self.scene.validate()
            except ValueError as e:
                self.message.emit("error", str(e))
                commit = False
            else:
                self._push("Transform", before)
        else:
            commit = False
        if not commit:
            self.scene = before
        self._sync_engine()
        self._announce()

    def transform_selection(self, label="Transform", **delta) -> None:
        """One-shot version of begin/update/end_transform. Keywords as update_transform."""
        self.stop_to_edit()
        with self.edit(label):
            self._apply_transform(**delta)

    def _apply_transform(self, kind, translation=(0, 0, 0), rotation=(1, 0, 0, 0), scale=(1, 1, 1), pivot=(0, 0, 0)):
        s = self.scene
        rotation, pivot, translation = quat_normalize(rotation), np.array(pivot, float), np.array(translation, float)

        def moved(p, q):
            return pivot + quat_rotate(rotation, np.asarray(p) - pivot) + translation, quat_normalize(quat_mul(rotation, q))

        if self.selected_constraints and not self.selected_bodies:
            for cid in self.selected_constraints:
                c = s.constraints[cid]
                for side in "ab":       # moving both sides equally preserves the joint's current value
                    body = c.body_a if side == "a" else c.body_b
                    p, q = relative(*s.body_frame(body), *moved(*s.world_frame(c, side)))
                    setattr(c, f"pos_{side}", p.tolist())
                    setattr(c, f"rot_{side}", q.tolist())
            return
        ids = {i for i in self.selected_bodies if i in s.bodies}
        carry = self.move_assembly and kind != "scale"
        if carry:
            for i in list(ids):
                ids |= s.connected(i)
        frames = {(c.id, side): s.world_frame(c, side) for c in s.constraints.values() for side in "ab"}
        for i in ids:
            b = s.bodies[i]
            if kind == "scale":
                b.scale = np.clip(np.array(b.scale) * scale, 1e-3, 1e3).tolist()
            else:
                p, q = moved(b.position, b.rotation)
                b.position, b.rotation = p.tolist(), q.tolist()
        for c in s.constraints.values():
            ends = (c.body_a, c.body_b)
            hit = [e in ids for e in ends]
            if not any(hit) or kind == "scale":
                continue
            whole = all(h or e is None for h, e in zip(hit, ends)) and (carry or all(hit))
            for side, e in zip("ab", ends):
                if whole and e is not None:
                    continue            # travels rigidly with its body
                if not whole and e not in ids:
                    continue
                target = moved(*frames[c.id, side]) if whole else frames[c.id, side]
                p, q = relative(*s.body_frame(e), *target)
                setattr(c, f"pos_{side}", p.tolist())
                setattr(c, f"rot_{side}", q.tolist())

    def set_constraint_value(self, cid: str, value: float, value2: float | None = None) -> bool:
        """Pose a hinge/slider/universal while the simulation is off, by moving everything on its B side."""
        s, c = self.scene, self.scene.constraints[cid]
        if self.simulating or c.type not in ("hinge", "slider", "universal"):
            return False
        c_enabled, c.enabled = c.enabled, False
        branch = s.connected(c.body_b) if c.body_b else set()
        c.enabled = c_enabled
        other = c.body_a
        if not branch or other in branch:
            self.message.emit("info", f"{c.name} is part of a closed loop or tied to the world, so it can only be posed by simulating.")
            return False
        with self.edit(f"Pose {c.name}", merge=f"pose:{cid}"):
            pa, qa = s.world_frame(c, "a")
            if c.type == "slider":
                pa = pa + quat_rotate(qa, [0, 0, value])
            else:
                qa = quat_mul(qa, quat_axis_angle([0, 0, 1], value))
                if c.type == "universal":
                    qa = quat_mul(qa, quat_axis_angle([0, 1, 0], value2 or 0.0))
            pb, qb = s.world_frame(c, "b")
            dq = quat_mul(qa, quat_conj(qb))
            for i in branch:
                b = s.bodies[i]
                b.position = (pa + quat_rotate(dq, np.array(b.position) - pb)).tolist()
                b.rotation = quat_normalize(quat_mul(dq, b.rotation)).tolist()
        return True

    @staticmethod
    def _same_history(a, b) -> bool:
        return len(a) == len(b) and all(
            x[0] == y[0] and x[1] is y[1] and x[2] is y[2] for x, y in zip(a, b))

    def begin_limit_drag(self, cid: str | None = None) -> None:
        """Start an explicit limit-handle gesture; its live edits stay staged until end_limit_drag."""
        self._limit_gesture = {
            "cid": cid,
            "before": None,
            "originals": {},
            "changed": False,
            "revision": self._revision,
            "merge": self._merge,
            "run_redo": self._run_redo,
            "undo": list(self._undo),
            "redo": list(self._redo),
        }

    def end_limit_drag(self, commit: bool = True) -> None:
        """Finish a limit-handle gesture: one undo step on commit, exact history restore on cancel."""
        g, self._limit_gesture = self._limit_gesture, None
        if g is None or not g["changed"]:
            return
        same_history = self._same_history(self._undo, g["undo"]) and self._same_history(self._redo, g["redo"])
        if not commit:
            # The viewport already reverted through the normal limits_edited signal path, so only the
            # history/revision bookkeeping is restored; unrelated edits made meanwhile stay intact.
            if same_history:
                self._revision = g["revision"]
                self._merge = g["merge"]
                self._run_redo = g["run_redo"]
            self.history_changed.emit()
            return
        unchanged = True
        for (cid, second), original in g["originals"].items():
            c = self.scene.constraints.get(cid)
            if c is None:
                unchanged = False
                break
            n = "2" if second else ""
            if (float(getattr(c, "lower" + n)), float(getattr(c, "upper" + n))) != original:
                unchanged = False
                break
        if unchanged and same_history:
            self._revision = g["revision"]
            self._merge = g["merge"]
            self._run_redo = g["run_redo"]
            self.history_changed.emit()
            return
        self._undo.append(("Limits", g["before"], g["revision"]))
        del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._run_redo = 0
        self._merge = (None, 0.0)
        self.history_changed.emit()

    def set_limits(self, cid: str, lower: float, upper: float, second: bool = False) -> None:
        """Change one joint's limits quickly, without reloading the engine or refreshing the scene UI.

        The edit merges with the previous limit change just like ``edit(..., merge=...)`` so a drag makes
        one undo step. The simulation clock and current pose are left alone.
        """
        try:
            lo, hi = float(lower), float(upper)
        except (TypeError, ValueError):
            return
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
            self.message.emit("error", "Lower limit is above the upper limit")
            return
        c = self.scene.constraints.get(cid)
        if c is None:
            return
        n = "2" if second else ""
        old = (getattr(c, "lower" + n), getattr(c, "upper" + n))
        if old == (lo, hi):
            return
        gesture = self._limit_gesture
        if gesture is not None and (gesture["cid"] is None or gesture["cid"] == cid):
            key = (cid, bool(second))
            if not gesture["changed"]:
                gesture["before"] = self.scene.snapshot()
                gesture["changed"] = True
            gesture["originals"].setdefault(key, old)
            setattr(c, "lower" + n, lo)
            setattr(c, "upper" + n, hi)
            self._revision = object()
            apply_limits = getattr(self.engine, "set_limits", None)
            if apply_limits is not None:
                if not apply_limits(cid, lo, hi, second, getattr(c, "limited" + n)) and self.simulating:
                    self._sync_engine()
            elif self.simulating:
                self._sync_engine()
            self.limits_changed.emit(cid)
            self.history_changed.emit()
            return
        merge = f"limits{n}:{cid}"
        now = _time.monotonic()
        same = self._merge[0] == merge and now - self._merge[1] < MERGE_SECONDS
        need_push = not (same and self._undo and self._revision is not self._clean)
        before = self.scene.snapshot() if need_push else None
        setattr(c, "lower" + n, lo)
        setattr(c, "upper" + n, hi)
        if need_push:
            self._undo.append(("Limits", before, self._revision))
            del self._undo[:-UNDO_LIMIT]
        self._redo.clear()
        self._run_redo = 0
        self._merge = (merge, now)
        self._revision = object()
        apply_limits = getattr(self.engine, "set_limits", None)
        if apply_limits is not None:
            if not apply_limits(cid, lo, hi, second, getattr(c, "limited" + n)) and self.simulating:
                self._sync_engine()
        elif self.simulating:
            self._sync_engine()
        self.limits_changed.emit(cid)
        self.history_changed.emit()

    # -- operations ------------------------------------------------------------------
    def unique_name(self, base: str, among=None) -> str:
        names = {o.name for o in (among if among is not None else self.scene.bodies).values()}
        if base not in names:
            return base
        n = 2
        while f"{base} {n}" in names:
            n += 1
        return f"{base} {n}"

    def add_primitive(self, shape: str, position=None, **kw) -> str:
        self.stop_to_edit()
        b = Body(shape=shape, size=dict(SHAPE_DEFAULTS[shape]), name=self.unique_name(shape.capitalize()), **kw)
        with self.edit(f"Add {shape}"):
            self.scene.add_body(b)
            lo, _ = body_bounds(self.scene, b)
            b.position = list(position) if position is not None else self._free_spot(b, -lo[2])
        self.select([b.id])
        return b.id

    def _free_spot(self, body, height):
        others = [body_bounds(self.scene, o) for o in self.scene.bodies.values() if o.id != body.id]
        lo, hi = body_bounds(self.scene, body)
        half = (hi - lo) / 2
        for ring in range(12):
            for k in range(max(1, ring * 6)):
                a = 2 * np.pi * k / max(1, ring * 6)
                p = np.array([np.cos(a), np.sin(a), 0]) * ring * max(half[:2].max() * 2.4, 0.02) + [0, 0, height]
                if all(np.any(p + half < l) or np.any(p - half > h) for l, h in others):
                    return p.tolist()
        return [0.0, 0.0, float(max((h[2] for _, h in others), default=0) + height)]

    def insert_scene(self, part: Scene, label="Insert", offset=(0, 0, 0), fresh_ids=True) -> list[str]:
        """Insert a template or an import. Never replaces existing content."""
        self.stop_to_edit()
        ids = []
        with self.edit(label):
            part = part.with_new_ids() if fresh_ids else part
            for name in list(part.presets):
                if name in self.scene.presets:
                    old, merged = self.scene.presets[name], part.presets.pop(name)
                    self.scene.presets[name] = {**old, **merged}
            ids = self.scene.merge(part, offset)
        self.select(ids)
        return ids

    def add_constraint(self, c: Constraint) -> str:
        self.stop_to_edit()
        with self.edit(f"Add {c.type}"):
            self.scene.constraints[c.id] = c
        if c.id in self.scene.constraints:
            self.select([], [c.id])
        return c.id

    def add_coupling(self, leader: str, follower: str, **kw) -> str:
        c = Coupling(leader=leader, follower=follower, **kw)
        with self.edit("Add coupling"):
            if leader == follower:
                raise ValueError("A coupling needs two different joints.")
            self.scene.couplings[c.id] = c
        return c.id

    def delete_selection(self) -> None:
        if self.selected_bodies or self.selected_constraints:
            with self.edit("Delete"):
                for i in self.selected_constraints:
                    self.scene.remove_constraint(i)
                for i in self.selected_bodies:
                    self.scene.remove_body(i)

    def duplicate_selection(self) -> list[str]:
        """Copy selected bodies and the constraints wholly between them (or to the world)."""
        ids = set(self.selected_bodies)
        if not ids:
            return []
        self.stop_to_edit()
        part = self.scene.snapshot()
        lows, highs = zip(*(body_bounds(self.scene, self.scene.bodies[i]) for i in ids))
        width = float((np.max(highs, 0) - np.min(lows, 0))[0])
        for i in list(part.bodies):
            if i not in ids:
                part.remove_body(i)
        for c in list(part.constraints.values()):
            if not {c.body_a, c.body_b} & ids:
                part.remove_constraint(c.id)
        part.presets = {}
        for b in part.bodies.values():
            b.name = self.unique_name(b.name)
        return self.insert_scene(part, "Duplicate", offset=(width * 1.15, 0, 0))

    def drop_to_ground(self) -> None:
        self.stop_to_edit()
        with self.edit("Drop to ground"):
            for i in self.selected_bodies:
                low = body_bounds(self.scene, self.scene.bodies[i])[0][2]
                keep, self.selected_bodies = self.selected_bodies, [i]
                try:
                    self._apply_transform("move", translation=(0, 0, -low))
                finally:
                    self.selected_bodies = keep

    def set_control(self, control_id: str, value: float) -> None:
        with self.edit("Pose", merge=f"control:{control_id}"):
            self.scene.apply_control(control_id, value)

    def apply_preset(self, name: str) -> None:
        with self.edit(f"Pose: {name}"):
            for cid, v in self.scene.presets[name].items():
                if cid in self.scene.controls:
                    self.scene.apply_control(cid, v)

    # -- live dragging -----------------------------------------------------------------
    def begin_drag(self, body_id, point) -> None:
        self.engine.begin_drag(body_id, point)

    def move_drag(self, point) -> None:
        self.engine.move_drag(point)

    def end_drag(self) -> None:
        targets = self.engine.end_drag()
        if targets:
            self._write_drag_targets(targets)
        self.frame.emit()

    def _write_targets(self, scene: Scene, targets: dict) -> None:
        from .physics.engine import write_targets
        write_targets(scene, targets)

    def _drag_change_map(self, targets: dict) -> dict:
        changes = {}
        for cid, values in (targets or {}).items():
            c = self.scene.constraints.get(cid)
            if c is not None:
                new = tuple(map(float, values))
                old = (float(c.target), float(c.target2))
                if old != new:
                    changes[cid] = (old, new)
        return changes

    def _remember_drag_changes(self, scene: Scene, changes: dict) -> None:
        for cid, (old, new) in changes.items():
            previous = scene.drag_changes.get(cid)
            if previous is None:
                origin = old
            else:
                origin, last = previous
                if old != last and old != origin:       # an unrelated edit happened since the last drag
                    origin = old
            if new == origin:
                scene.drag_changes.pop(cid, None)
            else:
                scene.drag_changes[cid] = (origin, new)

    def _write_drag_targets(self, targets: dict, label: str = "Drag") -> bool:
        changes = self._drag_change_map(targets)
        if not changes:
            return False
        with self.edit(label) as s:
            self._write_targets(s, targets)
            self._remember_drag_changes(s, changes)
        return True

    def _drop_drag_changes(self, scene: Scene, targets: dict) -> None:
        for cid in targets:
            scene.drag_changes.pop(cid, None)

    def _reset_drag_targets(self, scene: Scene) -> dict:
        """Targets changed by dragging, back to what they were before the drag; other edits are kept."""
        targets = {}
        for cid, (origin, last) in scene.drag_changes.items():
            c = scene.constraints.get(cid)
            if c is None:
                continue
            now = (float(c.target), float(c.target2))
            if now == last and now != origin and origin != last:
                targets[cid] = origin
        return targets


def surface_radius(scene: Scene, body: Body) -> float:
    """Largest half-extent, handy for sizing previews."""
    v, _ = body_mesh(scene, body)
    return float(np.abs(v * body.scale).max()) if len(v) else 0.05


__all__ = ["Session", "surface_radius", "quat_to_mat"]
