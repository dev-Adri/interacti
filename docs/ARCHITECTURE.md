# Architecture and module contracts

Data flows one way: `Scene` (plain data) -> `PhysicsEngine` (MuJoCo) -> poses -> `Viewport`. All user edits go through
`Session`, which owns undo, selection and simulation state. SI units everywhere internally; the UI converts for display.
Quaternions are `[w,x,y,z]`. World is Z-up. Constraint axis = local **+Z** of its frame.

| Module | Responsibility |
|---|---|
| `interacti/model.py`, `mathx.py`, `geometry.py` | document, maths, primitive meshes |
| `interacti/session.py` | undo/redo, selection, simulation state, editing operations (QObject signals) |
| `interacti/physics/engine.py` | `PhysicsEngine` |
| `interacti/viewport/widget.py` | `Viewport(QOpenGLWidget)` |
| `interacti/io/importers.py`, `io/project.py` | mesh/CAD import, `.interacti` project files |
| `interacti/templates/` | hand, exoskeleton, examples: functions returning `Scene` |
| `interacti/ui/` | `MainWindow`, panels, theme |

## PhysicsEngine (no Qt)
```python
class PhysicsEngine:
    time: float
    def load(self, scene, keep_state=False): ...   # (re)compile. keep_state keeps pose+velocity of bodies that still exist, and time
    def update_parameters(self, scene) -> bool     # cheap in-place update (gravity, drive targets, damping, limits...); False => caller must load(keep_state=True)
    def step(self, seconds): ...                   # advance by whole timesteps, accumulating the remainder
    def step_once(self): ...
    def reset(self): ...                           # back to the scene's design poses, zero velocity, time 0
    def poses(self) -> dict[str, tuple[np.ndarray, np.ndarray]]   # body id -> (position, quaternion)
    def body_state(self, body_id) -> BodyState     # position, rotation, linear_velocity, angular_velocity (world), speed, kinetic_energy
    def constraint_state(self, cid) -> ConstraintState  # value, value2, rate, rate2, at_limit(bool), force (magnitude if known else None), error (anchor separation, m)
    def begin_drag(self, body_id, world_point): ...; def move_drag(self, world_point): ...; def end_drag(self): ...
    drag_line -> (body_point, target_point) | None
    def contacts(self) -> list[Contact]            # position, normal, force(N), body_a, body_b (None = ground)
    def energy(self) -> tuple[float, float]        # kinetic, potential
    warnings: list[str]                            # human-readable notes about the current model
```
## Viewport
```python
class Tool(Enum): SELECT, MOVE, ROTATE, SCALE, PICK      # PICK: next click emits surface_picked
class Viewport(QOpenGLWidget):
    body_clicked = Signal(object, bool)            # body id | None, additive (ctrl/shift)
    constraint_clicked = Signal(object, bool)
    surface_picked = Signal(object, object, object)       # body id | None (ground), world point, world normal (np arrays)
    drag_started = Signal(str, object); drag_moved = Signal(object); drag_finished = Signal()   # live physics dragging
    gizmo_started = Signal(); gizmo_changed = Signal(object); gizmo_finished = Signal(bool)     # GizmoDelta; bool = committed (False on Esc)
    context_requested = Signal(object, object)     # body id | None, global QPoint
    files_dropped = Signal(list)
    physics_drag: bool                             # True => LMB drag on a body emits drag_* instead of gizmo/selection
    def set_scene(self, scene); def set_poses(self, poses); def set_selection(self, body_ids, constraint_ids)
    def set_tool(self, tool); def set_display(self, **flags)   # grid, constraints, limits, contacts, shadows, labels, wireframe, xray, axes : bool
    def set_constraint_values(self, {cid: (value, value2)}); def set_contacts(self, list); def set_drag_line(self, line|None)
    def set_draft_constraint(self, Constraint | None)      # preview while creating
    def set_gizmo_frame(self, pos, quat) / None ; snap: (metres, radians) | None
    def frame(self, body_ids=None); def view(self, name)   # front back left right top bottom iso
    def grab_image(self) -> QImage
@dataclass GizmoDelta: kind ("move"|"rotate"|"scale"), translation(3), rotation(quat), scale(3), pivot(3)   # TOTAL since gizmo_started, world space (scale: along local axes)
```
## IO
```python
importers.SUPPORTED: dict[str ext, label];  FILE_FILTER: str (Qt dialog filter)
importers.import_file(path, *, unit=None, up="auto", split=True, decompose=False, progress=None) -> ImportResult
   ImportResult: scene_part (Scene with bodies+assets only, each body origin at its part's centroid), warnings: list[str], bounds_m
   raises ImportError_ (ValueError subclass) with a readable message
project.save_project(scene, path); project.load_project(path) -> Scene     # .interacti = zip(project.json + meshes/*.npz), atomic write
```
## Templates
```python
templates.hand.build_hand(side="right", length=0.19) -> Scene
templates.exo.build_exo_example() -> Scene
templates.examples.EXAMPLES: list[Example(key, title, description, build: Callable[[], Scene])]
```
