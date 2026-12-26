# Physics

`interacti/physics/engine.py` turns a `Scene` into a MuJoCo model and steps it. `interacti/physics/shapes.py` supplies
collision geometry and inertia. The public interface is listed in [ARCHITECTURE.md](ARCHITECTURE.md). Units are SI, angles
are radians, and quaternions are `[w, x, y, z]`.

## Constraints

- **Joint tree.** A spanning forest of the constraint graph becomes native MuJoCo joints, which cannot drift apart.
- **Loops.** A joint that closes a loop hangs a shapeless twin of the child body on a native joint and welds the twin to the
  original. The twin takes over part of the mass, so the total is unchanged. A fixed constraint in a loop is a weld.
- **Coordinates.** A value always means B relative to A, whichever way the tree runs. Hinges count full turns.
- **Springs, dampers and drives** are solver rows rewritten each step as implicit spring-dampers (`_soften`). They stay
  stable when stiff or attached to light parts. `drive_max` is a hard ceiling on a drive's force or torque.
- **Couplings** between hinges, sliders and universals are solver constraints. Couplings that involve a ball, spring or
  distance use a PI force on the coupling error instead, so they settle over time and are less exact.

## Momentum

Joint-space integration conserves momentum only to first order in the timestep. After each step the root velocity of every
floating assembly is corrected to the momentum implied by the external forces. In the zero-gravity chain test, linear
momentum holds to rounding error and angular momentum to within 2 % over 2 s.

## Dragging

The mouse commands a *velocity* for the grabbed point: its distance to the mouse divided by 0.03 s, up to a speed limit that
depends on the size of the part. The force for it follows from the inverse mass at that point and from the last solve, so
weight, joints and contacts are accounted for. It is not a spring: nothing is stored while a part is blocked, there is no
overshoot, and a part does not sag under its weight. A force ceiling (300 m/s² per effective mass) remains. If an obstacle
lets go suddenly, the step is solved again with a corrected force.

While dragging, contacts and joint stops of the grabbed assembly act just before touching and are 20 times harder than usual,
so parts stop at a surface or limit instead of slightly beyond it.

**Position motors** between the grabbed part and its support (its joint chain, loops closed over it, coupled joints) give way
like a slipping clutch: they carry their static load plus 25 % of their strength, and a stronger pull takes the target along.
All other motors, velocity motors, springs, dampers and friction act as usual. In particular, a neighbouring finger that is
pushed aside keeps its target and pushes back.

**On release** the grabbed body stops, and only physical forces act from then on: gravity, springs and motors. Each motor that
was moved gets the target that holds the present pose, including the offset that balances its static load.

```python
targets = session.engine.end_drag()       # {constraint id: (target, target2)}, {} when no motor was moved
if targets:
    write_targets(scene, targets)         # from interacti.physics.engine, inside an undoable edit
```

The engine already uses the new targets. They must also reach the scene, or the next `update_parameters` restores the old ones
and the part goes back. `write_targets` also moves the pose sliders to the closest matching value. Call it wherever a drag can
end, including pause. `reset()` and `load()` without `keep_state` cancel a drag and discard its targets.

## Collisions

`scene.collisions_enabled` (assumed true when missing) switches every contact on or off, including the ground.
`update_parameters` applies it to the running simulation without a rebuild or reset. `Body.collides`, `collide_connected` and
`scene.exclusions` are kept and apply again when collisions return. Bodies that overlap by then are separated at 0.5 m/s at
most.

In the exoskeleton example, parts collide with the ground, other objects, unrelated hand parts (other fingers, thumb and
forearm), and mechanisms of the other assisted finger. Every constraint also excludes its own two connected bodies when
`collide_connected` is false. The explicit exceptions are attachment, pivot and sleeve-clearance pairs, added per assisted
finger (`Index` and `Middle`; 18 per finger):

- Each of the `proximal cuff` and `middle cuff` is excluded from that finger's `proximal`, `middle` and `distal` phalanges;
  the `proximal cuff` is also excluded from `Palm`.
- `knuckle pivot post` from `Palm` and `knuckle lever`; `knuckle lug` from the `proximal` phalanx and `knuckle push rod`.
- `middle joint pivot post` from the `proximal` phalanx, `middle joint lever` and `middle joint cord post`;
  `middle joint cord post` from the `proximal` phalanx and `knuckle lug`.
- `middle joint lug` from the `middle` phalanx and `middle joint push rod`.

Cuffs encompassing the finger skin and posts/lugs seated on it are therefore clear, while ring, little and thumb fingers
and the two fingers' linkages can still contact each other and be pushed by the mechanism.

## Exoskeleton wrist

In the exoskeleton example only, the `Wrist` joint is **Fixed** by default, so the hand and the exoskeleton are mounted
rigidly on the static forearm. Dragging an exoskeleton lever or rod then moves the fingers and linkages without twisting
the wrist. The fixed frame is seated at the example's original resting pose, and the inactive `Wrist flexion` and
`Wrist deviation` sliders are removed from the scene (and its presets). The standalone hand and hand-grasp examples keep
their adjustable universal wrist.

To free the wrist, select the `Wrist` joint in the Inspector and change its **Type** from **Fixed** to **Universal** (or
Hinge/Ball). The conversion keeps the current pose, starts the wrist at zero with no active limits or drive, and makes
the wrist movable again. Changing the Type back to Fixed mounts it rigidly at the pose it then occupies.

## Warnings

Nothing is dropped silently:

| Source | `PhysicsEngine.warnings` | Log (`interacti.physics.*`) |
|---|---|---|
| Scene problems: misaligned joints, start outside limits, ignored couplings, flat meshes | yes | no |
| MuJoCo diagnostics while loading a pose or stepping, such as full contact memory | yes, once per kind and model | yes |
| MuJoCo diagnostics outside those calls | no | yes |
| Instability | yes, once; last good state is restored at rest | the cause, when an exception was raised |
| Mesh whose mass properties cannot be computed | yes; its bounding box is used | yes |
| Convex hull failure | no; a bounding box is used | yes |

The log uses Python's `logging`, which prints warnings to stderr by default. No `MUJOCO_LOG.TXT` is written.

## Limits

- `step()` drops work it cannot finish in real time. Use `step_once()` for results that do not depend on the computer's speed.
- Bodies are rigid, and meshes collide as convex hulls (one per piece when the asset has pieces).
- The timestep is clamped to 0.01–20 ms.

## Tests

```sh
.venv/bin/python -m pytest tests/test_physics_engine.py tests/test_physics_manipulation.py tests/test_templates.py tests/test_exo_wrist.py
```
