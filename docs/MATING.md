# Mate parts

Lines up two separate parts by clicking a feature on each, then optionally joins them. Everything runs locally: features
come from `interacti/ai/features.py`, which is plain geometry. No AI, no network.

## Using it
Start it with **Mate** in the toolbar, **P**, **Insert > Mate parts…**, the **Connect** menu, or by right clicking one or two
parts. `examples/README.md` walks through a complete example.

1. Click a hole, shaft, ball or flat side on the first part. The feature that was found is marked.
2. Click what it should line up with on the second part, or click the ground. The result is previewed at once.
3. Adjust, then **Align** or **Align and join** (Enter). Esc cancels and puts everything back.

| Setting | Meaning |
|---|---|
| First / Second | The feature in use. Choose another from the list, or click the part again |
| Moves | Which part moves. Loose parts are preferred over static ones and over parts that already have joints |
| Line up | **Centres**: feature middles meet. **Clicks**: the clicked places meet. **Keep**: axes only become collinear, flat sides only become flush |
| Offset, flip, twist | Shift along, turn over, and turn about the shared axis. For flat sides the offset is the gap |
| Join as | Nothing, fixed, hinge, slider, ball or universal, on the shared axis, with optional limits |

A shaft and a hole suggest a hinge, a ball and a socket suggest a ball joint; anything else suggests aligning only.
Limits count from the aligned position, which is the new joint's zero.

## Guarantees
- The document changes only on apply, as **one undo step** covering the move and the joint.
- A part that already has joints moves together with everything joined to it, so existing joints keep their values.
- An assembly tied to the world, or held by a static part, is never moved. Disabled joints count as joints.
- If both parts are held, or already belong to the same assembly, nothing can move. A joint can still be added when the
  features already line up, which is how a loop is closed.

## Good to know
- Meshes collide as one convex hull unless they were split into convex pieces on import, so a hole may be solid to the
  physics. The joint stops its two parts from colliding with each other. After *aligning only* a pin in such a hole, the
  parts push each other apart on play.
- Surfaces that are neither flat, round nor spherical, and parts above 150,000 faces, use the clicked point and its
  surface direction ("Clicked surface").
- The twist after aligning is whatever the shortest rotation leaves; use Twist to set it.

## In the main window
`MainWindow` creates the tool as `self.mate` with `attach_mate_tool(session, viewport, workspace)`, which docks the card and
connects `viewport.surface_picked`. `acts["mate"]` calls `begin_mate()`.

- Mating, joint creation (`constraint_tool`) and joining with AI (`ai_join`) exclude each other. Starting one ends the
  others: a new picking tool has to do the same, and `begin_mate()` has to end it.
- `flush()` passes the poses through `self.mate.posed(...)`. Without that the preview would be overwritten.
- Esc and Enter reach the tool through `escape()` and `_confirm()`. Choosing another tool or opening a project cancels it.

Signals: `created(constraint id)`, `applied()`, `finished()` (applied or cancelled), `hint_changed(text)`.
Everything on the card can also be set from code: `set_moving("a"|"b")`, `set_line_up("centre"|"clicked"|"keep")`,
`set_offset(m)`, `set_twist(rad)`, `set_flip(bool)`, `set_joint("none"|type)`, `set_limits(lower, upper)`, `apply()`.

Tests: `.venv/bin/python -m pytest tests/test_mate.py tests/test_mate_ui.py`
