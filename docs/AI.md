# AI constraint assistant (`interacti/ai/`)

Optional chat window. The user selects two bodies, describes how they should be joined, and gets either a question or an
editable proposal. Nothing changes until **Apply**, which hands back one ordinary `model.Constraint`. The rest of the app
never needs this package, a network or a key.

## Host API (stable)
```python
from interacti.ai import ConstraintChatDialog, PickedPoint, physics_check

dlg = ConstraintChatDialog(
    scene, body_a_id, body_b_id,      # two different body ids; the scene is snapshotted, never modified
    picks=[PickedPoint(body_id | None, world_point, world_normal | None)],   # optional, metres
    scene_provider=lambda: session.scene,   # optional: Apply is refused if either body changed since the snapshot
    validator=lambda c: physics_check(session.scene, c),   # optional: returns warnings, raises ValueError to block
    parent=window)
dlg.constraint_ready.connect(add_it)  # Signal(object): Constraint, not yet in any scene. Emitted once, by Apply only
dlg.draft_changed.connect(viewport.set_draft_constraint)   # Signal(object): Constraint | None; None when closing
dlg.pick_requested.connect(...)       # Signal(): user wants to click a surface point
dlg.add_pick(body_id, point, normal)  # answer to pick_requested (ignored for bodies other than the two)
dlg.open_chat()                       # show non-modally; keep a reference until `finished`
```
Host duties: keep one dialog at a time, add the constraint as a **single undo step**, and call this only with exactly two
bodies selected. The scene passed in must hold the poses the user sees (stop or commit a running simulation first).

`physics_check(scene, constraint, engine=None) -> list[str]` compiles a *copy* of the scene with the constraint, runs it
for 50 ms and returns warnings (joint pulled apart, sudden jump, new engine warnings). It raises `ValueError` if the scene
does not compile or becomes non-finite. It uses only the documented `PhysicsEngine` methods.

### In the main window
`interacti/ui/ai_join.py` (`AIJoin`, `window.ai_join`) owns everything between the window and the chat. The one action,
`acts["ai_join"]` (Ctrl+J), appears in Insert, in the Connect menu and in the menu of one or two selected parts.
- Without two selected parts it asks for them; plain clicks or Ctrl clicks both work. Away from the start position it offers to
  go back or to keep the current pose.
- "Pick a point" hides the chat until a surface is clicked. Esc returns to the chat.
- Closing keeps the chat, so the same two parts continue it. Deleting a part or opening another file discards it.
- Any other tool that uses `Tool.PICK` or the draft constraint must call `ai_join.close()` when it starts and be cancelled in
  `AIJoin.begin()`, as `constraint_tool` is. While `ai_join.picking` is true, surface clicks belong to the chat.

## Modules
| File | Content |
|---|---|
| `features.py` | anchors found in the geometry: faces, holes, shafts, spheres, nearest region |
| `context.py` | JSON-ready description of the two bodies |
| `proposal.py` | `Proposal` (SI, world space), strict reply parser, `build_constraint`, warnings, `physics_check` |
| `prompts.py` | editable task instructions, fixed output rules, JSON schema |
| `client.py` | request building, HTTPS transport, cancellation, error messages |
| `dialog.py` | the Qt window |

Only `dialog.py` imports Qt. `interacti/ui/mate.py` also uses `body_features` and `world_mesh` from `features.py`.

## Conventions
- The model sees world coordinates in mm. It names anchors by feature id (`A.hole1`) or gives a point; ids are resolved
  here to full precision. Limits, rest and targets carry an explicit unit. Damping, stiffness and force are SI.
- Bodies are joined **where they are now**: coordinate 0 is the current pose for fixed, hinge, slider, ball and universal.
  Spring and distance use two anchors, and their value is the real length.
- Axis = frame +Z. Universal also has a second axis = frame +Y, made perpendicular to the first.
- Features on meshes are detected from triangles. Cylinders need at least 12 sides and about half a turn, and must not blend
  smoothly into a fillet. Meshes above 150 000 triangles only get dimensions and the nearest region.

## Privacy and safety
- Offline until the user ticks "Allow online requests" in that app session. Opening the window sends nothing.
- Every message opens a review window with the full request. The body shown is byte for byte what is sent; only the key is
  hidden. No automatic retries or follow-up requests.
- Sent: the two body names, their dimensions, poses, mass, features and picked points, any joint already between them, the
  instructions and the chat. Never sent: ids, file names or paths, mesh data, other bodies, scene name or notes.
  Path-like body names are reduced to their last part.
- The key comes from the masked field or `OPENROUTER_API_KEY`. It lives in memory until the app closes, and is never written,
  logged or put in the request body. A request whose text contains a key is refused, and server messages are redacted.
- Fixed host over verified TLS. Redirects are refused, proxies are not used, and size and time are limited.
- Replies are untrusted: strict JSON, known fields only, finite numbers, checked ranges, shown as plain text. There are no
  tools and no code execution.
- Custom instructions, model choice and chat are also kept only for the app session.

## Tests
`.venv/bin/python -m pytest tests/test_ai*.py`. HTTP is tested against a loopback server; no test contacts OpenRouter.
