# Interacti — detailed guide

This is the full user guide. For a quick overview, see the [README](../README.md).

A native Linux desktop workbench for multi-body physics experiments. Add simple shapes or import CAD and mesh files, connect
them with joints, press **Space** to turn the simulation on, and pull on the parts while they move. New scenes start with
gravity off, so parts stay where you place them until you turn it on with **Shift+G**.

Interacti is built with Python, Qt and OpenGL, and simulated by [MuJoCo](https://mujoco.org). It runs locally. The only
online feature is an optional AI assistant that is off by default.

> **Not for safety-critical or medical use.** Results are approximations, meant for exploring ideas.

## Install and run

You need:

- Linux with a graphical desktop and OpenGL 3.3
- [`uv`](https://docs.astral.sh/uv/), or Python 3.12 or 3.13 with `venv`
- Internet access for the first run, and about 2 GB of disk space

Interacti is tested with Python 3.12.

From the project folder:

```sh
./run.sh
```

The first run creates a private environment in `.venv` and downloads the libraries. Later runs start directly and work offline.

```sh
./run.sh                          # start with an empty scene and the Start building panel
./run.sh project.interacti        # open a project
./run.sh part.step                # import a CAD or mesh file
./run.sh --empty                  # start with an empty scene (the default)
./run.sh --example four_bar       # open an example
./run.sh --mode simple --theme light
./run.sh --example cradle --seconds 2 --screenshot cradle.png    # save a picture and exit
./run.sh --help
```

If the 3D view cannot start, update your graphics driver, or run `LIBGL_ALWAYS_SOFTWARE=1 ./run.sh` for software rendering.

## First steps

On an ordinary start, Interacti opens with an empty scene and the **Start building** welcome panel. Add a part, import
CAD or a mesh, open an example such as the *Mechanism playground*, or click a project in the **Recent projects** list
(the same list as **File > Open recent**). To try the playground, choose **Open an example** (or start with
`--example playground`): press **Space** to run it, drag a moving part, and press **Home** to go back to the start.
To build something yourself:

1. Press **Ctrl+N** for a new scene, then **A** to add parts.
2. Position them with **M** (move) and **R** (rotate). Press **T** to make a part static, so that it never moves.
3. Press **C** and choose a connection, or **P** to line up a hole, shaft or flat side on two parts and join them there.
4. Select a part or joint to edit it in the **Inspector**.
5. Press **Shift+G** to turn gravity on, **Space** to run and **Ctrl+S** to save.

New scenes start with the simulation **OFF** and gravity **OFF**, so parts float where you build them. Examples turn gravity
on when their mechanisms rely on weight.

## Simulation

The **Simulation** switch in the top bar (or **Space**) turns time on and off.

- **On.** Time runs, the parts move, and dragging a part with the left mouse button pulls it. Pause with **Shift+Space**.
  The simulation stays on, time stops, and a banner offers **Continue** (**Shift+Space**) or **Turn off** (**Space**).
  Press **.** to advance one time step while paused.
- **Off.** Time stands still and the scene is editable. Turning the simulation off leaves every part exactly where it is,
  at rest and ready to edit. If time ran, this is one undoable step. Turning it back on starts from that pose without
  snapping back. Move, rotate and scale handles are available only while it is off. Some commands that place or join
  parts turn the simulation off automatically and keep the pose on screen.
- **Reset and start pose.** **Home** turns the simulation off and puts every part back to its reference pose.
  **Shift+Home** saves the current pose as the new reference without stopping a run.
- **Gravity and collisions.** **Shift+G** turns gravity on or off live, independently of the simulation switch.
  **Shift+C** turns collisions on or off. Gravity is off in new scenes.
- **Mesh motion protection.** While the simulation runs with **Collisions** on, Interacti also compares the visible
  triangles of nearby parts using [FCL](https://github.com/flexible-collision-library/fcl). MuJoCo still handles contacts
  between the simplified collision shapes. The mesh check adds contacts they miss, and shortens a motion that would push
  surfaces too far into each other. It is automatic, so you do not need to open **Inspect clearance** (**I**). It covers
  imported meshes against other parts and the ground. Pairs set not to collide, such as most joined parts, are skipped.
  The built-in hand and exoskeleton have collision shapes that suit them, so the check covers them only against other
  meshes, such as imported parts, not against themselves, each other, basic shapes or the ground. Those in a project saved
  by an older version are still checked against everything.

The mesh check reduces visible pass-through but cannot rule it out:

- Parts that clearly overlap at the start are not separated by it. It begins protecting that pair once they have come apart.
- A small overlap is allowed, normally 0.01 to 0.1 mm plus an allowance for the flat facets of curved surfaces.
- It tests a limited number of positions per time step, so very fast or thin parts can still slip through. A smaller time
  step helps (Engineering mode, World panel).
- Dense meshes in close contact can slow the simulation. If the check fails, Interacti shows a warning and only the
  collision shapes stop parts until the simulation is rebuilt.

**Connections.** These are hinge, slider, ball joint, universal joint, fixed, spring, and rod or rope. Joints can have limits, damping
and drives where the type allows it. Two joints can also be coupled so that one follows the other, like gears or a tendon.
Double-click a joint in the 3D view or the Scene tree to select it and open its details in the **Inspector**, even if the
panel was closed or another tab was showing. Limits can be changed in the Inspector or dragged directly on a selected
joint in the 3D view. Both stay in sync without restarting the simulation.

**Pose panel.** These are sliders and presets that move several driven joints together, as in the hand examples.

**Motion panel.** These are live plots of up to 6 traces, covering about the last two minutes, with CSV export.

## Inspect clearance

**View > Inspect clearance…** (**I**, the button at the bottom right of the 3D view, or the right-click menu of a part) measures
the closest gap between two parts. It is an optional measurement: it never changes the scene or stops a part. The automatic
mesh protection described under [Simulation](#simulation) works without it.

1. Select two parts and open it, or choose them under **First** and **Second**.
2. Set **Minimum** to the smallest gap you accept, in millimetres.
3. Drag a part or run the simulation. The result follows, with a line between the closest points and red triangles where the
   surfaces meet.

| Result | Meaning |
| --- | --- |
| Clear | The gap is at least the minimum |
| Too close | There is a gap, but it is smaller than the minimum |
| Contact | The surfaces touch or overlap, and the check cannot always tell which |
| Overlap | The parts certainly take up the same space |
| Updating… | The parts moved and the new result is not ready. The last one is shown for reference only |

**Exact CAD check** measures the original CAD surfaces once, at the present position. It plays no part in collisions. Pause the simulation first. The result
is dropped as soon as a part moves. It works for basic shapes and for parts from STEP, IGES or BREP files. If a CAD part comes
from an older project, its surfaces were not stored: import the original file again.

Know the limits:

- The live check uses the visible meshes, not the collision shapes. Curved surfaces are made of flat facets, so small gaps
  around shafts and holes can be slightly off. Use the exact check for tight fits.
- During motion it samples positions. A brief contact between two samples can be missed, and large meshes update less often. The
  first check of a very large mesh can pause the window for a moment.
- Only the chosen pair is checked, not the ground or other parts. At most a few hundred triangles are highlighted.
- It is a design aid, not a certified measurement.

## Modes

Modes change which controls are shown, not the physics or your scene.

| Mode | Shortcut | Shows |
| --- | --- | --- |
| Simple | Ctrl+1 | The essentials: build, connect, play |
| Balanced (default) | Ctrl+2 | Common properties and tools |
| Engineering | Ctrl+3 | Every parameter, plots and solver settings |

## Shortcuts

Press **F1** in the app for the full list.

| Simulation | | Tools and building | |
| --- | --- | --- | --- |
| Simulation on / off | Space | Select, move, rotate, scale | V, M, R, S |
| Pause / continue (while on) | Shift+Space | Snap to steps | X |
| Single step (paused) | . | Move joined parts together | J |
| Reset pose (back to start) | Home | Add / connect | A / C |
| Save current pose as start | Shift+Home | Mate parts | P |
| Gravity on / off | Shift+G | Join with AI | Ctrl+J |
| Collisions on / off | Shift+C | | |

| Editing and files | | View | |
| --- | --- | --- | --- |
| Undo / redo | Ctrl+Z / Ctrl+Shift+Z | Frame selection / everything | F / Shift+F |
| Duplicate / delete | Ctrl+D / Del | Front, right, top, isometric | 1, 3, 7, 0 |
| Static / drop to ground | T / End | Hide / show all | H / Shift+H |
| Import CAD or mesh | Ctrl+I | Scene, properties, motion panels | F6, F7, F8 |
| Export GLB | Ctrl+E | Inspect clearance | I |
| | | Cancel / deselect | Esc |

**Mouse.** Click to select, and Ctrl or Shift + click to add to the selection. Double-click a joint to open it in the
Inspector. Drag with the middle or right button (or Alt + left) to orbit, and hold Shift to pan. Scroll to zoom. Right click
for the part or joint menu. While the simulation is on and running, drag a part with the left button to pull it.

## Examples

Open them with **Ctrl+Shift+O** or `--example KEY`. Each opens as an editable scene.

| Key | Example |
| --- | --- |
| `playground` | Slider-crank, hanging mass, pendulum and domino run on one stage |
| `hand` | Articulated hand with pose sliders and grips |
| `exoskeleton` | Elastic cords and linkages that help fingers open. The wrist is fixed by default. Change the `Wrist` joint **Type** to free it |
| `hand_grasp` | A hand grasps, lifts and releases a bar |
| `gripper` | Sprung fingers that adapt to an object |
| `four_bar` | Motor-driven four-bar linkage |
| `slider_crank` | Rotation turned into straight-line motion |
| `double_pendulum` | Chaotic motion from simple parts |
| `suspension` | Three masses that differ only in damping |
| `cradle` | Newton's cradle |
| `limits` | Door, flap, slider and ball joint with end stops |
| `dominoes` | A long domino chain reaction |

**Add > Articulated hand…** inserts a left or right hand, 100 to 260 mm long, into the current scene.

For a complete CAD workflow, follow [examples/README.md](../examples/README.md). It joins a STEP bracket and a GLB lever with a
limited hinge. More files to import are in `examples/imports/`.

## Importing CAD and meshes

Press **Ctrl+I** or drop files onto the window.

| Type | Formats | Unit, if not set by you |
| --- | --- | --- |
| CAD | STEP (`.step`, `.stp`), IGES (`.iges`, `.igs`) | Read from the file |
| CAD | OpenCASCADE BREP (`.brep`) | Millimetres |
| Mesh | glTF 2.0 (`.glb`, `.gltf`), OBJ | Metres, Y up |
| Mesh | 3MF | Read from the file |
| Mesh | STL, PLY, OFF | Millimetres |

- **Wrong size?** STL, OBJ, PLY and OFF do not record a unit. Import again and set **File unit**.
- **CAD becomes a mesh.** Sketches, feature history, parameters and assembly constraints are not imported. Loose surfaces
  outside a solid are ignored in CAD files.
- **Holes in collisions.** With **Precise collisions** on import, a part collides as several convex pieces that keep its holes,
  slots and hollows open, so pegs fit and hooks can catch. It is on by default when you import only CAD files and off when
  mesh files are included, because it takes longer to import and simulate. When it is off, the part collides as one convex
  hull and its holes are filled in. Use **Fit concave shape** in the Inspector to change that later. Very detailed parts are
  approximated, and Interacti warns you if that closes a hole.
- **See what collides.** **View > Show collision shapes** draws the simplified shapes MuJoCo uses over the parts, one colour
  per piece. Use it to check that a hole is open. The automatic mesh check is not drawn. Parts with collisions turned off show no shape.
- **Check the mass.** It is estimated from the volume at 1000 kg/m³, the density of water, whatever the real material.
- **Large meshes are simplified** to about 200,000 triangles per part. Files over 2 GB are refused.
- Draco and meshopt compressed glTF files are not supported.

## Saving and exporting

- **Projects** (`.interacti`) contain the whole scene, including imported meshes, so the original files are no longer needed.
- **GLB export** writes the visible parts in their current pose, without joints or physics. There is no STEP or other CAD export.
- **Crash recovery.** Unsaved changes are copied every 30 seconds. After a crash, Interacti offers to recover them.

## AI assistant (optional)

**Join with AI…** (Ctrl+J) proposes one joint between two parts from your description, such as "the lid opens 110 degrees
around the pin". You can edit every value, and nothing changes until you press **Apply**. It does not create parts or
build whole mechanisms, and its proposals can be wrong.

It needs your own [OpenRouter](https://openrouter.ai) API key, and OpenRouter bills you for usage. On the **Connection** tab,
tick **Allow online requests to OpenRouter**, choose a model, and paste the key or set `OPENROUTER_API_KEY` before starting.

## Privacy

Everything except the AI assistant works on your computer, including simulation, import, mating and saving. For the assistant:

- Online requests are off each time the app starts, and you review the full request before every send.
- **Sent.** The names, sizes, positions, masses and detected features of the two chosen parts, points you picked, joints
  between them, gravity, the instructions and your chat.
- **Not sent.** Mesh data, file paths, other parts, and the scene name or notes.
- Requests go to OpenRouter, which passes them to a model provider. Their privacy terms apply. You can restrict requests to
  providers that do not collect data.
- The key, chat and custom instructions stay in memory until the app closes. They are never saved.

Kept on your computer:

- Settings and recent file paths are in `~/.config/Interacti/`
- Recovery copies are in `~/.local/share/interacti/autosave/`

Projects you share include your notes and the names of imported files.

## Limitations

- Parts are rigid. There is no bending, stress analysis, fluid or heat simulation.
- Joined parts do not collide with each other by default. Joint limits stop the motion, not the shapes.
- Couplings that involve a ball joint, spring or rod are less exact and take time to settle.
- Very stiff springs, very light parts or large mass differences may need a smaller time step (Engineering mode, World panel).
- Heavy scenes can run slower than real time. Imports with more than 300 parts trigger a warning.
- The hand uses average proportions, and the exoskeleton's values are illustrative. Neither is a medical model. In the exoskeleton demo only, the wrist is fixed by default. Select the `Wrist` joint and change its **Type** to use an adjustable wrist.

## Tests

Start Interacti once with `./run.sh` to create the environment, then install the development dependencies and run the suite.

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

The tests open no windows, leave your settings alone and never contact OpenRouter. To check only the user workflows:

```sh
.venv/bin/python -m pytest tests/test_gui_workflows.py       # main window
.venv/bin/python -m pytest tests/test_mixed_assembly.py      # STEP + GLB import, mate, save, simulate
.venv/bin/python -m pytest tests/test_mate_ui.py             # mating with toolbar and mouse
```

## More documentation

[Physics](PHYSICS.md) · [Mating parts](MATING.md) · [AI assistant](AI.md) · [Architecture](ARCHITECTURE.md)

## License

[MIT](../LICENSE). The libraries Interacti uses have their own licences, listed under **Help > About Interacti**.
