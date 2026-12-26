<p align="center">
  <img src="docs/images/interacti.png" width="144" alt="Interacti logo">
</p>

<h1 align="center">Interacti</h1>

<p align="center"><strong>A native Linux desktop workbench for multi-body physics experiments.</strong><br>
Build or import parts, connect them with joints, press <strong>Space</strong> to simulate, and drag parts while they move.</p>

<p align="center">
  <a href="#quick-setup-linux">Setup</a> ·
  <a href="#new-user-workflow">Workflow</a> ·
  <a href="#examples-and-cad">Examples</a> ·
  <a href="docs/guide.md">User guide</a> ·
  <a href="#documentation">Docs</a>
</p>

Interacti is built with Python, Qt and OpenGL, and simulated by [MuJoCo](https://mujoco.org). It runs locally, and its optional AI assistant is off by default.

> **Not for safety-critical or medical use.** Results are approximations, meant for exploring ideas.

![Interacti showing the Mechanism playground with a slider-crank, spring mass, pendulum and domino run](docs/images/playground.png)

## What you can do

- Add simple shapes, insert an articulated hand, or import CAD and mesh files.
- Connect parts with hinges, sliders, ball and universal joints, fixed joints, springs, rods and ropes. Add limits, damping and drives where supported.
- Edit scenes visually, use pose sliders and presets, and plot live motion traces.
- Open editable examples, including the Mechanism playground and the passive finger exoskeleton.
- Work offline except when you explicitly allow the optional AI assistant to send a request.

## Quick setup (Linux)

You need Linux with a graphical desktop and OpenGL 3.3, plus [`uv`](https://docs.astral.sh/uv/) or Python 3.12 or 3.13 with `venv`. Interacti is tested with Python 3.12. The first run needs internet access and about 2 GB of disk space.

```sh
./run.sh
```

The first run creates a private `.venv` and downloads the libraries. Later runs start directly and work offline.

Open a project, import a part or start from a preset.

```sh
./run.sh project.interacti        # open a project
./run.sh part.step                # import a CAD or mesh file
./run.sh --empty                  # start with an empty scene
./run.sh --example playground     # open an example
./run.sh --example exoskeleton    # open the finger exoskeleton example
./run.sh --mode simple --theme light
./run.sh --help
```

If the 3D view cannot start, update your graphics driver, or try software rendering.

```sh
LIBGL_ALWAYS_SOFTWARE=1 ./run.sh
```

## New user workflow

1. Start Interacti and open the *Mechanism playground* example, or press **Ctrl+N** for a new scene.
2. Add parts with **A**. Move and rotate them with **M** and **R**, and press **T** to make a part static.
3. Connect parts with **C**, or use **P** to mate a hole, shaft or flat side on two parts.
4. Select a part or joint in the 3D view or Scene tree to edit it in the **Inspector**. Double-click a joint to open its details. Drag limit handles directly on a selected joint in the 3D view. The Inspector and handles stay in sync without restarting.
5. New scenes start with simulation **OFF** and gravity **OFF** so parts stay where you place them. Press **Shift+G** to turn gravity on, **Space** to run, and **Ctrl+S** to save.
6. Turn the simulation off to edit the resting pose on screen. **Home** resets to the start pose.

## Adjust a joint

![Direct limit editing on the Index PIP joint, with the selected joint's limit knobs and the Limits panel in the Inspector](docs/images/limits.png)

Select a joint in the 3D view or Scene tree, or double-click it to select it and open its details in the **Inspector**. With a transform tool active (**M**, **R** or **S**), drag the limit knobs, arc ends, rail or cone directly in the 3D view. Changes update the Inspector live. Limit drag knobs appear only for the selected joint. Hold **Shift** while dragging to snap (15° or 1 mm by default, or the chosen **Snap size**). Press **Esc** to cancel a drag. In crowded scenes only the selection's joints are drawn. Enable **View > Show > Show all joints** to show them all.

## Examples and CAD

Open examples with **Ctrl+Shift+O** or `--example KEY`. Each opens as an editable scene. The [mixed CAD and mesh walkthrough](examples/README.md) joins a STEP bracket and a GLB lever with a limited hinge.

| Key | Example |
| --- | --- |
| `playground` | Slider-crank, hanging mass, pendulum and domino run on one stage |
| `hand` | Articulated hand with pose sliders and grips |
| `exoskeleton` | Elastic cords and linkages that help fingers open. The wrist is fixed by default in this demo. Select the `Wrist` joint and change its **Type** to make it adjustable |
| `hand_grasp` | A hand grasps, lifts and releases a bar |
| `gripper` | Sprung fingers that adapt to an object |
| `four_bar` | Motor-driven four-bar linkage |
| `slider_crank` | Rotation turned into straight-line motion |
| `double_pendulum` | Chaotic motion from simple parts |
| `suspension` | Three masses that differ only in damping |
| `cradle` | Newton's cradle |
| `limits` | Door, flap, slider and ball joint with end stops |
| `dominoes` | A long domino chain reaction |

### Passive finger exoskeleton

![Interacti showing the passive finger exoskeleton over a hand](docs/images/exoskeleton.png)

Elastic cords and linkages help the fingers open. Open it with `./run.sh --example exoskeleton` or choose it from the examples list.

Import CAD and meshes with **Ctrl+I** or by dropping files onto the window. Supported formats include STEP, IGES, BREP, glTF/GLB, OBJ, 3MF, STL, PLY and OFF. CAD becomes a mesh. Sketches, feature history and assembly constraints are not imported. See the [Roller guide](examples/roller_guide/) for the new roller examples.

## Documentation

- [Detailed user guide](docs/guide.md) — full controls, simulation, shortcuts, examples, import, saving and export details
- [Physics](docs/PHYSICS.md)
- [Mating parts](docs/MATING.md)
- [AI assistant](docs/AI.md)
- [Architecture](docs/ARCHITECTURE.md)
- [examples/README.md](examples/README.md) — complete CAD workflow
- [Contributors](CONTRIBUTORS.md)

## AI assistant (optional) and privacy

Everything except the AI assistant works locally on your computer, including simulation, import, mating and saving. The assistant is off by default and uses your own [OpenRouter](https://openrouter.ai) API key. OpenRouter bills you for usage. Nothing changes until you press **Apply**.

- Online requests are off each time the app starts, and you review the full request before every send.
- **Sent.** Names, sizes, positions, masses and detected features of the two chosen parts, picked points, joints between them, gravity, instructions and chat.
- **Not sent.** Mesh data, file paths, other parts, scene name or notes.
- Requests go to OpenRouter, which passes them to a model provider. Their privacy terms apply. You can restrict requests to providers that do not collect data.
- The key, chat and custom instructions stay in memory until the app closes and are never saved.

Kept on your computer.

- Settings and recent file paths are in `~/.config/Interacti/`
- Recovery copies are in `~/.local/share/interacti/autosave/`

## Limitations

- Parts are rigid. There is no bending, stress analysis, fluid or heat simulation.
- Joined parts do not collide with each other by default. Joint limits stop motion, not shapes.
- Couplings involving a ball joint, spring or rod are less exact and take time to settle.
- Very stiff springs, very light parts or large mass differences may need a smaller time step (Engineering mode, World panel).
- Heavy scenes can run slower than real time. Imports with more than 300 parts trigger a warning.
- The hand uses average proportions, and the exoskeleton's values are illustrative. Neither is a medical model.

## Tests

Create the environment once with `./run.sh`, then install development dependencies and run the suite.

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

Tests open no windows, leave your settings alone and never contact OpenRouter. Focused workflow checks follow.

```sh
.venv/bin/python -m pytest tests/test_gui_workflows.py       # main window
.venv/bin/python -m pytest tests/test_mixed_assembly.py      # STEP + GLB import, mate, save, simulate
.venv/bin/python -m pytest tests/test_mate_ui.py             # mating with toolbar and mouse
```

## License

[MIT](LICENSE). The libraries Interacti uses have their own licences, listed under **Help > About Interacti**.
