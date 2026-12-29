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
  <a href="#appimage-linux-x86_64">AppImage</a> ·
  <a href="#documentation">Docs</a>
</p>

Interacti is built with Python, Qt and OpenGL, and simulated by [MuJoCo](https://mujoco.org). It runs locally, and its optional AI assistant is off by default.

> **Not for safety-critical or medical use.** Results are approximations, meant for exploring ideas.

![Interacti showing the Mechanism playground with a slider-crank, spring mass, pendulum and domino run](docs/images/playground.png)

## What you can do

- Add simple shapes, insert an articulated hand, or import CAD and mesh files.
- Connect parts with hinges, sliders, ball and universal joints, fixed joints, springs, rods and ropes. Add limits, damping and drives where supported.
- Simulate contacts with MuJoCo, plus an automatic FCL check that helps keep visible meshes from passing through each other while **Simulation** and **Collisions** are on. See [how it works and its limits](docs/guide.md#simulation).
- Measure the gap between two parts with the optional **Inspect clearance** tool (**I**), including a one-time exact check for CAD parts.
- Edit scenes visually, use pose sliders and presets, and plot live motion traces.
- Open editable examples, including the Mechanism playground and the passive finger exoskeleton.
- Work offline except when you explicitly allow the optional AI assistant to send a request.

## Quick setup (Linux)

You need Linux with a graphical desktop and OpenGL 3.3, plus [`uv`](https://docs.astral.sh/uv/) or Python 3.12 or 3.13 with `venv`. Interacti is tested with Python 3.12. The first run needs internet access and about 2 GB of disk space.

```sh
./run.sh
```

The first run creates a private `.venv` and downloads the libraries. Later runs start directly and work offline.

Interacti starts with an empty scene and the **Start building** welcome panel. From there you can add a part, import CAD, open an example, or click a recent project. It also supports opening a project, importing a part or starting from a preset directly from the command line.

```sh
./run.sh project.interacti        # open a project
./run.sh part.step                # import a CAD or mesh file
./run.sh --empty                  # start with an empty scene (the default)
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

1. Start Interacti to see the **Start building** welcome panel on a new empty scene. Pick **Open an example** to try the *Mechanism playground*, choose a recent project, or press **Ctrl+N** for a new scene.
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
- The automatic mesh check reduces pass-through but does not guarantee against it. Parts that overlap at the start and very fast or thin parts can still pass through, small overlaps are tolerated, and dense meshes can slow the simulation.
- Couplings involving a ball joint, spring or rod are less exact and take time to settle.
- Very stiff springs, very light parts or large mass differences may need a smaller time step (Engineering mode, World panel).
- Heavy scenes can run slower than real time. Imports with more than 300 parts trigger a warning.
- The hand uses average proportions, and the exoskeleton's values are illustrative. Neither is a medical model.

## AppImage (Linux x86_64)

Build a self-contained AppImage without sudo and without touching the source checkout.

```sh
./build-appimage.sh                 # writes dist/Interacti-0.2.0-x86_64.AppImage + .sha256
./build-appimage.sh --help          # options, build requirements, overrides
./build-appimage.sh --version 0.2.0 --no-smoke
```

The builder needs `uv`, `mksquashfs` (from `squashfs-tools`), `curl`, `sha256sum`, `timeout`, `ldd` and `realpath`. Network access is used only to fetch the pinned official [AppImage type2-runtime](https://github.com/AppImage/type2-runtime) (verified against a hard-coded SHA-256 from its official GitHub release), an existing uv-managed portable CPython 3.12 if missing, and wheels through `uv`. Dependencies are installed from `requirements.txt` into a clean staging environment, then bundled with the portable CPython, application sources, examples, docs, desktop entry/icon and third-party licence metadata. Build caches are removed and reproducible hash-based bytecode is precompiled for the application, CPython standard library and the selected startup/physics dependencies (`trimesh`, `networkx`, `numpy`, `scipy`, `mujoco` and `OpenGL`); unrelated bundled packages such as Qt and OCP/VTK stay uncompiled, and all `.py` sources remain in place.

Run without FUSE (extracts to a temporary directory first).

```sh
./dist/Interacti-0.2.0-x86_64.AppImage --appimage-extract-and-run --help
./dist/Interacti-0.2.0-x86_64.AppImage --appimage-extract-and-run part.step
(cd dist && sha256sum -c Interacti-0.2.0-x86_64.AppImage.sha256)
```

### Optional desktop entry (per user, no sudo)

Register the current AppImage for the current user and install its embedded logo:

```sh
./dist/Interacti-0.2.0-x86_64.AppImage --install-desktop
# Also works without FUSE:
./dist/Interacti-0.2.0-x86_64.AppImage --appimage-extract-and-run --install-desktop
```

This writes `${XDG_DATA_HOME:-~/.local/share}/applications/interacti.desktop` (with the AppImage path safely quoted, including spaces and special characters) and `${XDG_DATA_HOME:-~/.local/share}/icons/hicolor/512x512/apps/interacti.png`. It never uses root or sudo, and it refuses to overwrite unrelated or customized desktop entries or a different existing icon. Re-running it from the same location is idempotent; moving the AppImage and re-running updates the managed entry. Anything else must be removed or edited manually.

The build runs repeatable headless smoke checks from a temporary directory outside the repository. The checks cover `--help`, a screenshot of the playground example, and a STEP import using the bundled CAD `_worker.py` via `sys.executable -I`. Use `--no-smoke` to skip them.

**Limitations.** Linux x86_64 only. It needs the host's graphics driver, OpenGL 3.3, and X11/Wayland/glibc libraries (system graphics libraries are not bundled). FUSE is optional, not required when using `--appimage-extract-and-run`. The image is not code-signed and has no auto-updater. The optional OpenRouter AI assistant still needs network access and the user's own key. The repo `.venv`, tests, development dependencies, caches and secrets are intentionally excluded. Desktop-entry/file-manager icons depend on the desktop environment: icon caches or menus may need a logout/login, `update-desktop-database`, or an icon-cache refresh to show the logo or new entry, and some file managers ignore per-user icon themes or cache icons indefinitely. The desktop entry launches the AppImage directly, so regular FUSE support is needed for that launcher (otherwise invoke the AppImage with `--appimage-extract-and-run`). Moving or deleting the AppImage breaks the registered launcher until `--install-desktop` is run again.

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
