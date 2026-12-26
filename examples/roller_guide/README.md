# Roller guide: two bearings on a rigid carriage

![Interacti showing the free roller carriage with two rollers and marker strips inside a static rectangular frame](../../docs/images/rollers.png)

Two free, unmotorised cylindrical rollers (axis **Y**) are joined by a rigid carriage inside a
static rectangular box frame. The higher **left** roller touches the **top** rail; the lower
**right** roller touches the **bottom** rail. Contrasting marker strips fixed to each roller make
rotation easy to see. There are no springs, distance links or drives; both bearings are free hinges.

Ready-to-open projects:

- `free_carriage.interacti` — no world joint: the carriage has real vertical play and rocks.
- `guided_carriage.interacti` — adds an **X slider** for horizontal translation.

```sh
./run.sh examples/roller_guide/free_carriage.interacti
./run.sh examples/roller_guide/guided_carriage.interacti
.venv/bin/python examples/roller_guide/generate.py   # regenerate both .interacti files
.venv/bin/python -m pytest tests/test_roller_guide.py
```

Press **Space** to run, then gently drag the carriage left/right with the mouse. Press **Home** to
reset to the design pose.

## What the engine measures

With the camera's default view and gravity on (`timestep` = 1 ms; deterministic `step_once` drags of
30–40 mm over 0.4 s with a short hold and settle):

| Measurement | Free carriage | X-guided carriage |
| --- | --- | --- |
| Design-pose contact | tangent to top and bottom rails | 0.025 mm overlap per rail (0.05 mm total preload) |
| Settled carriage height | drops from 0.120 m to 0.095 m (≈ 25 mm) | stays at 0.120 m |
| Settled rocking | yaw changes by ≈ 0.245 rad (14.0°) onto bottom rail | yaw deviation ≈ 0.00015 rad |
| Settled contact | both rollers on bottom rail; top contact lost | both contacts active, ≈ 4.45 N reported per contact point |
| Drag +30 mm / +40 mm | carriage +30.1 mm; both bearings +0.861 rad (same direction) | carriage +40.15 mm; left bearing −1.147 rad, right bearing +1.147 rad (opposite) |
| Rolling check | +dx/R = 0.857 rad, matches both rollers | ±dx/R = ±1.143 rad, matches opposite signs |
| Drag back left | both angles reverse | both angle signs reverse |

`R = 35 mm`. The guided carriage stays at constant height because the X slider constrains its other
axes; that is an idealised constraint, **not** evidence that the real frame has no clearance. The
free file is the one showing the actual vertical drop and rocking.

**Guided variant details:** the rails close by a tiny documented 0.05 mm total geometric preload
(0.025 mm per rail) so the contacts have positive normal force. This simulated guide preload is a
numerical aid, not validation that a physical frame would have no play. The X slider is on a small guide
block linked to the carriage by a zero-range yaw hinge (`lower = upper = 0`); this locks carriage
rotation while leaving a rotational degree of freedom through which the rail contact normals can
act in MuJoCo. Above measurements are produced by `tests/test_roller_guide.py`.
