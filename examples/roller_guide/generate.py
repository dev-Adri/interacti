"""Generate the Roller guide demo scenes and their ready-to-open .interacti files.

The mechanism is two free, unmotorised cylindrical rollers (axis Y) joined by a
rigid carriage inside a static rectangular frame.  The top-left roller touches
the top rail and the bottom-right roller touches the bottom rail.

Two variants are written:
  free_carriage.interacti    no world joint: the carriage can drop and rock
  guided_carriage.interacti  an X slider guides the carriage horizontally

No springs and no drives are used.  The guided variant has a tiny 0.05 mm total
geometric preload between the rollers and rails (0.025 mm per rail) so the
contact solver has a positive normal force; a zero-range yaw hinge between the
X guide block and the carriage keeps the carriage from rotating while leaving
the contact normals numerically well posed.

Usage:
  .venv/bin/python examples/roller_guide/generate.py [output_dir]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from interacti.io.project import save_project  # noqa: E402
from interacti.mathx import quat_axis_angle, quat_from_z  # noqa: E402
from interacti.model import Body, Scene  # noqa: E402

# Geometry (metres).  Roller axes are along world +Y; the frame lies in X-Z.
ROLLER_RADIUS = 0.035
ROLLER_WIDTH = 0.070
ROLLER_SPAN_X = 0.20                 # horizontal distance between roller centres
ROLLER_DROP_Z = 0.05                 # left roller is this much higher than right
LEFT_X, RIGHT_X = -0.10, 0.10
BOTTOM_INNER = 0.060                 # nominal inner surface of bottom rail
TOP_INNER = 0.180                    # nominal inner surface of top rail
LEFT_Z = TOP_INNER - ROLLER_RADIUS   # 0.145, touches top rail
RIGHT_Z = BOTTOM_INNER + ROLLER_RADIUS  # 0.095, touches bottom rail
MID_Z = (LEFT_Z + RIGHT_Z) / 2       # 0.120
GUIDED_PRELOAD = 0.00005             # 0.05 mm total, 0.025 mm on each rail

# Frame dimensions.
RAIL_T = 0.018
RAIL_DEPTH = 0.090
INNER_HALF_WIDTH = 0.210
RAIL_LENGTH = 2 * (INNER_HALF_WIDTH + RAIL_T)

Y_FRAME = quat_from_z([0, 1, 0])     # +Z of the frame -> world +Y
X_FRAME = quat_from_z([1, 0, 0])     # +Z of the frame -> world +X

COLOR_RAIL = [0.25, 0.28, 0.32, 1.0]
COLOR_END = [0.36, 0.40, 0.45, 1.0]
COLOR_CARRIAGE = [0.46, 0.55, 0.66, 1.0]
COLOR_GUIDE = [0.32, 0.34, 0.38, 1.0]
COLOR_LEFT = [0.93, 0.64, 0.22, 1.0]     # amber higher-left roller
COLOR_RIGHT = [0.16, 0.60, 0.60, 1.0]    # teal lower-right roller
COLOR_MARK_LEFT = [0.10, 0.12, 0.16, 1.0]   # dark strip on amber
COLOR_MARK_RIGHT = [0.98, 0.96, 0.86, 1.0]  # pale strip on teal


def _box(s: Scene, bid: str, name: str, size, at, color, **kw) -> Body:
    return s.add_body(Body(id=bid, name=name, shape="box", size={axis: float(v) for axis, v in zip("xyz", size, strict=True)},
                           position=[float(v) for v in at], color=list(color), **kw))


def build_scene(guided: bool = False) -> Scene:
    """Build one fresh scene.  guided=False: free carriage; guided=True: X-guided carriage."""
    title = "Roller guide — X-guided carriage" if guided else "Roller guide — free carriage"
    notes = (
        "Two bearing rollers (free, unmotorised hinges about Y) are joined by a rigid carriage inside a static "
        "rectangular frame. The higher left roller touches the top rail and the lower right roller touches the "
        "bottom rail.\n"
        "Press Space to run, then gently drag the carriage left or right and watch the contrasting marker strips. "
        "The guided file adds an X slider so the carriage translates without rocking."
        if guided else
        "Two bearing rollers (free, unmotorised hinges about Y) are joined by a rigid carriage inside a static "
        "rectangular frame. The higher left roller touches the top rail and the lower right roller touches the "
        "bottom rail.\n"
        "Press Space to run: with no slider the carriage rocks and drops onto the bottom rail. Drag the carriage "
        "gently left or right and watch the contrasting marker strips."
    )
    s = Scene(name=title, notes=notes)
    s.world.gravity_enabled = True
    s.world.ground = False
    s.world.timestep = 0.001
    s.world.ground_friction = 0.9

    # Static rectangular frame.  The guided version closes the rail gap by the
    # tiny documented preload (GUIDED_PRELOAD / 2 on each rail).
    inset = GUIDED_PRELOAD / 2 if guided else 0.0
    bottom_inner = BOTTOM_INNER + inset
    top_inner = TOP_INNER - inset
    mid_z = (bottom_inner + top_inner) / 2
    end_height = (top_inner + RAIL_T) - (bottom_inner - RAIL_T)
    rail_kw = {"motion": "static", "friction": 0.9, "restitution": 0.0, "group": "Frame"}
    _box(s, "frame_bottom", "Bottom rail", (RAIL_LENGTH, RAIL_DEPTH, RAIL_T),
         (0.0, 0.0, bottom_inner - RAIL_T / 2), COLOR_RAIL, **rail_kw)
    _box(s, "frame_top", "Top rail", (RAIL_LENGTH, RAIL_DEPTH, RAIL_T),
         (0.0, 0.0, top_inner + RAIL_T / 2), COLOR_RAIL, **rail_kw)
    for sign, bid, label in ((-1, "frame_left", "Left end"), (1, "frame_right", "Right end")):
        _box(s, bid, label, (RAIL_T, RAIL_DEPTH, end_height),
             (sign * (INNER_HALF_WIDTH + RAIL_T / 2), 0.0, mid_z), COLOR_END, **rail_kw)

    # Rigid carriage joining the two roller centres; non-colliding so only the
    # rollers contact the rails.
    bar_angle = math.atan2(ROLLER_DROP_Z, ROLLER_SPAN_X)
    carriage = _box(
        s, "carriage", "Carriage",
        (float((ROLLER_SPAN_X ** 2 + ROLLER_DROP_Z ** 2) ** 0.5), 0.022, 0.016),
        (0.0, 0.0, MID_Z), COLOR_CARRIAGE,
        rotation=quat_axis_angle([0, 1, 0], bar_angle).tolist(),
        mass=0.12, friction=0.5, restitution=0.0, collides=False, group="Carriage",
    )

    # Two cylindrical rollers, local Z along world +Y, each on its own free hinge.
    roller_specs = (
        ("roller_left", "Top-left roller", LEFT_X, LEFT_Z, COLOR_LEFT),
        ("roller_right", "Bottom-right roller", RIGHT_X, RIGHT_Z, COLOR_RIGHT),
    )
    for rid, rname, x, z, color in roller_specs:
        roller = s.add_body(Body(
            id=rid, name=rname, shape="cylinder",
            size={"radius": ROLLER_RADIUS, "length": ROLLER_WIDTH},
            position=[x, 0.0, z], rotation=Y_FRAME.tolist(),
            mass=0.16, friction=0.9, restitution=0.0, color=color, group="Rollers",
        ))
        # Contrasting marker strip fixed to each roller: a thin slab through the
        # diameter that protrudes on both circular faces, so it is visible from
        # either side and rotates with the cylinder.
        mark_color = COLOR_MARK_LEFT if rid == "roller_left" else COLOR_MARK_RIGHT
        marker = s.add_body(Body(
            id=rid.replace("roller", "marker"),
            name=rname.replace("roller", "marker strip"),
            shape="box",
            size={"x": 0.010, "y": ROLLER_WIDTH + 0.006, "z": 2 * ROLLER_RADIUS * 0.78},
            position=[x, 0.0, z], rotation=[1.0, 0.0, 0.0, 0.0],
            mass=0.002, friction=0.5, restitution=0.0, collides=False,
            color=mark_color, group="Markers",
        ))
        s.connect("fixed", roller.id, marker.id, marker.position, name=f"{rname} marker fixed",
                  id=rid.replace("roller", "marker_fixed"), group="Markers")
        # Free, unmotorised hinge about world +Y through the roller axis.
        s.connect("hinge", carriage.id, roller.id, [x, 0.0, z], Y_FRAME,
                  id="hinge_left" if rid == "roller_left" else "hinge_right",
                  name="Top-left bearing" if rid == "roller_left" else "Bottom-right bearing",
                  drive="off", stiffness=0.0, damping=0.0, dry_friction=0.0, limited=False,
                  group="Bearings")

    if guided:
        # An X guide block carries the carriage.  The zero-range yaw hinge locks
        # carriage rotation (relative to its design angle) while MuJoCo still
        # has a rotational DOF through which the rail contact normals can act.
        guide = _box(
            s, "guide_block", "X guide block", (0.034, 0.034, 0.034),
            (0.0, 0.0, MID_Z), COLOR_GUIDE, mass=0.05, collides=False, group="Carriage",
        )
        s.connect("slider", None, guide.id, [0.0, 0.0, MID_Z], X_FRAME,
                  id="slider_x", name="X carriage guide", drive="off", stiffness=0.0, damping=0.0,
                  group="Guide")
        s.connect("hinge", guide.id, carriage.id, [0.0, 0.0, MID_Z], Y_FRAME,
                  id="yaw_lock", name="Zero-yaw guide link", limited=True, lower=0.0, upper=0.0,
                  drive="off", stiffness=0.0, damping=0.0, dry_friction=0.0, group="Guide")

    # Keep the design pose as the Reset pose.
    s.save_reference()
    return s


FILES = {
    False: "free_carriage.interacti",
    True: "guided_carriage.interacti",
}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    out_dir = Path(args[0]).resolve() if args else Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for guided, filename in FILES.items():
        path = out_dir / filename
        save_project(build_scene(guided=guided), path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
