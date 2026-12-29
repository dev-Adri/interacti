"""An articulated right or left hand made of ordinary bodies, joints, couplings and pose controls.

Approximate sources (rounded; population averages, not a model of any individual):
* Phalanx and thumb metacarpal lengths and finger-tip pulp: Buryanov & Kotiuk, "Proportions of Hand Segments",
  Int. J. Morphol. 28(3), 2010. Their bone lengths add up to a hand of about 190 mm.
* Breadths and overall proportions: consistent with Greiner, "Hand Anthropometry of U.S. Army Personnel", 1991.
* Total hand mass of about 0.4 kg: de Leva, J. Biomech. 29(9), 1996 (0.6 % of body mass).
* Joint ranges: rounded from the usual AAOS clinical "normal range of motion" figures.
Joint torques are deliberately far below human maximum strength.

Hand frame while building, in millimetres for a 190 mm hand: origin at the wrist centre, +X towards the fingertips,
+Y towards the thumb, +Z out of the back of the hand. The left hand is the exact mirror image in Y.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from ..mathx import mat_to_quat, quat_axis_angle, quat_to_mat
from ..model import Body, Coupling, PoseControl, Scene
from ._build import (DARK, GREY, SKIN, apply_preset, blend, convex, ellipsoid, frame, mesh_body, round_cone,
                     star_mesh, unit)

BASE_LENGTH = 190.0
HAND_MASS = 0.40                  # kg at 190 mm; scales with volume
WRIST_HEIGHT = 0.27               # m above the ground
DIP_RATIO = 0.67
FINGERS = {
    # knuckle position, splay (deg, + towards thumb), phalanx lengths, pulp, joint radii (MCP, PIP, DIP, tip)
    "Index": ((95.0, 30.0, 0.0), 3.5, (39.8, 22.4, 15.8), 3.8, (9.7, 9.0, 7.9, 6.7)),
    "Middle": ((97.7, 9.5, 2.5), 0.5, (44.6, 26.3, 17.4), 4.0, (9.8, 9.2, 8.1, 6.9)),
    "Ring": ((91.5, -11.0, 0.5), -3.0, (41.4, 25.7, 17.3), 4.0, (9.4, 8.6, 7.6, 6.5)),
    "Little": ((82.5, -29.5, -4.0), -7.5, (32.7, 18.1, 16.0), 3.7, (8.3, 7.5, 6.7, 5.7)),
}
THUMB_LENGTHS = (46.2, 31.6, 21.7)
THUMB_PULP = 5.7
THUMB_RADII = (12.5, 10.6, 9.8, 7.6)
THUMB_BASE = (20.0, 22.0, -8.0)
THUMB_DIRECTION = (0.74, 0.64, -0.22)
THUMB_PAD = (0.30, -0.90, -0.10)          # where the thumb pad faces with the thumb out to the side
THUMB_OPPOSITION_AXIS = (-0.97, -0.10, 0.10)   # swings the thumb down and across, pronating it

# degrees: limits, stiffness N.m/rad, torque ceiling N.m, damping N.m.s/rad
JOINTS = {
    "Wrist": ((-70, 75), (-20, 35), 18.0, 5.0, 1.4),
    "MCP": ((-20, 90), (-20, 20), 1.6, 0.45, 0.13),
    "PIP": ((0, 105), None, 1.0, 0.28, 0.07),
    "DIP": ((-5, 75), None, 0.0, 0.0, 0.008),
    "Thumb CMC": ((-15, 80), (-30, 40), 2.4, 0.70, 0.20),
    "Thumb MCP": ((0, 55), None, 1.4, 0.40, 0.10),
    "Thumb IP": ((-10, 80), None, 0.9, 0.28, 0.06),
}
SPREAD = {"Index": 13.0, "Middle": 1.5, "Ring": -9.0, "Little": -15.0}
NOTES = ("Articulated hand. Open the Pose panel and try the presets, or move one finger at a time. With Simulation on, "
         "drag a fingertip: the drives give way and keep the new pose after you release it.\n"
         "The 'Knuckles (all)' slider sets the same knuckle joints as the finger curls; whichever you move last wins.\n"
         "Dimensions, masses, joint ranges and torques are approximate population averages. "
         "This is not medical or safety advice.")


# -- shapes (millimetres) -----------------------------------------------------------------------------

def _phalanx(length, r0, r1, thumb=False):
    a, b = np.array([-length / 2, 0, 0]), np.array([length / 2, 0, 0])
    waist = 0.965 * (r0 + r1) / 2

    def sdf(p):
        body = blend(3.0, round_cone(p, a, a * 0.1, r0, waist, 0.94), round_cone(p, b * 0.1, b, waist, r1, 0.94))
        pad = ellipsoid(p, [0.0, 0, -0.16 * waist], [length * 0.55, waist * 0.90, waist * 0.90])
        return blend(3.0, body, pad)
    return star_mesh(sdf, np.zeros(3), (length / 2 + r0, r0, r0), 4)


def _tip(length, pulp, r0, r1):
    a = np.array([-length / 2, 0, 0])
    end = length / 2 + pulp
    b = np.array([end - r1, 0, -0.4])

    def sdf(p):
        core = round_cone(p, a, b, r0, r1, 0.86)
        pad = ellipsoid(p, [end - 1.35 * r1, 0, -0.30 * r1], [1.25 * r1, 0.98 * r1, 0.86 * r1])
        skin = blend(2.5, core, pad)
        # A nail plate: a slightly raised rounded rectangle on the back of the tip.
        nx = (p[:, 0] - (end - 1.05 * r1)) / (0.92 * r1)
        ny = p[:, 1] / (0.74 * r1)
        edge = (np.abs(nx) ** 3.2 + np.abs(ny) ** 3.2) ** (1 / 3.2)
        plate = np.clip((1.0 - edge) / 0.22, 0, 1) * (p[:, 2] > 0)
        groove = np.exp(-((edge - 1.08) / 0.12) ** 2) * (p[:, 2] > 0)
        return skin - 0.42 * plate + 0.22 * groove
    return star_mesh(sdf, np.zeros(3), (length / 2 + r0, r0, r0), 5)


def _thumb_metacarpal(length, r0, r1):
    a, b = np.array([-length / 2, 0, 0]), np.array([length / 2, 0, 0])

    def sdf(p):
        bone = round_cone(p, a, b, r0, r1, 0.95)
        thenar = ellipsoid(p, [-5, -1.5, -6.0], [length * 0.50, 12.5, 11.0])
        return blend(7.0, bone, thenar)
    return star_mesh(sdf, np.zeros(3), (length / 2 + r0, r0, r0), 4)


def _palm():
    heads = [np.array(f[0]) for f in FINGERS.values()]
    radii = [f[4][0] for f in FINGERS.values()]
    bases = [(14, 13, 0), (12, 5, 1.5), (12, -5, 1), (14, -13, -1)]

    def sdf(p):
        rays = [round_cone(p, base, head + [0.5, 0, -1.2], 13.0, r + 1.5, 1.0)
                for base, head, r in zip(bases, heads, radii)]
        # Flesh at the finger roots, thumb side and little-finger side; the hollow in between is the palmar arch.
        roots = round_cone(p, [98, 25, -3.5], [86, -25, -6.5], 9.5, 8.5)
        hollow = ellipsoid(p, [56, -1, -4.5], [44, 32, 10.5])
        wrist = round_cone(p, [0, -10.5, 0], [0, 10.5, 0], 15.5, 15.5, 1.0)
        thenar = round_cone(p, [17, 13, -8], [48, 22, -7], 12.5, 9.5)
        hypothenar = round_cone(p, [17, -15, -7], [62, -28, -8], 12.0, 10.5)
        return blend(9.0, blend(7.0, *rays), roots, hollow, wrist, thenar, hypothenar)
    return star_mesh(sdf, np.array([50.0, 0, -1.0]), (60, 42, 20), 5)


def _forearm():
    def sdf(p):
        arm = blend(9.0, round_cone(p, [-2, 10, 0], [-120, 15, -2], 15.0, 23, 0.98),
                    round_cone(p, [-2, -10, 0], [-120, -14, -2], 15.0, 22, 0.98))
        arm = blend(9.0, arm, round_cone(p, [-2, 0, 0], [-120, 0, -1], 15.5, 23.5, 0.98))
        cut, k = -(p[:, 0] + 108), 12.0        # a softly rounded flat end
        h = np.clip(0.5 - 0.5 * (arm - cut) / k, 0, 1)
        return arm + h * (cut - arm) + k * h * (1 - h)
    return star_mesh(sdf, np.array([-55.0, 0, 0]), (60, 32, 24), 5)


@lru_cache(maxsize=1)
def _shapes():
    """name -> (vertices, faces, hulls) in millimetres, right hand."""
    out = {"Palm": _palm(), "Forearm": _forearm(), "Thumb metacarpal": _thumb_metacarpal(
        THUMB_LENGTHS[0], *THUMB_RADII[:2])}
    for name, (_, _, (p, m, d), pulp, r) in FINGERS.items():
        out[f"{name} proximal"] = _phalanx(p, 0.96 * r[0], r[1])
        out[f"{name} middle"] = _phalanx(m, 0.96 * r[1], r[2])
        out[f"{name} distal"] = _tip(d, pulp, 0.96 * r[2], r[3])
    out["Thumb proximal"] = _phalanx(THUMB_LENGTHS[1], 0.96 * THUMB_RADII[1], THUMB_RADII[2])
    out["Thumb distal"] = _tip(THUMB_LENGTHS[2], THUMB_PULP, 0.96 * THUMB_RADII[2], THUMB_RADII[3])
    result = {}
    for name, (v, f) in out.items():
        if name == "Palm":                    # several convex pieces keep the hollow of the palm
            cuts = [-60, -21, -1, 20, 60]
            hulls = [convex(v[(v[:, 1] >= lo - 1) & (v[:, 1] <= hi + 1)][::3]) for lo, hi in zip(cuts, cuts[1:])]
        else:
            hulls = [convex(v[:642])]         # the first icosphere levels: an even, lighter subset
        result[name] = (v, f, hulls)
    return result


def _volume(v, f):
    t = v[f]
    return abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6


# -- assembly -------------------------------------------------------------------------------------------

def build_hand(side: str = "right", length: float = 0.19) -> Scene:
    """The whole hand on a small stand. `length` is wrist centre to middle fingertip in metres."""
    if side not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'")
    if not 0.05 <= length <= 1.0:
        raise ValueError("length must be between 0.05 and 1.0 m")
    size = length / BASE_LENGTH           # metres per model millimetre
    ratio = length / 0.19
    strength = ratio ** 4                 # weight times lever arm
    mirror = np.diag([1.0, 1.0 if side == "right" else -1.0, 1.0])
    origin = np.array([-0.45 * length, 0.0, WRIST_HEIGHT * max(ratio, 0.4)])
    scene = Scene(name=f"{side.capitalize()} hand", notes=NOTES)
    shapes = _shapes()
    volume = sum(_volume(v, f) for n, (v, f, _) in shapes.items() if n != "Forearm")
    ids: dict[str, str] = {}

    def world(p):
        return (origin + mirror @ np.asarray(p, float) * size).tolist()

    def part(name, position, rotation, group, **kw):
        v, f, hulls = shapes[name]
        flip = side == "left"

        def local(points, faces):
            return points @ mirror * size, faces[:, ::-1] if flip else faces
        body = mesh_body(scene, name, *local(v, f), [local(*h) for h in hulls], position=world(position),
                         rotation=mat_to_quat(mirror @ rotation @ mirror).tolist(), color=list(SKIN), group=group,
                         mass=max(HAND_MASS * ratio ** 3 * _volume(v, f) / volume, 1e-5), friction=0.9,
                         restitution=0.0, **kw)
        scene.assets[body.asset].trust_hulls = True
        ids[name] = body.id
        return body

    def joint(name, kind, a, b, position, rotation, group, spec=None):
        lim, lim2, gain, cap, damping = JOINTS[spec or name]
        # Rotation axes are pseudovectors, so a mirrored frame keeps the same signs for flexion on both hands.
        rot = rotation if side == "right" else -mirror @ rotation
        kw = dict(limited=True, lower=np.radians(lim[0]), upper=np.radians(lim[1]), damping=damping * strength)
        if lim2:
            kw.update(limited2=True, lower2=np.radians(lim2[0]), upper2=np.radians(lim2[1]))
        if gain:
            kw.update(drive="position", drive_gain=gain * strength, drive_max=cap * strength)
        return scene.connect(kind, ids[a], ids[b], world(position), mat_to_quat(rot), name=name, group=group, **kw)

    eye = np.eye(3)
    part("Forearm", (0, 0, 0), eye, "Hand/Wrist", motion="static")
    part("Palm", (0, 0, 0), eye, "Hand/Palm")
    wrist = joint("Wrist", "universal", "Forearm", "Palm", (0, 0, 0), frame([0, 1, 0], [0, 0, -1]), "Hand/Wrist")

    # Fingers. Positive MCP flexion curls towards the palm; positive MCP side motion is towards the thumb.
    joints: dict[str, object] = {}
    for finger, (knuckle, splay, lengths, _, _) in FINGERS.items():
        turn = quat_to_mat(quat_axis_angle([0, 0, 1], np.radians(splay)))
        # The knuckle arc: outer fingers are rolled slightly so that they close towards the base of the thumb.
        roll = {"Index": 3, "Middle": 0, "Ring": -4, "Little": -9}[finger]
        rot = turn @ quat_to_mat(quat_axis_angle([1, 0, 0], np.radians(-roll)))
        along, hinge, back = rot[:, 0], rot[:, 1], rot[:, 2]
        group, start, parent = f"Hand/{finger}", np.array(knuckle), "Palm"
        for seg, jname, seg_length in zip(("proximal", "middle", "distal"), ("MCP", "PIP", "DIP"), lengths):
            name = f"{finger} {seg}"
            part(name, start + along * seg_length / 2, rot, group)
            joints[f"{finger} {jname}"] = joint(
                f"{finger} {jname}", "universal" if jname == "MCP" else "hinge", parent, name, start,
                frame(hinge, back), group, jname)
            start, parent = start + along * seg_length, name
        pip, dip = joints[f"{finger} PIP"], joints[f"{finger} DIP"]
        k = Coupling(name=f"{finger} DIP follows PIP", leader=pip.id, follower=dip.id, ratio=DIP_RATIO)
        scene.couplings[k.id] = k

    # Thumb: the saddle joint first swings about an oblique axis (opposition), then flexes.
    along = unit(THUMB_DIRECTION)
    pad = np.array(THUMB_PAD)
    pad = unit(pad - along * (pad @ along))
    hinge = np.cross(along, pad)
    rot = np.column_stack([along, hinge, -pad])
    start, parent = np.array(THUMB_BASE), "Palm"
    for seg, jname, seg_length in zip(("metacarpal", "proximal", "distal"), ("CMC", "MCP", "IP"), THUMB_LENGTHS):
        name, jn = f"Thumb {seg}", f"Thumb {jname}"
        part(name, start + along * seg_length / 2, rot, "Hand/Thumb")
        axes = frame(THUMB_OPPOSITION_AXIS, hinge) if jname == "CMC" else frame(hinge, -pad)
        joints[jn] = joint(jn, "universal" if jname == "CMC" else "hinge", parent, name, start, axes, "Hand/Thumb")
        start, parent = start + along * seg_length, name

    # Flesh that overlaps by design; everything else in the hand can touch.
    for a, b in (("Forearm", "Thumb metacarpal"), ("Palm", "Thumb proximal"),
                 ("Thumb metacarpal", "Index proximal")):
        scene.exclusions.append([ids[a], ids[b]])

    # A quiet stand, clear of the fingers.
    floor = origin[2]
    for name, shape, dims, x, z in (
            ("Stand base", "cylinder", {"radius": 55 * size, "length": 10 * size}, -82, 5 * size),
            ("Stand post", "cylinder", {"radius": 9 * size, "length": floor - 25 * size}, -82, (floor - 25 * size) / 2 + 5 * size)):
        scene.add_body(Body(name=name, shape=shape, size=dims, position=[origin[0] + x * size, 0.0, z],
                            motion="static", color=list(GREY if "post" in name else DARK), group="Hand/Stand"))

    _controls(scene, joints, wrist)
    apply_preset(scene, "Relaxed", move=True)
    return scene


def _controls(scene: Scene, joints: dict, wrist) -> None:
    ids = {}

    def control(name, lo, hi, *channels):
        c = PoseControl(name=name, group="Hand", minimum=lo, maximum=hi, channels=[
            {"constraint": j.id, "axis": axis, "at0": float(np.radians(a)), "at1": float(np.radians(b))}
            for j, axis, a, b in channels])
        scene.controls[c.id] = c
        ids[name] = c.id

    for f in FINGERS:
        control(f"{f} curl", 0, 1, (joints[f"{f} MCP"], 0, 0, 85), (joints[f"{f} PIP"], 0, 2, 100))
    control("Knuckles (all)", 0, 1, *((joints[f"{f} MCP"], 0, 0, 85) for f in FINGERS))
    control("Finger spread", 0, 1, *((joints[f"{f} MCP"], 1, 0, SPREAD[f]) for f in FINGERS))
    control("Thumb opposition", 0, 1, (joints["Thumb CMC"], 0, -8, 78))
    control("Thumb curl", 0, 1, (joints["Thumb CMC"], 1, -18, -8), (joints["Thumb MCP"], 0, 3, 52),
            (joints["Thumb IP"], 0, 0, 62))
    control("Wrist flexion", -60, 65, (wrist, 0, -60, 65))
    control("Wrist deviation", -18, 32, (wrist, 1, -18, 32))

    def preset(name, curls, spread, opposition, thumb, flexion, deviation=0.0, knuckles=None):
        values = {ids[f"{f} curl"]: float(c) for f, c in zip(FINGERS, curls)}
        if knuckles is not None:
            values[ids["Knuckles (all)"]] = knuckles
        for key, v in (("Finger spread", spread), ("Thumb opposition", opposition), ("Thumb curl", thumb),
                       ("Wrist flexion", flexion), ("Wrist deviation", deviation)):
            values[ids[key]] = float(v)
        scene.presets[name] = values

    preset("Open", (0, 0, 0, 0), 0.8, 0.05, 0.0, -8, knuckles=0.0)
    preset("Relaxed", (0.20, 0.25, 0.29, 0.32), 0.15, 0.40, 0.18, -18)
    preset("Fist", (1, 1, 1, 1), 0.0, 1.0, 0.52, -20, knuckles=1.0)
    preset("Pinch", (0.61, 0.36, 0.30, 0.25), 0.4, 0.66, 0.51, -22)
    preset("Point", (0, 1, 1, 1), 0.0, 1.0, 0.55, -10)
    preset("Hook grip", (0.85, 0.85, 0.85, 0.85), 0.0, 0.15, 0.1, -5, knuckles=0.05)
    preset("Cylinder grip", (0.56, 0.56, 0.56, 0.56), 0.05, 0.85, 0.15, -20, knuckles=0.56)
