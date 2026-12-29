"""A passive, spring-assisted finger exoskeleton worn by the hand template.

Each finger gets two linkage stages (over the MCP and the PIP joint). A stage is a lever that pivots on a mount
*above* the anatomical joint line and a push rod that ends in a ball joint on the next cuff, so the finger closes the
loop. Elastic cords pull the levers back and so extend the finger. The cords of the knuckle stage hang on a carriage
whose position sets their tension. All dimensions are illustrative.
"""
from __future__ import annotations

import numpy as np

from ..mathx import mat_to_quat, quat_to_mat
from ..model import PoseControl, Scene
from ._build import (AMBER, CORAL, DARK, GREY, PALE, TEAL, Body, add_link, blend, drive_values,
                     mesh_body, named, pose_joints, prism, round_cone, star_mesh)
from .hand import FINGERS, build_hand

MM = 0.001
ASSISTED = ("Index", "Middle")
# Finger-plane coordinates (distal, dorsal) in mm, measured from the anatomical joint centre.
STAGES = {
    "MCP": dict(pivot=(-20, 27), lug=(16, 20), lever=36, rod=34),
    "PIP": dict(pivot=(-13, 25), lug=(11, 20), lever=26, rod=27),
}
CORD_STIFFNESS = {"MCP": 80.0, "PIP": 60.0}      # N/m
TENSION_TRAVEL = 30.0                             # mm of carriage travel
NOTES = ("Passive exoskeleton on the index and middle fingers. The index finger's own drives are off: only gravity and "
         "the elastic cords act on it. Turn Simulation on with Space and it lifts; lower 'Assist tension' and it droops.\n"
         "The middle finger is driven, so its curl slider works against the cords. To drive the index finger too, "
         "select 'Index MCP' and 'Index PIP' and set their drive to Position.\n"
         "The wrist is fixed to the forearm so the exoskeleton has a rigid mount. To let the hand bend at the wrist, "
         "select the Wrist joint and change its Type from Fixed to Universal in the Inspector.\n"
         "Exoskeleton parts touch other objects and the ground, and collide with other fingers and linkages. Only "
         "parts that share an attachment surface or pivot are kept clear of each other.\n"
         "Approximate, illustrative values. This is not medical or safety advice.")


def _cuff(length, radius):
    """A saddle over the back and sides of a finger segment."""
    half = np.array([length / 2, 0, 0])

    def sdf(p):
        shell = round_cone(p, -half, half, radius + 1.7, radius + 1.7, 0.97)
        ends = np.abs(p[:, 0]) - length / 2
        return -blend(1.5, -shell, -ends)           # smooth intersection: rounded, flat ended sleeve
    return star_mesh(sdf, np.zeros(3), (length / 2, radius, radius), 4)


def build_exo_example() -> Scene:
    scene = build_hand("right")
    scene.name, scene.notes = "Passive finger exoskeleton", NOTES
    scene.world.gravity_enabled = True            # weight closes the passive finger, the cords open it
    hand = list(scene.bodies)
    control = {c.name: c for c in scene.controls.values()}
    for name, value in (("Index curl", 0.62), ("Middle curl", 0.30), ("Finger spread", 0.0), ("Ring curl", 0.45),
                        ("Little curl", 0.5)):
        scene.apply_control(control[name].id, value)
    pose_joints(scene, drive_values(scene))

    # Rigidly mount the wrist to the forearm at the example's resting pose. Re-seat the fixed frame on the
    # posed palm side so the hand does not snap to the unposed wrist frame when the engine welds it.
    wrist = named(scene.constraints, "Wrist")
    wrist_pos, wrist_rot = scene.world_frame(wrist, "b")
    wrist.type = "fixed"
    scene.set_world_frame(wrist, wrist_pos, wrist_rot)
    wrist.limited = wrist.limited2 = False       # fixed joints carry no active limits or drive
    wrist.drive, wrist.target, wrist.target2 = "off", 0.0, 0.0
    wrist.rest, wrist.rest2, wrist.stiffness = 0.0, 0.0, 0.0
    wrist.damping, wrist.dry_friction = 0.0, 0.0
    for ctl in [c for c in scene.controls.values() if c.name in ("Wrist flexion", "Wrist deviation")]:
        scene.controls.pop(ctl.id)

    palm = named(scene.bodies, "Palm")
    frame_p, frame_r = np.array(palm.position), quat_to_mat(palm.rotation)
    look = dict(friction=0.5)

    def attach(body, to, name):
        body.group = "Exoskeleton"
        scene.connect("fixed", to.id, body.id, body.position, body.rotation, name=name, group="Exoskeleton")
        return body

    def at_palm(p):
        return frame_p + frame_r @ (np.asarray(p, float) * MM)

    # Dorsal base: a rounded plate following the back of the hand.
    outline = [(38, -4), (42, -8), (80, -7), (88, 0), (88, 34), (82, 40), (46, 33), (38, 26)]
    v, f = prism(np.array(outline) * MM - [0.063, 0.015], 5 * MM)
    plate = attach(mesh_body(scene, "Dorsal base plate", v, f, position=at_palm([63, 15, 13.6]).tolist(),
                             rotation=list(palm.rotation), color=list(DARK), mass=0.022, **look), palm, "Plate to palm")

    joints = {c.name: c for c in scene.constraints.values()}

    def plane(finger, joint):
        """Origin, distal and dorsal directions of the parent side of a finger joint, and its hinge axis."""
        p, q = scene.world_frame(joints[f"{finger} {joint}"], "a")
        m = quat_to_mat(q)
        return p, -m[:, 0], m[:, 1], m[:, 2]

    # Tension carriage on a mast behind the knuckles; it carries the cords of both fingers.
    anchors = {}
    for finger in ASSISTED:
        o, x, z, y = plane(finger, "MCP")
        anchors[finger] = o + (x * -34 + z * 58) * MM
    centre = sum(anchors.values()) / 2
    up = frame_r @ [-0.35, 0, 0.94]
    up /= np.linalg.norm(up)
    side = frame_r[:, 1]
    turn = mat_to_quat(np.column_stack([np.cross(side, up), side, up])).tolist()
    mast_length = 84 * MM
    foot = centre - up * 43 * MM
    mast = attach(scene.add_body(Body(name="Mast", shape="box", size={"x": 5 * MM, "y": 6 * MM, "z": mast_length},
                                      position=(foot + up * mast_length / 2).tolist(), rotation=turn,
                                      color=list(GREY), mass=0.008, **look)), plate, "Mast to plate")
    bar = scene.add_body(Body(name="Tension carriage", shape="box", size={"x": 9 * MM, "y": 34 * MM, "z": 7 * MM},
                              position=centre.tolist(), rotation=turn, color=list(CORAL), mass=0.008,
                              group="Exoskeleton", **look))
    slide = scene.connect("slider", mast.id, bar.id, centre, turn, name="Tension slide", group="Exoskeleton",
                          limited=True, lower=0.0, upper=TENSION_TRAVEL * MM, damping=12.0, drive="position",
                          drive_gain=2500.0, drive_max=30.0, target=0.0)

    for finger in ASSISTED:
        radii = FINGERS[finger][4]
        segments = [palm, named(scene.bodies, f"{finger} proximal"), named(scene.bodies, f"{finger} middle")]
        mount = plate
        for joint, length, radius, segment in zip(("MCP", "PIP"), (17, 11), (radii[0], radii[1]), segments[1:]):
            s = STAGES[joint]
            origin, x, z, y = plane(finger, joint)
            rot = quat_to_mat(segment.rotation)
            pivot = origin + (x * s["pivot"][0] + z * s["pivot"][1]) * MM
            lug = origin + (rot[:, 0] * s["lug"][0] + rot[:, 2] * s["lug"][1]) * MM
            d = lug - pivot
            reach = np.linalg.norm(d)
            r1, r2 = s["lever"] * MM, s["rod"] * MM
            along = (r1 ** 2 + reach ** 2 - r2 ** 2) / (2 * reach)
            d /= reach
            elbow = pivot + d * along + np.cross(d, y) * np.sqrt(r1 ** 2 - along ** 2)
            tag = f"{finger} {'knuckle' if joint == 'MCP' else 'middle joint'}"

            v, f = _cuff(length, 0.985 * radius)
            spot = segment.position + rot[:, 0] * ((-2.0 if joint == "MCP" else 0.0) * MM)
            cuff = attach(mesh_body(scene, f"{finger} {'proximal' if joint == 'MCP' else 'middle'} cuff", v * MM, f,
                                    position=spot.tolist(), rotation=list(segment.rotation), color=list(PALE),
                                    mass=0.003, **look), segment, f"{finger} {joint} cuff to finger")
            # Mount posts reach from the plate or cuff up to the remote pivots.
            surface = 13.6 if joint == "MCP" else radius
            foot = pivot - z * (s["pivot"][1] - (surface - 1)) * MM if joint == "PIP" else \
                pivot - frame_r[:, 2] * max((frame_r[:, 2] @ (pivot - plate.position)), 2 * MM)
            attach(add_link(scene, f"{tag} pivot post", foot, pivot, 7 * MM, 3 * MM, y, color=list(DARK),
                            mass=0.002, **look), mount, f"{tag} post mount")
            attach(add_link(scene, f"{tag} lug", lug - rot[:, 2] * (s["lug"][1] - radius) * MM, lug, 6 * MM, 3 * MM,
                            y, color=list(DARK), mass=0.001, **look), cuff, f"{tag} lug mount")
            lever = add_link(scene, f"{tag} lever", pivot, elbow, 6 * MM, 4.5 * MM, y, color=list(TEAL), mass=0.004,
                             group="Exoskeleton", **look)
            rod = add_link(scene, f"{tag} push rod", elbow, lug, 4.5 * MM, 3.6 * MM, y, color=list(AMBER),
                           mass=0.003, group="Exoskeleton", **look)
            axis = mat_to_quat(np.column_stack([np.cross(z, y), z, y]))
            group = dict(group="Exoskeleton")
            scene.connect("hinge", mount.id, lever.id, pivot, axis, name=f"{tag} remote pivot", damping=0.0012, **group)
            across = np.column_stack([np.cross(np.cross(y, (lug - elbow) / r2), y), np.cross(y, (lug - elbow) / r2), y])
            scene.connect("universal", lever.id, rod.id, elbow, mat_to_quat(across), name=f"{tag} elbow",
                          damping=0.0003, **group)
            scene.connect("ball", rod.id, cuff.id, lug, axis, name=f"{tag} rod end", damping=0.0, **group)

            # The elastic cord. Its rest length leaves it nearly slack with the finger straight and the carriage down.
            if joint == "MCP":
                holder, anchor = bar, anchors[finger]
                rest = 0.045
            else:
                holder, anchor = mount, pivot + (x * -17 + z * 17) * MM
                attach(add_link(scene, f"{tag} cord post", foot, anchor, 4 * MM, 2.5 * MM, y, color=list(DARK),
                                mass=0.001, **look), mount, f"{tag} cord post mount")
                rest = 0.031
            cord = scene.connect("spring", holder.id, lever.id, anchor, name=f"{tag} elastic cord",
                                 stiffness=CORD_STIFFNESS[joint], damping=0.15, rest=rest, **group)
            cord.pos_b = scene_local(scene, lever, elbow)
            mount = cuff
        for joint in ("MCP", "PIP"):
            if finger == "Index":
                joints[f"{finger} {joint}"].drive = "off"
                joints[f"{finger} {joint}"].damping *= 0.35      # a relaxed finger moves freely
        if finger == "Index":                 # passive tissue: a slight pull to a relaxed, centred posture
            joints["Index MCP"].stiffness, joints["Index MCP"].rest = 0.04, np.radians(35)

    # The plate, links and cuffs are convex solids without holes, so the hull MuJoCo collides is their visible shape.
    # As with the hand's own meshes, triangle checks among them would only repeat that; other meshes are still checked.
    for body in scene.bodies.values():
        if body.group == "Exoskeleton" and body.shape == "mesh":
            scene.assets[body.asset].trust_hulls = True

    # Fixed and hinged attachments already exclude their own two bodies through their constraints. The remaining
    # exclusions are only pairs whose geometry shares a mounting surface, pivots on the same pin, or wraps a joint.
    by_name = {b.name: b for b in scene.bodies.values()}

    def exclude(name_a, name_b):
        scene.exclusions.append([by_name[name_a].id, by_name[name_b].id])

    for finger in ASSISTED:
        # Sleeves wrap their phalanx and meet the neighbouring skin at the joints.
        exclude(f"{finger} proximal cuff", "Palm")
        for cuff in ("proximal cuff", "middle cuff"):
            exclude(f"{finger} {cuff}", f"{finger} proximal")
            exclude(f"{finger} {cuff}", f"{finger} middle")
            exclude(f"{finger} {cuff}", f"{finger} distal")
        # Posts and lugs start on the skin or plate they are mounted to.
        exclude(f"{finger} knuckle pivot post", "Palm")
        exclude(f"{finger} knuckle pivot post", f"{finger} knuckle lever")
        exclude(f"{finger} knuckle lug", f"{finger} proximal")
        exclude(f"{finger} knuckle lug", f"{finger} knuckle push rod")
        exclude(f"{finger} middle joint pivot post", f"{finger} proximal")
        exclude(f"{finger} middle joint pivot post", f"{finger} middle joint lever")
        exclude(f"{finger} middle joint pivot post", f"{finger} middle joint cord post")
        exclude(f"{finger} middle joint cord post", f"{finger} proximal")
        exclude(f"{finger} middle joint cord post", f"{finger} knuckle lug")
        exclude(f"{finger} middle joint lug", f"{finger} middle")
        exclude(f"{finger} middle joint lug", f"{finger} middle joint push rod")

    tension = PoseControl(name="Assist tension", group="Exoskeleton", channels=[
        {"constraint": slide.id, "axis": 0, "at0": 0.0, "at1": TENSION_TRAVEL * MM}])
    scene.controls = {tension.id: tension, **scene.controls}
    scene.apply_control(tension.id, 0.8)
    ids = {c.name: c.id for c in scene.controls.values()}
    slide_now = slide.target                      # start with the carriage already where the control asks
    bar.position = (centre + up * slide_now).tolist()

    now = {c.id: c.value for c in scene.controls.values() if c.name != "Knuckles (all)"}
    middle, spread = ids["Middle curl"], ids["Finger spread"]
    scene.presets = {
        "Assisted": now,
        "No assistance": {**now, tension.id: 0.0},
        "Curl against the cords": {**now, middle: 0.85, spread: 0.0},
        "Open": {**now, tension.id: 1.0, middle: 0.0, ids["Ring curl"]: 0.0, ids["Little curl"]: 0.0,
                 ids["Thumb opposition"]: 0.1, ids["Thumb curl"]: 0.0},
    }
    return scene


def scene_local(scene: Scene, body: Body, point) -> list:
    return (quat_to_mat(body.rotation).T @ (np.asarray(point, float) - body.position)).tolist()
