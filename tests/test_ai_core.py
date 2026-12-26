import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from interacti.ai.context import PickedPoint, build_context, safe_name
from interacti.ai.prompts import SCHEMA, build_messages
from interacti.ai.proposal import Proposal, build_constraint, parse_reply, physics_check, retyped, warnings_for
from interacti.geometry import body_bounds
from interacti.mathx import quat_axis_angle, quat_rotate, quat_to_mat
from interacti.model import CONSTRAINT_TYPES, Body, MeshAsset, Scene


def add_mesh(scene, mesh, name, **kw):
    scene.assets[name] = MeshAsset(name, name, np.array(mesh.vertices), np.array(mesh.faces, np.int32), f"/home/me/{name}.stl")
    return scene.add_body(Body(name=name, shape="mesh", asset=name, **kw))


@pytest.fixture
def ring_and_pin():
    s = Scene(name="private scene", notes="private notes")
    q = quat_axis_angle([1, 0.3, 0], 0.7).tolist()
    ring = add_mesh(s, trimesh.creation.annulus(0.01, 0.03, 0.02, sections=48), "ring", position=[0.1, 0.2, 0.3], rotation=q)
    pin = s.add_body(Body(name="pin", shape="cylinder", size={"radius": 0.0098, "length": 0.06}, position=[0.1, 0.2, 0.3],
                          rotation=q))
    s.add_body(Body(name="bystander"))
    return s, ring, pin


def proposal(**kw):
    d = {"type": "hinge", "name": "Pivot", "anchor_a": {"feature": "A.hole1", "point_mm": None}, "anchor_b": None,
         "axis": {"feature": "A.hole1", "vector": None}, "secondary_axis": None, "unit": "deg",
         "limits": {"lower": -10, "upper": 90}, "limits2": None, "rest": None, "rest2": None, "damping": 0.01, "stiffness": 0,
         "dry_friction": 0, "drive": None, "collide_connected": False, "assumptions": ["pin turns"]}
    return {**d, **kw}


def reply(p, **kw):
    return json.dumps({"kind": "propose", "message": "ok", "questions": [], "proposal": p, **kw})


POINT = {"feature": None, "point_mm": {"x": 0, "y": 0, "z": 0}}
POINT2 = {"feature": None, "point_mm": {"x": 0, "y": 0, "z": 50}}


# -- geometry ------------------------------------------------------------------
def test_mesh_hole_shaft_and_coaxial_pin(ring_and_pin):
    s, ring, pin = ring_and_pin
    ctx = build_context(s, ring.id, pin.id)
    hole, shaft = ctx.features["A.hole1"], ctx.features["A.shaft1"]
    assert hole.radius == pytest.approx(0.01) and shaft.radius == pytest.approx(0.03) and hole.length == pytest.approx(0.02)
    np.testing.assert_allclose(hole.point, ring.position, atol=1e-9)
    assert abs(hole.axis @ quat_rotate(ring.rotation, [0, 0, 1])) == pytest.approx(1)
    assert {"a": "A.hole1", "b": "B.shaft1"}.items() <= ctx.data["coaxial"][1].items()


def test_scaled_mesh_and_socket():
    s = Scene()
    a = add_mesh(s, trimesh.creation.annulus(0.01, 0.03, 0.02, sections=32), "r", scale=[2, 2, 3])
    ball = trimesh.creation.icosphere(3, 0.02)
    ball.invert()
    b = add_mesh(s, ball, "socket", position=[0, 0, 0.2])
    f = build_context(s, a.id, b.id).features
    assert f["A.hole1"].radius == pytest.approx(0.02) and f["A.hole1"].length == pytest.approx(0.06)
    assert f["B.socket1"].radius == pytest.approx(0.02)


def test_box_mesh_has_faces_but_no_cylinders():
    s = Scene()
    a, b = add_mesh(s, trimesh.creation.box((0.1, 0.2, 0.3)), "box"), s.add_body(Body())
    kinds = [f.kind for i, f in build_context(s, a.id, b.id).features.items() if i.startswith("A.")]
    assert kinds.count("face") == 6 and not {"hole", "shaft"} & set(kinds)


@pytest.mark.parametrize("shape", ["box", "sphere", "cylinder", "capsule", "cone"])
def test_primitive_features_lie_on_the_body(shape):
    from interacti.model import SHAPE_DEFAULTS
    s = Scene()
    a = s.add_body(Body(shape=shape, size=dict(SHAPE_DEFAULTS[shape]), position=[1, 2, 3], scale=[1, 2, 3]))
    b = s.add_body(Body())
    low, high = body_bounds(s, a)
    ctx = build_context(s, a.id, b.id)
    for f in ctx.features.values():
        if f.id.startswith("A."):
            assert np.all(f.point >= low - 1e-9) and np.all(f.point <= high + 1e-9)
    json.dumps(ctx.data, allow_nan=False)


def test_context_leaks_no_ids_paths_or_other_content(ring_and_pin):
    s, ring, pin = ring_and_pin
    pin.name = "/home/me/Secret Client/pin v2.step"
    ctx = build_context(s, ring.id, pin.id, [PickedPoint(ring.id, [0, 0, 0], [0, 0, 2])])
    text = json.dumps(build_messages("x", ctx.data, [{"role": "user", "content": "hi"}], True))
    for secret in (ring.id, pin.id, "/home", "Secret", ".step", ".stl", "bystander", "private"):
        assert secret not in text
    assert "pin v2" in text and "pick1" in text
    np.testing.assert_allclose(ctx.features["pick1"].axis, [0, 0, 1])


@pytest.mark.parametrize("name,out", [("C:\\Users\\me\\a.stl", "a"), ("Left/Right", "Left/Right"), ("arm.STEP", "arm"),
                                      ("~/x/y", "y"), ("", "Body"), ("Arm 1.5", "Arm 1.5")])
def test_safe_name(name, out):
    assert safe_name(name) == out


# -- parsing and building -----------------------------------------------------------
def test_feature_reply_becomes_exact_native_hinge(ring_and_pin):
    s, ring, pin = ring_and_pin
    before = copy.deepcopy(s.to_dict())
    r = parse_reply("```json\n" + reply(proposal()) + "\n```", build_context(s, ring.id, pin.id).features)
    c = build_constraint(s, ring.id, pin.id, r.proposal)
    assert (c.type, c.body_a, c.body_b, c.name, c.limited) == ("hinge", ring.id, pin.id, "Pivot", True)
    assert (c.lower, c.upper) == pytest.approx((math.radians(-10), math.radians(90)))
    for side in "ab":
        p, q = s.world_frame(c, side)
        np.testing.assert_allclose(p, ring.position, atol=1e-9)
        np.testing.assert_allclose(quat_to_mat(q)[:, 2], r.proposal.axis, atol=1e-9)
    assert s.to_dict() == before
    s.constraints[c.id] = c
    s.validate()


KINDS = {
    "fixed": dict(axis=None, unit=None, limits=None),
    "hinge": {},
    "slider": dict(unit="cm", limits={"lower": 0, "upper": 5}),
    "ball": dict(axis=None, limits={"lower": 0, "upper": 60}),
    "universal": dict(axis={"feature": None, "vector": {"x": 0, "y": 0, "z": 2}},
                      secondary_axis={"feature": None, "vector": {"x": 0, "y": 1, "z": 1}},
                      limits2={"lower": -20, "upper": 30}),
    "spring": dict(axis=None, unit="mm", limits=None, rest=40, stiffness=200, anchor_a=POINT, anchor_b=POINT2),
    "distance": dict(axis=None, unit=None, limits=None, anchor_a=POINT, anchor_b=POINT2),
}


@pytest.mark.parametrize("kind", CONSTRAINT_TYPES)
def test_every_type(ring_and_pin, kind):
    s, ring, pin = ring_and_pin
    p = parse_reply(reply(proposal(type=kind, **KINDS[kind])), build_context(s, ring.id, pin.id).features).proposal
    c = build_constraint(s, ring.id, pin.id, p)
    s.constraints[c.id] = c
    s.validate()
    assert c.type == kind
    pa, qa = s.world_frame(c, "a")
    pb, _ = s.world_frame(c, "b")
    if kind in ("spring", "distance"):
        np.testing.assert_allclose(pa, 0, atol=1e-9)
        np.testing.assert_allclose(pb, [0, 0, 0.05], atol=1e-9)
    else:
        np.testing.assert_allclose(pa, pb, atol=1e-9)
    if kind == "slider":
        assert (c.lower, c.upper) == pytest.approx((0, 0.05))
    if kind == "spring":
        assert (c.rest, c.stiffness) == pytest.approx((0.04, 200))
    if kind == "distance":
        assert c.lower == c.upper == pytest.approx(0.05)
    if kind == "universal":
        np.testing.assert_allclose(quat_to_mat(qa), np.eye(3), atol=1e-9)      # second axis made perpendicular
        assert c.limited2 and c.upper2 == pytest.approx(math.radians(30))


def test_velocity_drive_units(ring_and_pin):
    s, ring, pin = ring_and_pin
    drive = {"mode": "velocity", "target": 180, "target2": None, "gain": 2, "max_force": 3}
    p = parse_reply(reply(proposal(drive=drive)), build_context(s, ring.id, pin.id).features).proposal
    c = build_constraint(s, ring.id, pin.id, p)
    assert (c.drive, c.target, c.drive_gain, c.drive_max) == ("velocity", pytest.approx(math.pi), 2, 3)


def test_clarify():
    r = parse_reply(json.dumps({"kind": "clarify", "message": "", "questions": ["Which way?"], "proposal": None}), {})
    assert r.questions == ["Which way?"] and r.proposal is None


BAD = [
    dict(type="magnet"), dict(type=[]), dict(anchor_a={"feature": "A.hole9", "point_mm": None}),
    dict(anchor_a={"feature": None, "point_mm": None}), dict(anchor_a={"feature": ["x"], "point_mm": None}),
    dict(axis=None), dict(axis={"feature": None, "vector": {"x": 0, "y": 0, "z": 0}}),
    dict(axis={"feature": "A.center", "vector": None}), dict(unit="mm"), dict(unit=None), dict(unit={}), dict(unit="furlong"),
    dict(limits={"lower": 5, "upper": 1}), dict(limits={"lower": 5}), dict(damping=-1), dict(damping=True), dict(damping="1"),
    dict(damping=1e300), dict(type="spring", unit="mm", limits=None), dict(type="universal"), dict(extra=1),
    dict(collide_connected=0), dict(assumptions="x"), dict(type="ball", drive={
        "mode": "position", "target": 1, "target2": None, "gain": 1, "max_force": 1}),
]


@pytest.mark.parametrize("change", BAD, ids=str)
def test_invalid_proposals_are_rejected(ring_and_pin, change):
    s, ring, pin = ring_and_pin
    with pytest.raises(ValueError):
        parse_reply(reply(proposal(**change)), build_context(s, ring.id, pin.id).features)


@pytest.mark.parametrize("text", [
    "", "hello", "[]", "null", "{}", '{"kind":NaN}', "[" * 50_000, '{"kind":"clarify","kind":"clarify"}', " " * 200_000,
    json.dumps({"kind": "clarify", "message": "", "questions": [], "proposal": None}),
    json.dumps({"kind": "run", "message": "", "questions": [], "proposal": None}),
    json.dumps({"kind": "propose", "message": "", "questions": [], "proposal": None}),
    reply(proposal(damping=0)).replace('"damping": 0', '"damping": 1e999'), reply(proposal()) + " extra"])
def test_malformed_replies_raise_only_valueerror(text):
    with pytest.raises(ValueError):
        parse_reply(text, {})


def test_retyping_always_gives_a_buildable_proposal():
    s = Scene()
    a, b = s.add_body(Body()), s.add_body(Body(position=[0, 0, 0.2]))
    for first in CONSTRAINT_TYPES:
        for second in CONSTRAINT_TYPES:
            p = retyped(retyped(Proposal(anchor_b=np.array([0, 0, 0.2])), first), second)
            assert build_constraint(s, a.id, b.id, p).type == second


def test_warnings():
    s = Scene()
    a, b = s.add_body(Body(motion="static")), s.add_body(Body(motion="static"))
    bounds = {i: body_bounds(s, s.bodies[i]) for i in (a.id, b.id)}
    p = Proposal(anchor_a=np.array([5.0, 0, 0]), limited=True, lower=0.1, upper=0.2)
    s.connect("fixed", a.id, b.id, [0, 0, 0])
    text = " ".join(warnings_for(s, a.id, b.id, p, bounds))
    for word in ("static", "already joined", "outside Body", "outside the limits"):
        assert word in text


def test_schema_is_strict_everywhere():
    def walk(x):
        if isinstance(x, dict):
            if x.get("type") == "object":
                assert x["additionalProperties"] is False and x["required"] == list(x["properties"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(SCHEMA)


# -- physics gate ----------------------------------------------------------------------
class FakeEngine:
    warnings = ()

    def __init__(self, shift=0.0, error=0.0, fail=False):
        self.shift, self.error, self.fail = shift, error, fail

    def load(self, scene, keep_state=False):
        self.scene = scene
        if self.fail and scene.constraints:
            raise RuntimeError("loop")
        self.warnings = ["new"] if scene.constraints else []

    def step(self, seconds):
        pass

    def poses(self):
        return {i: (np.array(b.position) + self.shift, np.array(b.rotation)) for i, b in self.scene.bodies.items()}

    def constraint_state(self, cid):
        return SimpleNamespace(error=self.error)


def test_physics_check():
    s = Scene()
    a, b = s.add_body(Body()), s.add_body(Body())
    c = build_constraint(s, a.id, b.id, Proposal())
    assert physics_check(s, c, FakeEngine()) == ["new"]
    assert len(physics_check(s, c, FakeEngine(shift=1, error=0.1))) == 4
    for engine in (FakeEngine(fail=True), FakeEngine(shift=float("nan"))):
        with pytest.raises(ValueError):
            physics_check(s, c, engine)
    assert not s.constraints


@pytest.mark.parametrize("kind", CONSTRAINT_TYPES)
def test_physics_check_with_real_engine(kind):
    pytest.importorskip("interacti.physics.engine")
    s = Scene()
    a = s.add_body(Body(position=[0, 0, 0.5], motion="static"))
    b = s.add_body(Body(position=[0, 0, 0.3]))
    p = retyped(Proposal(anchor_a=np.array([0, 0, 0.4]), anchor_b=np.array([0, 0, 0.35])), kind)
    before = s.to_dict()
    c = build_constraint(s, a.id, b.id, p)
    assert physics_check(s, c) == []
    assert s.to_dict() == before
