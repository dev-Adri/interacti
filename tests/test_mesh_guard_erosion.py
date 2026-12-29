"""The quick check with a slightly smaller body: it spares the slow measurement and never hides a real crossing."""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pytest
import trimesh

from interacti import model
from interacti.mathx import quat_from_z
from interacti.model import MeshAsset, Scene
from interacti.physics import mesh_guard
from interacti.physics.engine import PhysicsEngine
from interacti.physics.mesh_guard import EROSION, Surface, _touch, measure

TOLERANCE = 0.05        # mm
SHAPES = {"box": trimesh.creation.box((10, 10, 10)), "ball": trimesh.creation.icosphere(subdivisions=2, radius=5),
          "cone": trimesh.creation.cone(radius=3, height=12), "ring": trimesh.creation.annulus(3, 5, 4)}


def surface(m):
    return Surface(m.vertices, m.faces, 1.0)


@pytest.mark.parametrize("name", SHAPES)
def test_no_corner_moves_further_than_reported(name, monkeypatch):
    s, made = surface(SHAPES[name]), []
    tree = mesh_guard._tree
    monkeypatch.setattr(mesh_guard, "_tree", lambda v, f: made.append(v) or tree(v, f))
    inward = EROSION * TOLERANCE
    _, shift = s.eroded(inward)
    moved = np.linalg.norm(made[0] - s.vertices, axis=1)
    assert inward * 0.9 < moved.max() <= shift * (1 + 1e-9)
    assert shift < 0.5 * TOLERANCE                          # the lowest level at which anything is listed
    assert s.eroded(inward)[1] == shift and len(made) == 1  # built once


@pytest.mark.parametrize("name", SHAPES)
def test_what_the_quick_check_lets_pass_is_not_deep(name):
    a, b = surface(SHAPES["box"]), surface(SHAPES[name])
    tree, _ = b.eroded(EROSION * TOLERANCE)
    rng, passed, caught = np.random.default_rng(3), 0, 0
    for _ in range(150):
        r = trimesh.transformations.random_rotation_matrix(rng.random(3))[:3, :3]
        d = np.eye(3)[rng.integers(3)] * rng.choice([-1, 1])
        corners = b.vertices @ r.T
        low = corners[(corners @ d).argmin()]
        depth = rng.uniform(-0.5, 3) * TOLERANCE            # of the lowest corner below the middle of a face
        t = d * (5 - depth) - low
        if _touch(a.tree, tree, r, t):
            caught += 1
            assert depth > 0
        else:
            passed += 1
            assert depth <= 0.5 * TOLERANCE
            assert measure(a, b, r, t, 0.5 * TOLERANCE, 8 * TOLERANCE)[0] <= 0.5 * TOLERANCE
    assert passed > 20 and caught > 20


def plate(size, at=(0, 0, 0)):
    m = trimesh.creation.box(np.array(size) * 1000)
    return m.vertices / 1000 + at, m.faces


def slot_scene():
    """A block that fills a slot exactly, on a slider along it. It starts at x = -30 mm and can go to 15 mm."""
    s = Scene()
    s.world.gravity_enabled = s.world.ground = False
    parts = [plate((0.1, 0.02, 0.01), (0, 0.015, 0)), plate((0.1, 0.02, 0.01), (0, -0.015, 0)),
             plate((0.01, 0.01, 0.01), (0.025, 0, 0))]
    slot = np.vstack([v for v, _ in parts]), np.vstack([f + 8 * i for i, (_, f) in enumerate(parts)])

    def add(arrays, **kw):
        a = MeshAsset(model.new_id("mesh"), "mesh", np.array(arrays[0], float), np.array(arrays[1], np.int32), hulls=[])
        s.assets[a.id] = a
        return s.add_body(model.Body(shape="mesh", size=dict(), asset=a.id, friction=0.0, **kw)).id
    add(slot, motion="static")
    block = add(plate((0.01, 0.01, 0.02)), position=[-0.03, 0, 0], mass=0.01)
    x = list(quat_from_z([1, 0, 0]))
    c = model.Constraint(type="slider", body_b=block, rot_a=x, rot_b=x, pos_a=[-0.03, 0, 0])
    s.constraints[c.id] = c
    return s, block


def engine(s):
    e = PhysicsEngine()
    e.load(s)
    return e


def test_sliding_on_flush_faces_needs_no_slow_measurement_but_the_end_still_stops(monkeypatch):
    calls = []
    monkeypatch.setattr(mesh_guard, "measure", lambda *a: calls.append(1) or measure(*a))
    s, b = slot_scene()
    e = engine(s)
    e.begin_drag(b, e.body_state(b).position)
    e.move_drag([0, 0, 0])
    for _ in range(100):
        e.step_once()
    assert e.body_state(b).position[0] == pytest.approx(0, abs=2e-3)
    assert e._guard.measured > 5 and not calls
    e.move_drag([0.06, 0, 0])
    for _ in range(150):
        e.step_once()
        assert e.body_state(b).position[0] < 0.0152
    assert calls and e.body_state(b).position[0] > 0.0148 and e.warnings == []


def test_movement_since_the_last_query_counts_as_depth():
    s, b = slot_scene()
    e = engine(s)
    e.step_once()
    g = e._guard
    p, x, r = g._pairs[0], e.d.xpos.copy(), e.d.xmat.reshape(-1, 3, 3).copy()
    p.seen = None
    shift = g._measure(p, (x, r))[0]
    assert 0 < shift < 0.5 * p.tolerance
    queries = g.measured

    def moved(way):
        at = x.copy()
        at[e._index[b], 0] += way * p.tolerance / 1000
        return g._measure(p, (at, r))
    assert moved(0.2)[0] == pytest.approx(shift + 0.2 * p.tolerance)
    assert g.measured == queries            # the bound was enough
    moved(0.6)
    assert g.measured == queries + 1
