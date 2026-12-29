"""The exoskeleton's convex parts rely on their hulls among themselves, but not against ordinary meshes."""
import numpy as np
import pytest
import trimesh

from interacti.model import Body, MeshAsset
from interacti.physics.engine import PhysicsEngine
from interacti.templates._build import named
from interacti.templates.exo import build_exo_example


def start(scene):
    engine = PhysicsEngine()
    engine.load(scene)
    return engine


def add_part(scene, position):
    """An ordinary mesh, as an import would add it."""
    box = trimesh.creation.box((0.01, 0.01, 0.01))
    scene.assets["part"] = MeshAsset("part", "part", np.array(box.vertices), np.array(box.faces, np.int32))
    return scene.add_body(Body(name="Part", shape="mesh", size={}, asset="part", position=list(position))).id


def test_exo_parts_fill_their_hulls():
    s = build_exo_example()
    parts = [b for b in s.bodies.values() if b.group == "Exoskeleton" and b.shape == "mesh"]
    assert len(parts) == 23
    for b in parts:
        a = s.assets[b.asset]
        m = trimesh.Trimesh(np.asarray(a.vertices) * 1000, a.faces)
        assert a.trust_hulls and not a.hulls and m.is_watertight, b.name
        assert m.volume == pytest.approx(m.convex_hull.volume, rel=2e-3), b.name


def test_only_an_ordinary_mesh_brings_triangle_checks_to_the_exo():
    s = build_exo_example()
    assert not start(s)._guard.watching
    part = add_part(s, (0, 0, 1))
    g = start(s)._guard
    assert g.watching
    pairs = {frozenset(g.scene_bodies[i].id if i >= 0 else "ground" for i in (p.a, p.b)) for p in g._pairs}
    assert all(part in p for p in pairs)
    for b in s.bodies.values():
        if b.id != part and b.collides:
            assert frozenset((part, b.id)) in pairs, b.name


def test_an_ordinary_mesh_is_measured_against_the_plate():
    s = build_exo_example()
    plate = named(s.bodies, "Dorsal base plate")
    part = add_part(s, plate.position)
    e = start(s)
    e.step_once()
    g = e._guard
    ids = [b.id for b in g.scene_bodies]
    pair = next(p for p in g._pairs if p.b >= 0 and {ids[p.a], ids[p.b]} == {part, plate.id})
    assert g.measured and pair.seen is not None
