"""Pair-specific exoskeleton collisions: attached parts clear, unrelated fingers and linkages touch."""
import numpy as np

from interacti.physics.engine import PhysicsEngine
from interacti.templates._build import named
from interacti.templates.exo import build_exo_example
from tests.test_templates import Overlaps


def start(scene, seconds=0.0):
    engine = PhysicsEngine()
    engine.load(scene)
    for _ in range(round(seconds / engine._h)):
        engine.step_once()
    return engine


def test_exo_exclusions_are_pair_specific():
    s = build_exo_example()
    worn = {b.id for b in s.bodies.values() if b.group == "Exoskeleton"}
    worn_names = {b.name for b in s.bodies.values() if b.id in worn}
    hand = [(b.id, b.name) for b in s.bodies.values() if b.id not in worn]
    hand_names = {name for _, name in hand}
    exo_pairs = []

    for a, b in s.exclusions:
        assert a != b
        if a in worn or b in worn:
            names = {s.bodies[a].name, s.bodies[b].name}
            exo_pairs.append(frozenset(names))

    # Exactly the 18 documented attachment/pivot pairs per assisted finger; no blanket cartesian product.
    assert len(exo_pairs) == 36
    for finger in ("Index", "Middle"):
        expected = {
            frozenset(("Palm", f"{finger} proximal cuff")),
            frozenset(("Palm", f"{finger} knuckle pivot post")),
            frozenset((f"{finger} knuckle pivot post", f"{finger} knuckle lever")),
            frozenset((f"{finger} knuckle lug", f"{finger} proximal")),
            frozenset((f"{finger} knuckle lug", f"{finger} knuckle push rod")),
            frozenset((f"{finger} middle joint pivot post", f"{finger} proximal")),
            frozenset((f"{finger} middle joint pivot post", f"{finger} middle joint lever")),
            frozenset((f"{finger} middle joint pivot post", f"{finger} middle joint cord post")),
            frozenset((f"{finger} middle joint cord post", f"{finger} proximal")),
            frozenset((f"{finger} middle joint cord post", f"{finger} knuckle lug")),
            frozenset((f"{finger} middle joint lug", f"{finger} middle")),
            frozenset((f"{finger} middle joint lug", f"{finger} middle joint push rod")),
        }
        for cuff in ("proximal cuff", "middle cuff"):
            for segment in ("proximal", "middle", "distal"):
                expected.add(frozenset((f"{finger} {cuff}", f"{finger} {segment}")))
        assert all(any(pair == e for pair in exo_pairs) for e in expected)

    # Fingers that do not wear the exoskeleton, and mechanisms of different fingers, are not excluded.
    other_hand = {name for name in hand_names
                  if not name.startswith(("Index", "Middle", "Palm"))}
    assert other_hand and other_hand.isdisjoint(worn_names)
    for pair in exo_pairs:
        assert not (pair & other_hand)
        assert not any(name.startswith("Index") for name in pair) or \
            not any(name.startswith("Middle") for name in pair)


def test_exo_starts_without_unexcluded_penetration():
    assert Overlaps(build_exo_example()).deepest(1e-5) == []


def test_other_finger_and_cross_finger_mechanism_collide():
    s = build_exo_example()
    worn = {b.id for b in s.bodies.values() if b.group == "Exoskeleton"}
    ring = named(s.bodies, "Ring proximal").id
    e = start(s, 0.1)
    start_pos = e.body_state(ring).position
    target = start_pos + np.array([0.0, 0.05, 0.0])
    e.begin_drag(ring, start_pos)
    saw_hand_exo = saw_exo_exo = False
    for i in range(120):
        e.move_drag(start_pos + (target - start_pos) * min((i + 1) / 60, 1))
        e.step_once()
        for contact in e.contacts():
            ids = {contact.body_a, contact.body_b}
            in_exo = ids & worn
            if len(in_exo) == 1 and ring in ids:
                saw_hand_exo = True
            if len(in_exo) == 2 and all(
                    s.bodies[i].name.startswith(("Index", "Middle")) for i in in_exo):
                saw_exo_exo = True
    e.end_drag()
    for _ in range(50):
        e.step_once()
    assert saw_hand_exo
    assert saw_exo_exo
    assert not e.warnings
