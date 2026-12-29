"""Pure-NumPy not-a-knot cubic interpolation for domino paths."""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

from interacti.templates import examples


def _points_for(scene_fn):
    s = scene_fn()
    del s
    # Read the path point lists from the same scene builders via a recording wrapper.
    recorded = []
    original = examples._domino_path
    try:
        def record(scene, points, *args, **kwargs):
            recorded.append(np.asarray(points, float))
            return original(scene, points, *args, **kwargs)
        examples._domino_path = record
        scene_fn()
    finally:
        examples._domino_path = original
    return recorded[0]


def test_not_a_knot_cubic_matches_scipy_paths():
    for scene_fn in (examples.playground, examples.domino_run):
        pts = _points_for(scene_fn)
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        x = np.linspace(0, u[-1], 2000)
        ours = examples._not_a_knot_cubic(u, pts, x)
        expected = CubicSpline(u, pts)(x)
        assert np.max(np.abs(ours - expected)) < 1e-12


def test_domino_scene_matches_scipy_reference(monkeypatch):
    for scene_fn in (examples.playground, examples.domino_run):
        actual = scene_fn()
        monkeypatch.setattr(examples, "_SPLINE_MAX_DIRECT", 0)  # force the SciPy reference path
        reference = scene_fn()
        monkeypatch.undo()
        actual_doms = [b for b in actual.bodies.values() if b.name.startswith("Domino")]
        ref_doms = [b for b in reference.bodies.values() if b.name.startswith("Domino")]
        assert len(actual_doms) == len(ref_doms)
        for a, b in zip(actual_doms, ref_doms, strict=True):
            assert a.name == b.name
            assert np.allclose(a.position, b.position, atol=1e-10, rtol=0)
            assert np.allclose(a.rotation, b.rotation, atol=1e-10, rtol=0)


def test_playground_does_not_import_scipy_interpolate(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.interpolate", None)
    scene = examples.playground()
    assert any(b.name.startswith("Domino") for b in scene.bodies.values())
