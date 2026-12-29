"""Exact distance and overlap between CAD parts and native shapes, computed by OpenCASCADE in a helper process.

Imported meshes (STL, OBJ, ...) have no exact geometry and are never `available` here. No Qt; `check` blocks, so
call it from a worker thread.
"""
from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .mathx import matrix
from .model import MAX_BREP, SHAPE_DEFAULTS, Body, Scene

if TYPE_CHECKING:
    from .inspection import Inspection

TIMEOUT = 60.0              # s


def _exact(scene: Scene, body: Body) -> bool:
    if body.shape == "mesh":
        asset = scene.assets.get(body.asset)
        return asset is not None and 0 < len(asset.brep) <= MAX_BREP
    return body.shape in SHAPE_DEFAULTS


def available(scene: Scene, a: Body, b: Body) -> bool:
    """Both bodies have exact geometry (CAD import or native shape) and OpenCASCADE is installed."""
    return _exact(scene, a) and _exact(scene, b) and importlib.util.find_spec("OCP") is not None


def check(scene: Scene, a: Body, b: Body) -> Inspection:
    """Closest distance, contact or proven overlap at the bodies' present poses. Raises ValueError when impossible."""
    from .inspection import Inspection
    from .io.importers import _run_worker, _WorkerFailed
    for body in (a, b):
        if not _exact(scene, body):
            raise ValueError(f"{body.name} has no exact CAD geometry.")
    if importlib.util.find_spec("OCP") is None:
        raise ValueError("Exact measuring needs OpenCASCADE, which is not installed.")

    origin = np.array(a.position, float)        # measure near zero, where numbers are most precise
    reason = "no result was produced"
    try:
        with tempfile.TemporaryDirectory(prefix="interacti-") as folder:
            request = []
            for key, body in (("a", a), ("b", b)):
                m = matrix((np.array(body.position, float) - origin) * 1e3, body.rotation, body.scale)
                part = {"matrix": m[:3].tolist()}
                if body.shape == "mesh":
                    part["brep"] = f"{key}.brep"
                    Path(folder, part["brep"]).write_bytes(scene.assets[body.asset].brep)
                else:
                    part.update(shape=body.shape, size={k: float(v) * 1e3 for k, v in body.size.items()})
                request.append(part)
            Path(folder, "request.json").write_text(json.dumps(request, allow_nan=False))
            try:
                _run_worker(["inspect", folder], lambda text, fraction: None, TIMEOUT)
            except (_WorkerFailed, ValueError) as e:        # ImportError_ is a ValueError
                reason = str(e).rstrip(".")
            result = Path(folder, "result.json")
            r = json.loads(result.read_text()) if result.exists() else None
    except OSError as e:
        raise ValueError(f"The exact measurement could not be started: {e.strerror or e}.") from e
    if r is None:
        raise ValueError(f"{a.name} and {b.name} could not be measured exactly: {reason}.")

    note = r["note"]
    if not r["complete"]:       # the distance is known, but the overlap test crashed or ran out of time
        note = ("The parts meet, but whether they overlap could not be determined."
                if r["status"] == "contact" else "The overlap cross-check could not be completed.")

    def world(points):
        return np.asarray(points, float) * 1e-3 + origin

    def highlight(corners):
        return tuple(tuple(map(tuple, t)) for t in world(corners).tolist()) if corners else ()

    return Inspection(status=r["status"], distance=r["distance"] * 1e-3,
                      point_a=tuple(world(r["point_a"]).tolist()), point_b=tuple(world(r["point_b"]).tolist()),
                      triangles_a=highlight(r["triangles_a"]), triangles_b=highlight(r["triangles_b"]), note=note)
