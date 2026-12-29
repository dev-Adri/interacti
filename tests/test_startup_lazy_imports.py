"""Startup stays light: the viewport and main window must not pull in heavy geometry packages."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HEAVY = ("trimesh", "scipy", "networkx")
ROOT = Path(__file__).resolve().parent.parent


def loaded_after(statement: str) -> set[str]:
    script = (
        "import sys\n"
        f"{statement}\n"
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True)
    return set(result.stdout.strip().split(",")) - {""}


def test_viewport_import_does_not_load_heavy_geometry():
    assert loaded_after("import interacti.viewport.widget") == set()


def test_main_window_import_does_not_load_heavy_geometry():
    assert loaded_after("import interacti.ui.main_window") == set()


def test_session_import_does_not_load_heavy_geometry():
    assert loaded_after("import interacti.session") == set()


def test_glyph_primitives_are_generated_without_trimesh():
    script = """
import sys
from interacti.viewport import glyphs
counts = {k: len(glyphs._unit(k)[0]) for k in ("box", "sphere", "cylinder", "cone")}
assert counts == {"box": 36, "sphere": 960, "cylinder": 288, "cone": 144}, counts
assert "trimesh" not in sys.modules
print("ok")
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "ok"
