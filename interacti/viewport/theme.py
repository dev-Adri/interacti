"""Colours of the viewport. All values are sRGB, 0..1."""
from __future__ import annotations

from dataclasses import dataclass


def rgb(code: str) -> tuple[float, float, float]:
    code = code.lstrip("#")
    return tuple(int(code[i:i + 2], 16) / 255 for i in (0, 2, 4))


@dataclass(frozen=True)
class Theme:
    name: str
    top: tuple
    bottom: tuple
    grid: tuple
    grid_alpha: float
    ground: tuple           # tint of the ground plane
    ground_alpha: float
    shadow_alpha: float
    sky: tuple              # hemisphere light
    earth: tuple
    edge: tuple
    edge_alpha: float
    halo: tuple             # thin rim that separates glyph lines from bodies
    select: tuple
    hover: tuple
    text: tuple
    muted: tuple
    panel: tuple
    panel_alpha: float
    border: tuple
    cube: tuple
    types: dict


DARK = Theme(
    name="dark", top=rgb("#2c343f"), bottom=rgb("#14181e"), grid=rgb("#a9bacd"), grid_alpha=0.34,
    ground=rgb("#3a4552"), ground_alpha=0.30, shadow_alpha=0.52, sky=rgb("#dfeaf7"), earth=rgb("#5a5654"),
    edge=rgb("#080b10"), edge_alpha=0.55, halo=rgb("#0b0e13"), select=rgb("#45a6ff"), hover=rgb("#cfe6ff"),
    text=rgb("#eef3f8"), muted=rgb("#9fb0c2"), panel=rgb("#171c23"), panel_alpha=0.88, border=rgb("#3c4856"),
    cube=rgb("#46525f"),
    types={"fixed": rgb("#c3cedb"), "hinge": rgb("#ffb02e"), "slider": rgb("#22d3ee"), "ball": rgb("#b196ff"),
           "universal": rgb("#ff7ab8"), "spring": rgb("#56dc8c"), "distance": rgb("#8fb7ff")},
)
LIGHT = Theme(
    name="light", top=rgb("#f6f8fb"), bottom=rgb("#cdd6e0"), grid=rgb("#40536a"), grid_alpha=0.34,
    ground=rgb("#ffffff"), ground_alpha=0.30, shadow_alpha=0.34, sky=rgb("#ffffff"), earth=rgb("#8d8a88"),
    edge=rgb("#10161e"), edge_alpha=0.60, halo=rgb("#ffffff"), select=rgb("#0a6fe0"), hover=rgb("#3d8fe8"),
    text=rgb("#18212c"), muted=rgb("#5a6b7d"), panel=rgb("#ffffff"), panel_alpha=0.93, border=rgb("#b9c5d2"),
    cube=rgb("#e9eef4"),
    types={"fixed": rgb("#52637a"), "hinge": rgb("#d97a00"), "slider": rgb("#0091ab"), "ball": rgb("#7446e0"),
           "universal": rgb("#d12f7e"), "spring": rgb("#15924b"), "distance": rgb("#2f66d6")},
)
THEMES = {"dark": DARK, "light": LIGHT}

AXES = (rgb("#ef5350"), rgb("#5fbf50"), rgb("#4390f5"))
LIMIT = rgb("#ff4b3e")
DISABLED = rgb("#8a94a0")
HIGHLIGHT = rgb("#ffd84d")
CONTACT = rgb("#ff8a3d")
DRAG = rgb("#ffd84d")
