"""Line icons drawn from code: 24x24 SVG fragments, tinted with the current theme.

``icon(name)`` returns a QIcon. After a theme change, ``retint(root)`` refreshes every button and action
that still carries one of these icons.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QAction, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QAbstractButton, QApplication, QMenu

# F = solid (filled) element, A = accent-coloured stroke
_SVG = {
    # actions
    "add": '<path d="M12 5v14M5 12h14"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "search": '<circle cx="11" cy="11" r="6"/><path d="M15.5 15.5L20 20"/>',
    "more": '<circle cx="5" cy="12" r="1.4" F/><circle cx="12" cy="12" r="1.4" F/><circle cx="19" cy="12" r="1.4" F/>',
    "undo": '<path d="M8 5L4 9l4 4"/><path d="M4 9h10a5.5 5.5 0 010 11h-4"/>',
    "redo": '<path d="M16 5l4 4-4 4"/><path d="M20 9H10a5.5 5.5 0 000 11h4"/>',
    "trash": '<path d="M4.5 7h15M9.5 7V4.5h5V7M6.5 7l1 12.5h9l1-12.5M10 10.5v5.5M14 10.5v5.5"/>',
    "duplicate": '<rect x="8.5" y="8.5" width="11" height="11" rx="2"/><path d="M15.5 8.5v-2a2 2 0 00-2-2h-7a2 2 0 00-2 2v7a2 2 0 002 2h2"/>',
    "rename": '<path d="M4.5 19.5l1-4L16 5l3 3L8.500 18.500zM14 7l3 3"/>',
    "flip": '<path d="M8 4v15M4.500 7.500L8 4l3.500 3.500M16 20V5M12.500 16.500L16 20l3.500-3.500"/>',
    "chevron_down": '<path d="M7 10l5 5 5-5"/>',
    "chevron_up": '<path d="M7 14.5l5-5 5 5"/>',
    "chevron_right": '<path d="M10 7l5 5-5 5"/>',
    "chevron_left": '<path d="M14 7l-5 5 5 5"/>',
    "menu": '<path d="M5 7h14M5 12h14M5 17h14"/>',
    "refresh": '<path d="M19 6v4.500h-4.500M5 18v-4.500h4.500"/><path d="M18.500 10.500A7 7 0 006 8.500M5.500 13.500A7 7 0 0018 15.500"/>',
    # files
    "file": '<path d="M7 3.500h7l4.500 4.500v12.500H7a1.500 1.500 0 01-1.500-1.500V5A1.500 1.500 0 017 3.500zM13.500 4v4.500H18"/>',
    "open": '<path d="M3.500 18.500v-12h5.500l2 2.500h8.500v2.500M3.500 18.500l3-7h15l-3 7z"/>',
    "folder": '<path d="M3.500 18.500v-12h5.500l2 2.500h9.500v9.500z"/>',
    "save": '<path d="M4.500 4.500h12l3 3v12h-15zM8 4.500v5h7v-5M7.500 19.500v-6h9v6"/>',
    "import": '<path d="M12 3.500v11M7.500 10.500l4.500 4.500 4.500-4.500M4.500 16v4h15v-4"/>',
    "export": '<path d="M12 15V4M7.500 8.500L12 4l4.500 4.500M4.500 16v4h15v-4"/>',
    "gallery": '<rect x="4" y="4" width="7" height="7" rx="1.500"/><rect x="13" y="4" width="7" height="7" rx="1.500"/><rect x="4" y="13" width="7" height="7" rx="1.500"/><rect x="13" y="13" width="7" height="7" rx="1.500"/>',
    "camera": '<path d="M4 8h4l1.500-2.500h5L16 8h4v11H4z"/><circle cx="12" cy="13" r="3.500"/>',
    # tools
    "select": '<path d="M6 4l12.500 7-5.500 1.500L10.500 18z"/>',
    "move": '<path d="M12 3.500v17M3.500 12h17M9.500 6L12 3.500 14.500 6M9.500 18l2.500 2.500 2.500-2.500M6 9.500L3.500 12 6 14.500M18 9.500l2.500 2.500-2.500 2.500"/>',
    "rotate": '<path d="M19.500 12A7.500 7.500 0 1112 4.500h4"/><path d="M13.500 1.800l2.800 2.700-2.800 2.700"/>',
    "scale": '<rect x="4.500" y="12.500" width="7" height="7" rx="1"/><path d="M13 11l6.500-6.500M14.500 4.500h5v5"/>',
    "pick": '<circle cx="12" cy="12" r="6.500"/><circle cx="12" cy="12" r="1.300" F/><path d="M12 2.500v4M12 17.500v4M2.500 12h4M17.500 12h4"/>',
    "snap": '<path d="M6 4v8a6 6 0 0012 0V4h-4v8a2 2 0 01-4 0V4zM6 8h4M14 8h4"/>',
    "assembly": '<rect x="3.500" y="13" width="7" height="7" rx="1.500"/><rect x="13.500" y="4" width="7" height="7" rx="1.500"/><path d="M7 13V9.500a2 2 0 012-2h4.500M17 11v3.500a2 2 0 01-2 2h-4.500"/>',
    "frame": '<path d="M4 8.500V4h4.500M15.500 4H20v4.500M20 15.500V20h-4.500M8.500 20H4v-4.500"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
    "drop": '<path d="M4 20h16M12 3.500v11.500M8 11l4 4 4-4"/>',
    "pin": '<path d="M9 4h6l-1 6 3 3v1.500H7V13l3-3zM12 14.500V20"/>',
    "grid": '<path d="M4 4h16v16H4zM4 9.300h16M4 14.700h16M9.300 4v16M14.700 4v16"/>',
    # transport
    "play": '<path d="M8 5.200v13.600a.6.600 0 00.900.500l10.600-6.800a.6.600 0 000-1L8.900 4.700a.6.600 0 00-.9.500z" F/>',
    "pause": '<rect x="6.500" y="5" width="3.800" height="14" rx="1" F/><rect x="13.700" y="5" width="3.800" height="14" rx="1" F/>',
    "step": '<path d="M6 5.700v12.600l9-6.300z" F/><path d="M18 5.500v13"/>',
    "reset": '<path d="M4.500 12A7.500 7.500 0 107.500 6"/><path d="M8.500 2.500L7 6.300l3.900 1.400"/>',
    "keep_pose": '<path d="M7 4h10v16l-5-4-5 4z"/>',
    "collisions": '<rect x="3.500" y="8" width="7" height="8" rx="1.500"/><rect x="13.500" y="8" width="7" height="8" rx="1.500"/><path d="M12 3v3M12 18v3"/>',
    "gravity": '<circle cx="12" cy="6.500" r="3"/><path d="M12 12.500V19M8.800 16l3.200 3.200 3.200-3.200M5 21.500h14"/>',
    # state
    "eye": '<path d="M2.500 12S6 5.500 12 5.500 21.500 12 21.500 12 18 18.500 12 18.500 2.500 12 2.500 12z"/><circle cx="12" cy="12" r="2.800"/>',
    "eye_off": '<path d="M4 9c2 3 4.700 4.700 8 4.700S18 12 20 9M12 14v3.500M7 13l-1.700 3M17 13l1.700 3"/>',
    "power": '<path d="M12 3.500V11M7 6.800a7.300 7.300 0 1010 0"/>',
    "lock": '<rect x="5.500" y="11" width="13" height="9" rx="2"/><path d="M8.500 11V8a3.500 3.500 0 017 0v3"/>',
    "unlock": '<rect x="5.500" y="11" width="13" height="9" rx="2"/><path d="M8.500 11V8a3.500 3.500 0 016.800-1.200"/>',
    "info": '<circle cx="12" cy="12" r="8.500"/><path d="M12 11v5.500"/><circle cx="12" cy="7.800" r="1.100" F/>',
    "warning": '<path d="M12 4l9 15.500H3zM12 10v4.500"/><circle cx="12" cy="17" r="1" F/>',
    "error": '<circle cx="12" cy="12" r="8.500"/><path d="M9 9l6 6M15 9l-6 6"/>',
    # shapes
    "box": '<path d="M12 3.500l7.500 4.200v8.600L12 20.500l-7.500-4.200V7.700zM4.500 7.700L12 12l7.500-4.300M12 12v8.500"/>',
    "sphere": '<circle cx="12" cy="12" r="8.500"/><path d="M3.500 12c0 1.900 3.800 3.300 8.500 3.300s8.500-1.400 8.500-3.300"/>',
    "cylinder": '<ellipse cx="12" cy="6.300" rx="6.500" ry="2.800"/><path d="M5.500 6.300v11.400c0 1.500 2.900 2.800 6.500 2.800s6.500-1.300 6.500-2.800V6.300"/>',
    "capsule": '<rect x="7" y="3" width="10" height="18" rx="5"/><path d="M7 8.500c0 1.200 2.200 2 5 2s5-.8 5-2"/>',
    "cone": '<path d="M5 17.500L12 3.500l7 14"/><ellipse cx="12" cy="17.500" rx="7" ry="2.800"/>',
    "mesh": '<path d="M12 3.500l8 6-3 10H7l-3-10zM12 3.500L9 12l-5-2.500M12 3.500l3 8.500 5-2.500M9 12h6M9 12l-2 7.500M15 12l2 7.500M9 12l3 7.500 3-7.500"/>',
    # constraints
    "fixed": '<rect x="3.500" y="8" width="8.500" height="8" rx="1.500"/><rect x="12" y="8" width="8.500" height="8" rx="1.500"/><path d="M9.500 12h5" A/>',
    "hinge": '<circle cx="7.500" cy="15.500" r="2.700"/><path d="M10.200 15.500H21M9.300 13.400L17 5.700"/><path d="M19 13a11 11 0 00-2.500-5" A/>',
    "slider": '<path d="M3 17.500h18"/><rect x="7" y="8.500" width="10" height="6" rx="1.500"/><path d="M7.500 5h9M9.300 3.200L7.500 5l1.800 1.800M14.700 3.200L16.500 5l-1.800 1.800" A/>',
    "ball": '<circle cx="12" cy="9.500" r="4.500"/><path d="M12 5V2.500"/><path d="M5 9.500a7 7 0 0014 0M12 16.500V21" A/>',
    "universal": '<path d="M12 2.500v5M12 16.500v5"/><ellipse cx="12" cy="12" rx="8" ry="3.500"/><ellipse cx="12" cy="12" rx="3.500" ry="6" A/>',
    "spring": '<path d="M12 2.500v2.500l5.500 1.800-11 3 11 3-11 3 5.500 2v3.700"/>',
    "distance": '<circle cx="5" cy="17" r="2.300"/><circle cx="19" cy="7" r="2.300"/><path d="M7 15.500l10-7"/>',
    "coupling": '<circle cx="8.500" cy="12" r="5"/><circle cx="17.500" cy="12" r="3"/><circle cx="8.500" cy="12" r="1.200" F/><circle cx="17.500" cy="12" r=".9" F/>',
    "connect": '<circle cx="5.500" cy="12" r="2.500"/><circle cx="18.500" cy="12" r="2.500"/><path d="M8 12h8" A/>',
    "mate": '<path d="M11 5H4v14h7M11 9.500H8v5h3"/><path d="M20 9.500h-8v5h8z" A/>',
    "clearance": '<path d="M4 4.500v15M20 4.500v15"/><path d="M7.500 12h9M10 9.500L7.500 12l2.500 2.500M14 9.500l2.500 2.500-2.500 2.500" A/>',
    "ai": '<path d="M10 4.500l1.700 5.300L17 11.500l-5.300 1.700L10 18.500l-1.700-5.300L3 11.500l5.300-1.700z"/><path d="M18.500 3v5M16 5.500h5M18.500 16v4M16.500 18h4" A/>',
    # panels and misc
    "hand": '<path d="M8 13V6.500a1.500 1.500 0 013 0V11M11 11V4.700a1.500 1.500 0 013 0V11M14 11V6a1.500 1.500 0 013 0v8.500c0 3.500-2 6-5.500 6-2.800 0-4.200-1.300-5.500-3.700l-2-3.800a1.500 1.500 0 012.600-1.500L8 13.700"/>',
    "inspector": '<path d="M4 7h9M17 7h3M4 17h3M11 17h9M4 12h4M12 12h8"/><circle cx="15" cy="7" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="9" cy="17" r="2"/>',
    "pose": '<circle cx="12" cy="4.700" r="2.200"/><path d="M12 7v7M12 9.500L6.500 7M12 9.500l5.500 3M12 14l-3.500 6.500M12 14l4 6"/>',
    "world": '<circle cx="12" cy="12" r="8.500"/><path d="M3.500 12h17M12 3.500c3 2.500 3.500 5.500 3.500 8.500s-.5 6-3.500 8.500c-3-2.500-3.500-5.500-3.500-8.500s.5-6 3.500-8.500z"/>',
    "motion": '<path d="M4 4v16h16"/><path d="M6.500 15c2.500 0 2.500-8 5-8s2.500 6 4.500 6 1.500-3 3.500-3" A/>',
    "tree": '<path d="M5 4v14.500h5M5 9h5"/><rect x="11" y="6.500" width="9" height="5" rx="1.300"/><rect x="11" y="16" width="9" height="5" rx="1.300"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M12 3.500v3M12 17.500v3M3.500 12h3M17.500 12h3M6 6l2.100 2.100M15.900 15.900L18 18M18 6l-2.100 2.100M8.100 15.900L6 18"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 3v2.500M12 18.500V21M3 12h2.500M18.500 12H21M5.600 5.600l1.800 1.800M16.600 16.600l1.800 1.800M18.400 5.600l-1.800 1.800M7.400 16.600l-1.800 1.800"/>',
    "moon": '<path d="M19.500 14.500A8 8 0 019.500 4.500a8 8 0 1010 10z"/>',
    "keyboard": '<rect x="3" y="6.500" width="18" height="11" rx="2"/><path d="M7 10.200h.01M10.300 10.200h.01M13.600 10.200h.01M17 10.200h.01M8 14h8"/>',
    "logo": '<circle cx="6" cy="17.500" r="2.500"/><circle cx="12" cy="6.500" r="2.500"/><circle cx="18.500" cy="15" r="2.500"/><path d="M7.200 15.300l3.600-6.600"/><path d="M13.500 8.500l3.700 4.500" A/>',
}
NAMES = tuple(_SVG)
_cache: dict[tuple, QIcon] = {}
_names: dict[int, tuple] = {}       # QIcon.cacheKey() -> (name, colour token)


def svg(name: str, color: str, accent: str | None = None, width: float = 1.6) -> str:
    body = _SVG.get(name, '<circle cx="12" cy="12" r="3"/>')
    body = body.replace(" F/>", f' fill="{color}" stroke="none"/>').replace(" A/>", f' stroke="{accent or color}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">{body}</svg>')


def pixmap(name: str, size: int, color: str, accent: str | None = None, ratio: float = 1.0) -> QPixmap:
    px = QPixmap(QSize(round(size * ratio), round(size * ratio)))
    px.fill(Qt.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(svg(name, color, accent).encode())).render(p, QRectF(0, 0, px.width(), px.height()))
    p.end()
    px.setDevicePixelRatio(ratio)
    return px


def icon(name: str, color: str | None = None) -> QIcon:
    """Themed icon. ``color`` is an optional COLORS token ("accent", "danger", ...) or a literal "#rrggbb"."""
    from .theme import COLORS
    token = color or "text"
    main = COLORS.get(token, token)
    key = (name, main, COLORS["accent"], COLORS["muted"])
    if key not in _cache:
        ic = QIcon()
        accent = COLORS["accent"] if color is None else main
        off = COLORS["disabled"]
        for s in (16, 20, 24, 32, 48, 64):
            for ratio in (1.0, 2.0):
                ic.addPixmap(pixmap(name, s, main, accent, ratio), QIcon.Normal)
                ic.addPixmap(pixmap(name, s, off, off, ratio), QIcon.Disabled)
        _cache[key] = ic
        _names[ic.cacheKey()] = (name, color)
    return _cache[key]


def retint(*_):
    """Re-create the icons of all live buttons, actions and menus with the current theme colours."""
    seen = set()
    for w in QApplication.allWidgets():
        targets = list(w.actions())
        if isinstance(w, (QAbstractButton, QMenu)):
            targets.append(w)
        targets += w.findChildren(QAction, options=Qt.FindDirectChildrenOnly)
        for t in targets:
            if id(t) in seen or t.icon().isNull():
                continue
            seen.add(id(t))
            known = _names.get(t.icon().cacheKey())
            if known:
                t.setIcon(icon(*known))
