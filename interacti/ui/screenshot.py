"""Composite window capture. QWidget.grab() leaves QOpenGLWidget areas blank, so the viewport is painted separately."""
from __future__ import annotations

from PySide6.QtCore import QPoint, QRect
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget


def _overlays(viewport: QWidget) -> list[QWidget]:
    """Visible widgets stacked above the viewport: its own children, then later siblings that overlap it."""
    own = [w for w in viewport.children() if isinstance(w, QWidget) and w.isVisible()]
    parent = viewport.parentWidget()
    siblings = [w for w in parent.children() if isinstance(w, QWidget)] if parent else []
    above = siblings[siblings.index(viewport) + 1:] if viewport in siblings else []
    return own + [w for w in above if w.isVisible() and w.geometry().intersects(viewport.geometry())]


def compose_screenshot(window) -> QImage:
    viewport = window.viewport
    image = window.grab().toImage().convertToFormat(QImage.Format_RGB32)
    ratio = image.devicePixelRatio()
    p = QPainter(image)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    where = QRect(viewport.mapTo(window, QPoint(0, 0)), viewport.size())
    p.setClipRect(where)
    scene = viewport.grab_image()
    scene.setDevicePixelRatio(1.0)
    p.drawImage(where, scene)
    for w in _overlays(viewport):
        layer = QImage(w.size() * ratio, QImage.Format_ARGB32_Premultiplied)
        layer.setDevicePixelRatio(ratio)
        layer.fill(0)
        w.render(layer, QPoint(), w.rect(), QWidget.DrawChildren)
        p.drawImage(w.mapTo(window, QPoint(0, 0)), layer)
    p.end()
    return image
