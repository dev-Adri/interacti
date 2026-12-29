"""Lightweight launch helpers: OpenGL setup and the startup splash widget.

This module deliberately imports no part of the view or Qt at import time so the
application can configure the surface format and display feedback before heavy
UI modules are loaded.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_HEADLESS_PLATFORMS = ("offscreen", "minimal", "vnc")


def configure_surface_format() -> None:
    """Make the viewport's OpenGL format the application default.

    Must be called before creating ``QApplication``. The values match
    :func:`interacti.viewport.widget.surface_format`, without importing the
    viewport (which would pull in the 3D stack too early).
    """
    from PySide6.QtGui import QSurfaceFormat

    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSamples(0)         # the renderer multisamples in its own framebuffer
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)


def should_show_splash(args, env=None, platform_name=None) -> bool:
    """True only for an interactive graphical launch."""
    if getattr(args, "screenshot", None):
        return False
    if getattr(args, "help", False):
        return False
    env = os.environ if env is None else env
    platform = (platform_name if platform_name is not None else env.get("QT_QPA_PLATFORM", ""))
    platform = str(platform).strip().lower()
    if any(platform.startswith(name) for name in _HEADLESS_PLATFORMS):
        return False
    if not platform and sys.platform.startswith("linux"):
        if not (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
            return False
    return True


class StartupSplash:
    """A small frameless splash card with smooth staged progress.

    Wraps a lazily built QWidget so this module stays cheap to import before Qt
    has been initialised. Use :meth:`show`, :meth:`set_stage`, and
    :meth:`finish` / :meth:`close`.
    """

    SIZE = (460, 292)

    def __init__(self, light: bool = False):
        self._light = light
        self._message = "Starting"
        self._target = 0.0
        self._shown = 0.0
        self._closed = False
        self._widget, self._timer = self._build_widget()

    def _palette(self):
        if self._light:
            return {"bg": "#e8ebef", "panel": "#f7f8fa", "border": "#ced5dd", "text": "#1e252e",
                    "muted": "#5d6875", "accent": "#0c7f72"}
        return {"bg": "#14171c", "panel": "#1b1f26", "border": "#30363f", "text": "#e3e7ed",
                "muted": "#939dab", "accent": "#4fc3b0"}

    def _logo(self, size: int):
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QImageReader, QPixmap

        path = Path(__file__).resolve().parent / "assets" / "logo.png"
        try:
            if not path.is_file():
                return QPixmap()
            reader = QImageReader(str(path))
            reader.setScaledSize(QSize(size, size))
            reader.setQuality(92)
            image = reader.read()
            return QPixmap.fromImage(image) if not image.isNull() else QPixmap()
        except Exception:
            return QPixmap()

    def _build_widget(self):
        from PySide6.QtCore import QRectF, QTimer, Qt
        from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPainterPath, QPen
        from PySide6.QtWidgets import QWidget

        owner = self
        colors = self._palette()
        logo = self._logo(96)

        class SplashCard(QWidget):
            def __init__(self):
                super().__init__()
                self.setWindowFlags(Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint)
                self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
                self.setFixedSize(*owner.SIZE)
                self.setWindowTitle("Interacti")

            def center_on_screen(self):
                screen = QGuiApplication.primaryScreen()
                if screen is not None:
                    geo = screen.availableGeometry()
                    self.move(geo.center().x() - self.width() // 2,
                              geo.center().y() - self.height() // 2)

            def paintEvent(self, event):
                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                card = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
                shape = QPainterPath()
                shape.addRoundedRect(card, 18.0, 18.0)
                painter.fillPath(shape, QColor(colors["bg"]))
                inner = QPainterPath()
                inner.addRoundedRect(card.adjusted(1.0, 1.0, -1.0, -1.0), 17.0, 17.0)
                painter.fillPath(inner, QColor(colors["panel"]))
                painter.setPen(QPen(QColor(colors["border"]), 1.0))
                painter.drawPath(shape)

                if not logo.isNull():
                    lx = (self.width() - 96) / 2.0
                    painter.drawPixmap(QRectF(lx, 40.0, 96.0, 96.0), logo,
                                       QRectF(logo.rect()))

                title = QFont(self.font())
                title.setPixelSize(25)
                title.setWeight(QFont.Weight.DemiBold)
                painter.setFont(title)
                painter.setPen(QColor(colors["text"]))
                painter.drawText(QRectF(0, 145, self.width(), 34),
                                 Qt.AlignmentFlag.AlignCenter, "Interacti")

                subtitle = QFont(self.font())
                subtitle.setPixelSize(12)
                painter.setFont(subtitle)
                painter.setPen(QColor(colors["muted"]))
                painter.drawText(QRectF(0, 181, self.width(), 22),
                                 Qt.AlignmentFlag.AlignCenter,
                                 "Multi-body physics workbench")

                status = QFont(self.font())
                status.setPixelSize(11)
                painter.setFont(status)
                painter.setPen(QColor(colors["muted"]))
                text_rect = QRectF(54.0, 220.0, self.width() - 108.0, 18.0)
                painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                                 owner._message)

                track = QRectF(54.0, 248.0, self.width() - 108.0, 5.0)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(colors["border"]))
                painter.drawRoundedRect(track, 2.5, 2.5)
                width = max(0.0, min(1.0, owner._shown)) * track.width()
                if width > 0.5:
                    painter.setBrush(QColor(colors["accent"]))
                    painter.drawRoundedRect(QRectF(track.x(), track.y(), max(5.0, width), track.height()),
                                            2.5, 2.5)
                painter.end()

        widget = SplashCard()
        timer = QTimer(widget)
        timer.setInterval(16)
        timer.timeout.connect(self._animate)
        return widget, timer

    def _animate(self):
        remaining = self._target - self._shown
        if abs(remaining) < 0.002:
            self._shown = self._target
            self._timer.stop()
        else:
            self._shown += remaining * 0.2
        if not self._closed:
            self._widget.update()

    @property
    def widget(self):
        return self._widget

    @property
    def message(self) -> str:
        return self._message

    @property
    def target(self) -> float:
        return self._target

    @property
    def shown_fraction(self) -> float:
        return self._shown

    def show(self) -> None:
        self._closed = False
        self._widget.center_on_screen()
        self._widget.show()

    def set_stage(self, message: str, fraction: float) -> None:
        self._message = str(message)
        try:
            value = float(fraction)
        except (TypeError, ValueError):
            value = 0.0
        self._target = max(0.0, min(1.0, value))
        if self._target >= self._shown:
            # Commit most of the advance immediately so synchronous startup
            # stages remain visible even when heavy imports block timer ticks.
            immediate = self._target * 0.8
            if immediate > self._shown:
                self._shown = immediate
        else:
            self._shown = self._target
        if not self._closed:
            if (abs(self._target - self._shown) > 0.002
                    and self._widget.isVisible()
                    and not self._timer.isActive()):
                self._timer.start()
            self._widget.update()

    def finish(self) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        self._timer.stop()
        self._widget.close()


__all__ = ["StartupSplash", "configure_surface_format", "should_show_splash"]
