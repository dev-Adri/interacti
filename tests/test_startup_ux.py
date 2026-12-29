"""Focused checks for the lightweight launch splash and OpenGL bootstrap."""
from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def test_startup_import_does_not_pull_in_qt_or_viewport():
    code = (
        "import sys; import interacti.startup as s; "
        "assert 'PySide6' not in sys.modules, 'Qt imported eagerly'; "
        "assert 'interacti.viewport' not in sys.modules, 'viewport imported eagerly'; "
        "assert 'interacti.ui' not in sys.modules, 'ui imported eagerly'"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_configure_surface_format_matches_viewport_format():
    from PySide6.QtGui import QSurfaceFormat

    import interacti.startup as startup
    from interacti.viewport.widget import surface_format

    want = surface_format()
    startup.configure_surface_format()
    got = QSurfaceFormat.defaultFormat()
    assert (got.majorVersion(), got.minorVersion()) == (want.majorVersion(), want.minorVersion()) == (3, 3)
    assert got.profile() == want.profile() == QSurfaceFormat.OpenGLContextProfile.CoreProfile
    assert got.renderableType() == want.renderableType() == QSurfaceFormat.RenderableType.OpenGL
    assert got.depthBufferSize() == want.depthBufferSize() == 24
    assert got.stencilBufferSize() == want.stencilBufferSize() == 8
    assert got.samples() == want.samples() == 0
    assert got.swapInterval() == want.swapInterval() == 1


def test_splash_is_only_for_interactive_graphical_launch(monkeypatch):
    import interacti.startup as startup

    monkeypatch.setattr(startup.sys, "platform", "linux")
    graphical = types.SimpleNamespace(screenshot=None, help=False)
    screenshot = types.SimpleNamespace(screenshot="/tmp/out.png", help=False)
    assert startup.should_show_splash(graphical, env={"DISPLAY": ":0"}, platform_name="xcb")
    assert startup.should_show_splash(graphical, env={}, platform_name="wayland")
    assert startup.should_show_splash(graphical, env={"WAYLAND_DISPLAY": "wayland-0"}, platform_name="wayland")
    assert not startup.should_show_splash(screenshot, env={"DISPLAY": ":0"}, platform_name="xcb")
    assert not startup.should_show_splash(graphical, env={}, platform_name="offscreen")
    assert not startup.should_show_splash(graphical, env={}, platform_name="minimal")
    assert not startup.should_show_splash(graphical, env={}, platform_name="")
    assert not startup.should_show_splash(graphical, env={"QT_QPA_PLATFORM": "offscreen"},
                                          platform_name="offscreen")


def test_splash_stages_paint_and_clean_up(qapp):
    from PySide6.QtCore import Qt

    from interacti.startup import StartupSplash

    for light in (False, True):
        splash = StartupSplash(light=light)
        widget = splash.widget
        assert (widget.width(), widget.height()) == StartupSplash.SIZE
        assert widget.windowFlags() & Qt.WindowType.SplashScreen
        assert widget.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        splash.show()
        qapp.processEvents()
        assert widget.isVisible()
        splash.set_stage("Loading workspace", 0.6)
        assert splash.message == "Loading workspace"
        assert splash.target == pytest.approx(0.6)
        assert splash._timer.isActive()
        for _ in range(12):
            splash._animate()
        assert 0 < splash.shown_fraction <= 0.6
        assert not widget.grab().isNull()
        splash.finish()
        assert not widget.isVisible()
        assert not splash._timer.isActive()
        splash.set_stage("Late stage", 1.0)
        assert not splash._timer.isActive()
        assert not widget.isVisible()


def test_splash_progress_advances_synchronously_and_keeps_timer(qapp):
    from interacti.startup import StartupSplash

    splash = StartupSplash()
    splash.show()
    qapp.processEvents()

    starts = []
    original_start = splash._timer.start

    def track_start(*args, **kwargs):
        starts.append(args)
        return original_start(*args, **kwargs)

    splash._timer.start = track_start

    splash.set_stage("Preparing interface", 0.08)
    assert splash.shown_fraction > 0.0
    assert splash.shown_fraction < splash.target
    assert splash._timer.isActive()
    assert len(starts) == 1

    first = splash.shown_fraction
    splash.set_stage("Loading workspace", 0.6)
    assert splash.shown_fraction > first
    assert splash.shown_fraction < splash.target
    assert splash._timer.isActive()
    assert len(starts) == 1, "active timer must not be restarted"

    for _ in range(40):
        splash._animate()
    assert splash.shown_fraction == pytest.approx(0.6)
    splash.finish()


def _install_fake_launch(monkeypatch, events, *, opengl_result=None, opengl_error=None):
    from PySide6 import QtCore, QtWidgets

    import interacti.app as app_module
    import interacti.startup as startup

    class FakeApp:
        IniFormat = object()

        def __init__(self, argv):
            events.append("app")

        @staticmethod
        def instance():
            return None

        def setApplicationName(self, *args):
            pass

        def setOrganizationName(self, *args):
            pass

        def setDesktopFileName(self, *args):
            pass

        def setWindowIcon(self, *args):
            pass

        def processEvents(self):
            events.append("process")

        def platformName(self):
            return "xcb"

    class FakeSplash:
        def __init__(self, light=False):
            events.append(("splash", light))
            self.closed = False

        def show(self):
            events.append("splash-show")

        def set_stage(self, message, fraction):
            events.append(("stage", message, fraction))

        def finish(self):
            events.append("splash-finish")
            self.closed = True

        def close(self):
            events.append("splash-close")
            self.closed = True

    theme = types.ModuleType("interacti.ui.theme")
    setattr(theme, "apply_theme", lambda app, name: events.append("theme"))
    monkeypatch.setitem(sys.modules, "interacti.ui.theme", theme)
    class FakeSettings:
        Format = types.SimpleNamespace(IniFormat=object())

        def __init__(self, *args, **kwargs):
            pass

        def value(self, *args, **kwargs):
            return "dark"

    monkeypatch.setattr(QtWidgets, "QApplication", FakeApp)
    monkeypatch.setattr(QtCore, "QSettings", FakeSettings)
    monkeypatch.setattr(startup, "configure_surface_format", lambda: events.append("surface-format"))
    monkeypatch.setattr(startup, "should_show_splash", lambda *a, **k: True)
    monkeypatch.setattr(startup, "StartupSplash", FakeSplash)

    def fake_opengl():
        events.append("check-opengl")
        if opengl_error is not None:
            raise opengl_error
        return opengl_result

    monkeypatch.setattr(app_module, "check_opengl", fake_opengl)
    return app_module


def test_main_splash_lifecycle_and_error_cleanup(monkeypatch, tmp_path):
    events = []
    app_module = _install_fake_launch(monkeypatch, events, opengl_result="no OpenGL driver")

    code = app_module.main(["--screenshot", str(tmp_path / "shot.png")])
    assert code == 2
    assert events[0] == "surface-format"
    assert events.index("surface-format") < events.index("app")
    assert events.index("app") < events.index(("splash", False))
    assert events.count("splash-close") == 1
    assert "splash-show" in events
    stages = [e for e in events if isinstance(e, tuple) and e[0] == "stage"]
    assert stages and stages[0][1] == "Preparing interface"
    assert [s[2] for s in stages] == sorted(s[2] for s in stages)

    events.clear()
    app_module = _install_fake_launch(monkeypatch, events, opengl_error=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        app_module.main(["--screenshot", str(tmp_path / "shot.png")])
    assert events.count("splash-close") == 1
    assert events[-1] == "splash-close"


def test_help_works_without_qt_or_splash():
    result = subprocess.run([sys.executable, "-m", "interacti", "--help"], cwd=ROOT,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
