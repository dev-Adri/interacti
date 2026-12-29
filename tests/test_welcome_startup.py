"""Focused startup and welcome-panel regressions: empty default, explicit paths and recent projects."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from interacti.app import _open_initial, parse
from interacti.io.project import save_project
from interacti.model import Body, Scene
from interacti.ui import theme
from interacti.ui.main_window import MainWindow


def make_project(path: Path, name: str = "Base") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    scene = Scene()
    scene.add_body(Body(name=name, position=[0, 0, .1], size={"x": .2, "y": .2, "z": .2}))
    save_project(scene, path)
    return path


def make_window(qtbot, tmp_path, recent=()):
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    theme.apply_theme(app, "dark")
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    if recent:
        settings.setValue("files/recent", [str(p) for p in recent])
    w = MainWindow(settings=settings)
    w.resize(960, 640)
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "_closing", True))
    w.show()
    settle(qtbot, w)
    return w


def settle(qtbot, w):
    qtbot.wait(1)
    w.flush()
    w.workspace.arrange()
    app = QApplication.instance()
    if app is not None:
        app.processEvents()


def test_ordinary_startup_keeps_empty_scene_and_shows_welcome(qtbot, tmp_path):
    w = make_window(qtbot, tmp_path)
    assert _open_initial(w, parse([])) is True
    settle(qtbot, w)
    assert not w.session.scene.bodies
    assert w.welcome.isVisible()
    assert set(w.welcome.buttons) == {"add", "import", "examples", "hand"}
    assert all(b.isVisible() for b in w.welcome.buttons.values())
    assert not w.welcome.recent_buttons
    assert w.welcome.recent_section.isHidden()
    w._closing = True
    w.close()


def test_explicit_empty_example_and_project_startup(qtbot, tmp_path):
    w = make_window(qtbot, tmp_path)

    assert _open_initial(w, parse(["--empty"])) is True
    settle(qtbot, w)
    assert not w.session.scene.bodies and w.welcome.isVisible()

    assert _open_initial(w, parse(["--example", "playground"])) is True
    settle(qtbot, w)
    assert w.session.scene.bodies and not w.welcome.isVisible()

    path = make_project(tmp_path / "opened.interacti", "Opened part")
    assert _open_initial(w, parse([str(path)])) is True
    settle(qtbot, w)
    assert w.session.path is not None
    assert Path(w.session.path).resolve() == path.resolve()
    assert [b.name for b in w.session.scene.bodies.values()] == ["Opened part"]
    assert not w.welcome.isVisible()
    w._closing = True
    w.close()


def test_welcome_recents_open_actual_project_and_handle_missing(qtbot, tmp_path):
    long_name = "very_long_representative_leaf_spring_mechanism_project_name_that_must_elide_cleanly.interacti"
    long_path = make_project(tmp_path / long_name, "Leaf")
    normal_path = make_project(tmp_path / "short.interacti", "Short")
    missing_path = tmp_path / "gone.interacti"
    assert not missing_path.exists()

    w = make_window(qtbot, tmp_path, recent=[long_path, normal_path, missing_path])
    assert len(w.welcome.recent_buttons) == 3
    assert w.welcome.recent_section.isVisible()
    long_button = w.welcome.recent_buttons[0]
    assert long_path.name in long_button.toolTip()
    assert "…" in long_button.text()        # elided instead of widening the card
    assert "(missing)" in w.welcome.recent_buttons[2].text()

    # At the smallest ordinary window size the card stays inside the workspace and rows fit.
    assert w.workspace.rect().contains(w.welcome.geometry())
    for b in w.welcome.buttons.values():
        assert b.isVisible() and b.geometry().right() < w.welcome.width()
    for b in w.welcome.recent_buttons:
        assert b.width() <= w.welcome.recent_scroll.viewport().width()

    # Clicking a recent entry uses the normal project-open path and opens the document.
    QTest.mouseClick(long_button, Qt.MouseButton.LeftButton)
    settle(qtbot, w)
    assert w.session.path is not None
    assert Path(w.session.path).resolve() == long_path.resolve()
    assert [b.name for b in w.session.scene.bodies.values()] == ["Leaf"]
    assert not w.welcome.isVisible()

    # A missing recent file reports an error, removes itself from history, and leaves the scene usable.
    w.files.new()
    settle(qtbot, w)
    assert w.welcome.isVisible()
    assert w.session.path is None and not w.session.scene.bodies
    missing = next(b for b in w.welcome.recent_buttons if b.path == str(missing_path))
    QTest.mouseClick(missing, Qt.MouseButton.LeftButton)
    settle(qtbot, w)
    assert w.welcome.isVisible() and not w.session.scene.bodies
    assert str(missing_path) not in w.files.recent()
    assert all(b.path != str(missing_path) for b in w.welcome.recent_buttons)
    assert any(t.level == "error" for t in w.workspace.toasts)
    w._closing = True
    w.close()
