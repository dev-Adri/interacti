"""Application entry point and command line."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import traceback
from pathlib import Path


def parse(argv=None):
    p = argparse.ArgumentParser(prog="interacti", description="A workbench for multi-body physics experiments.")
    p.add_argument("file", nargs="?", help="an .interacti project, or a CAD or mesh file to import")
    p.add_argument("--empty", action="store_true", help="start with an empty scene")
    p.add_argument("--example", metavar="KEY", help="open one of the bundled examples")
    p.add_argument("--mode", choices=("simple", "balanced", "engineering"))
    p.add_argument("--theme", choices=("dark", "light"))
    p.add_argument("--screenshot", metavar="PATH", help="write a picture of the window without showing it, then exit")
    p.add_argument("--seconds", type=float, default=0.0, metavar="N", help="with --screenshot: simulate this long first")
    p.add_argument("--size", default="1366x768", metavar="WxH", help="with --screenshot: window size")
    a = p.parse_args(argv)
    try:
        w, h = (int(v) for v in a.size.lower().split("x"))
        if not (320 <= w <= 7680 and 240 <= h <= 4320):
            raise ValueError
        a.size = w, h
    except ValueError:
        p.error("--size needs a width and height, for example 1366x768")
    if a.seconds < 0:
        p.error("--seconds cannot be negative")
    return a


def check_opengl() -> str | None:
    """None when a usable context can be created, otherwise a readable explanation."""
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
    want = QSurfaceFormat.defaultFormat()
    context = QOpenGLContext()
    context.setFormat(want)
    surface = QOffscreenSurface()
    surface.setFormat(want)
    surface.create()
    if context.create() and context.makeCurrent(surface):
        got = context.format()
        context.doneCurrent()
        if (got.majorVersion(), got.minorVersion()) >= (want.majorVersion(), want.minorVersion()):
            return None
        found = f"version {got.majorVersion()}.{got.minorVersion()} was found"
    else:
        found = "no working OpenGL driver was found"
    return (f"Interacti needs OpenGL {want.majorVersion()}.{want.minorVersion()} for its 3D view, but {found}.\n\n"
            "Installing or updating the graphics driver (Mesa for Intel and AMD, the NVIDIA driver for NVIDIA) usually fixes this. "
            "Without a graphics card, software rendering can be tried with:\n\n    LIBGL_ALWAYS_SOFTWARE=1 ./run.sh")


def install_excepthook(window):
    """Unexpected errors are shown and logged, and the application keeps running."""
    from .ui.dialogs import DetailsDialog

    def hook(kind, value, tb):
        if issubclass(kind, KeyboardInterrupt):
            sys.__excepthook__(kind, value, tb)
            return
        details = "".join(traceback.format_exception(kind, value, tb))
        print(details, file=sys.stderr)
        try:
            window.session.pause()
            window.workspace.toast("error", f"Something went wrong: {value or kind.__name__}", [
                ("Details", lambda: DetailsDialog(window, "Something went wrong",
                                                  "Your scene is still open. Saving a copy now is a good idea.", details).open())])
        except Exception:
            traceback.print_exc()
    sys.excepthook = hook


def main(argv=None) -> int:
    args = parse(argv)
    if args.screenshot:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import startup
    startup.configure_surface_format()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Interacti")
    app.setOrganizationName("Interacti")
    app.setDesktopFileName("interacti")
    # a screenshot must not depend on, or change, the user's window layout
    settings = (QSettings(str(Path(tempfile.mkdtemp(prefix="interacti-")) / "settings.ini"), QSettings.Format.IniFormat)
                if args.screenshot else QSettings("Interacti", "Interacti"))

    splash = None
    try:
        if startup.should_show_splash(args, platform_name=app.platformName()):
            theme_name = str(args.theme or settings.value("theme", "dark")).lower()
            splash = startup.StartupSplash(light=theme_name == "light")
            splash.show()
            splash.set_stage("Preparing interface", 0.08)
            app.processEvents()

        def progress(message, fraction):
            if splash is not None:
                splash.set_stage(message, fraction)
                app.processEvents()

        progress("Applying appearance", 0.22)
        from .ui.theme import apply_theme
        apply_theme(app, args.theme or str(settings.value("theme", "dark")))
        app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / "assets" / "logo.png")))
        progress("Checking graphics support", 0.38)
        problem = check_opengl()
        if problem:
            if splash is not None:
                splash.close()
                splash = None
                app.processEvents()
            print(problem, file=sys.stderr)
            if not args.screenshot:
                QMessageBox.critical(None, "Interacti cannot start", problem)
            return 2

        progress("Loading workspace", 0.60)
        from .ui.main_window import MainWindow
        window = MainWindow(settings=settings)
        if args.mode:
            window.set_mode(args.mode, remember=False)
        if args.screenshot:
            window.resize(*args.size)
            window.setFixedSize(*args.size)
        progress("Showing window", 0.86)
        window.show()
        app.processEvents()
        if splash is not None:
            splash.finish()
            splash = None
            app.processEvents()

        try:
            failed = not _open_initial(window, args)
        except ValueError as e:
            if args.screenshot:
                print(e, file=sys.stderr)
                return 1
            window.workspace.toast("error", str(e))
            failed = True
        if args.screenshot:
            return 1 if failed else _screenshot(app, window, args)

        install_excepthook(window)
        QTimer.singleShot(400, window.files.offer_recovery)
        code = app.exec()
        sys.excepthook = sys.__excepthook__
        return code
    finally:
        if splash is not None:
            splash.close()
            splash = None


def _open_initial(window, args) -> bool:
    if args.file:
        path = Path(args.file)
        if path.suffix.lower() == ".interacti":
            return window.files.open(path, ask=False)
        if not path.exists():
            raise ValueError(f"{path}: no such file")
        if args.screenshot:
            from .io.importers import import_file
            window.files._imported([(path, import_file(path))])
        else:
            window.files.import_files([path])
    elif args.example:
        window.files.open_example(args.example, ask=False)
    # Ordinary startup keeps the empty scene so the Start building welcome
    # panel is shown. --empty is still accepted explicitly, and project,
    # CAD/mesh, example and recovery paths above are unchanged.
    return True


def _screenshot(app, window, args) -> int:
    from .ui.screenshot import compose_screenshot
    if args.seconds:
        window.session.advance(args.seconds)
    for _ in range(3):
        app.processEvents()
        window.flush()
    image = compose_screenshot(window)
    ok = image.save(args.screenshot)
    if not ok:
        print(f"Could not write {args.screenshot}", file=sys.stderr)
    window._closing = True
    window.close()
    app.processEvents()
    return 0 if ok else 1
