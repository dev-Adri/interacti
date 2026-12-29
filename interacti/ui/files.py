"""Documents: new, open, save, recent files, import, export and crash recovery."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QStandardPaths, QTimer, Signal

from ..geometry import body_bounds
from . import dialogs

SUFFIX = ".interacti"
PROJECT_FILTER = "Interacti projects (*.interacti)"
AUTOSAVE_MS = 30_000
MAX_RECENT = 10


def data_dir() -> Path:
    root = os.environ.get("XDG_DATA_HOME") or QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)
    return Path(root) / "interacti"


def scene_bounds(scene, ids=None):
    boxes = [body_bounds(scene, b) for b in scene.bodies.values() if ids is None or b.id in ids]
    if not boxes:
        return None
    return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def free_offset(scene, part, rest_on_ground: bool):
    """Where to put ``part`` so that it stands beside the existing content instead of inside it."""
    new, old = scene_bounds(part), scene_bounds(scene)
    if new is None:
        return np.zeros(3)
    lo, hi = new
    dz = -lo[2] if rest_on_ground or lo[2] < 0 else 0.0
    if old is None:
        return np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, dz]) if rest_on_ground else np.array([0, 0, dz])
    if np.any(hi + [0, 0, dz] < old[0]) or np.any(lo + [0, 0, dz] > old[1]):
        return np.array([0, 0, dz])
    gap = 0.15 * max(hi[0] - lo[0], 0.02)
    return np.array([old[1][0] - lo[0] + gap, 0, dz])


class Task(QObject):
    """Runs ``work(progress)`` on a thread. Cancelling makes the next progress call raise, and drops the result."""
    progressed = Signal(object, str)
    succeeded = Signal(object)
    failed = Signal(object)
    ended = Signal()

    class Cancelled(Exception):
        pass

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self._stop = threading.Event()
        self._result = None
        self.running = True
        self.ended.connect(self._deliver)
        self._thread = threading.Thread(target=self._run, args=(work,), daemon=True)
        self._thread.start()

    def _progress(self, *args):
        if self._stop.is_set():
            raise Task.Cancelled()
        fraction = next((float(a) for a in args if isinstance(a, (int, float))), None)
        self.progressed.emit(fraction, next((a for a in args if isinstance(a, str)), ""))

    def _run(self, work):
        try:
            self._result = (True, work(self._progress))
        except Exception as e:
            self._result = (False, e)
        try:
            self.ended.emit()
        except RuntimeError:        # the window closed meanwhile
            pass

    def _deliver(self):
        self.running = False
        ok, value = self._result
        if self._stop.is_set() or isinstance(value, Task.Cancelled):
            return
        (self.succeeded if ok else self.failed).emit(value)

    def cancel(self):
        self._stop.set()


class Autosave(QObject):
    """Keeps a copy of unsaved work in the data directory. The user's own file is never touched."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.folder = data_dir() / "autosave"
        self.file = self.folder / f"{os.getpid()}-{uuid.uuid4().hex[:8]}{SUFFIX}"
        self._saved = None
        self._busy = threading.Lock()
        self._timer = QTimer(self, interval=AUTOSAVE_MS)
        self._timer.timeout.connect(self.run)
        self._timer.start()

    def run(self, wait=False):
        s = self.session
        if not s.dirty:
            self.clear()
            return
        if s._transform is not None or self._saved is s._revision or not self._busy.acquire(blocking=False):
            return
        self._saved = s._revision
        meta = {"pid": os.getpid(), "path": str(s.path or ""), "name": s.scene.name, "time": time.time()}
        t = threading.Thread(target=self._write, args=(s.scene.snapshot(), meta), daemon=True)
        t.start()
        if wait:
            t.join()

    def _write(self, scene, meta):
        try:
            from ..io.project import save_project
            self.folder.mkdir(parents=True, exist_ok=True)
            save_project(scene, self.file)
            self.file.with_suffix(".json").write_text(json.dumps(meta))
        except Exception as e:
            print(f"Interacti: autosave failed: {e}")
            self._saved = None
        finally:
            self._busy.release()

    def clear(self):
        """Nothing unsaved any more."""
        if self._saved is not None and self._busy.acquire(timeout=5):
            try:
                self.remove(self.file)
                self._saved = None
            finally:
                self._busy.release()

    @staticmethod
    def remove(file: Path):
        for f in (file, file.with_suffix(".json")):
            f.unlink(missing_ok=True)

    def leftovers(self) -> list[tuple[Path, dict]]:
        """Copies left behind by a process that no longer exists, newest first."""
        found = []
        for f in self.folder.glob(f"*{SUFFIX}"):
            try:
                meta = json.loads(f.with_suffix(".json").read_text())
                pid = int(meta["pid"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if pid == os.getpid() or not self._alive(pid):
                if f != self.file:
                    found.append((f, meta))
        return sorted(found, key=lambda x: -x[1].get("time", 0))

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            return "interacti" in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
        except OSError:
            return False


class Files(QObject):
    recent_changed = Signal()

    def __init__(self, window):
        super().__init__(window)
        self.window, self.session, self.settings = window, window.session, window.settings
        self.autosave = Autosave(self.session, self)
        self.task: Task | None = None

    # -- helpers --------------------------------------------------------------------
    def say(self, level, text, *args, **kw):
        return self.window.workspace.toast(level, text, *args, **kw)

    @property
    def name(self) -> str:
        return self.session.path.stem if self.session.path else self.session.scene.name or "Untitled"

    def folder(self) -> str:
        return str(self.settings.value("files/folder", "") or QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation))

    def recent(self) -> list[str]:
        value = self.settings.value("files/recent", []) or []
        return [value] if isinstance(value, str) else list(value)

    def _remember(self, path):
        path = str(Path(path).resolve())
        self.settings.setValue("files/recent", ([path] + [p for p in self.recent() if p != path])[:MAX_RECENT])
        self.settings.setValue("files/folder", str(Path(path).parent))
        self.recent_changed.emit()

    def clear_recent(self):
        self.settings.setValue("files/recent", [])
        self.recent_changed.emit()

    def may_discard(self) -> bool:
        """Ask about unsaved changes. True when it is fine to go on."""
        self.session.pause()
        if not self.session.dirty:
            return True
        answer = dialogs.ask_save(self.window, self.name)
        return self.save() if answer == "save" else answer == "discard"

    # -- documents ----------------------------------------------------------------------
    def new(self):
        if self.may_discard():
            self.session.new()

    def open(self, path=None, ask=True) -> bool:
        if ask and not self.may_discard():
            return False
        path = path or dialogs.ask_open_file(self.window, "Open project", self.folder(), PROJECT_FILTER)
        if not path:
            return False
        try:
            self.session.open(path)
        except Exception as e:
            self.say("error", f"Could not open {Path(path).name}: {e}")
            if not Path(path).exists():
                self.settings.setValue("files/recent", [p for p in self.recent() if p != str(path)])
                self.recent_changed.emit()
            return False
        self._remember(path)
        self.window.frame()
        return True

    def save(self) -> bool:
        return self._save(self.session.path) if self.session.path else self.save_as()

    def save_as(self) -> bool:
        start = str(self.session.path or Path(self.folder()) / f"{self.name}{SUFFIX}")
        path = dialogs.ask_save_file(self.window, "Save project", start, PROJECT_FILTER)
        if not path:
            return False
        return self._save(Path(path) if path.endswith(SUFFIX) else Path(path + SUFFIX))

    def _save(self, path) -> bool:
        was_on = self.session.simulating
        try:
            self.session.save(path)
        except Exception as e:
            self.say("error", f"Could not save {Path(path).name}: {e}")
            return False
        self._remember(path)
        self.autosave.clear()
        self.say("ok", f"Saved {Path(path).name}" + (" in its present pose. The simulation is now off." if was_on else ""))
        return True

    def open_example(self, key=None, ask=True):
        from ..templates.examples import EXAMPLES
        if ask and not self.may_discard():
            return
        example = next((e for e in EXAMPLES if e.key == key), None) if key else EXAMPLES[0]
        if example is None:
            raise ValueError(f"Unknown example '{key}'. Available: {', '.join(e.key for e in EXAMPLES)}")
        scene = example.build()
        scene.save_reference()                  # an example is a finished arrangement: Reset always leads back to it
        self.session.replace_scene(scene)
        self.window.frame()

    # -- importing --------------------------------------------------------------------------
    def import_files(self, paths=None):
        from ..io import importers
        if self.task and self.task.running:
            self.say("info", "An import is still running.")
            return
        if not paths:
            path = dialogs.ask_open_file(self.window, "Import CAD or mesh", self.folder(), importers.FILE_FILTER)
            paths = [path] if path else []
        paths = [Path(p) for p in paths]
        known = {e.lower().lstrip(".") for e in importers.SUPPORTED}
        for p in [p for p in paths if p.suffix.lower().lstrip(".") not in known]:
            self.say("error", f"{p.name}: this file type is not supported.")
            paths.remove(p)
        if not paths:
            return
        self.settings.setValue("files/folder", str(paths[0].parent))
        d = dialogs.ImportDialog(self.window, paths)
        d.accepted.connect(lambda: self.run_import(paths, d.options()))
        d.open()

    def run_import(self, paths, options):
        from ..io.importers import import_file
        progress = dialogs.ProgressDialog(self.window, "Importing", f"Reading {paths[0].name}")

        def work(report):
            results = []
            for i, p in enumerate(paths):
                def step(*args, i=i):
                    nums = [a for a in args if isinstance(a, (int, float))]
                    text = next((a for a in args if isinstance(a, str)), "")
                    report(*([(i + nums[0]) / len(paths)] if nums else []), text)
                results.append((p, import_file(p, progress=step, **options)))
            return results

        self.task = task = Task(work, self)
        task.progressed.connect(progress.show_progress)
        progress.cancelled.connect(task.cancel)
        task.succeeded.connect(self._imported)
        task.failed.connect(lambda e: self.say("error", str(e) or type(e).__name__))
        task.ended.connect(lambda: progress.accept())
        progress.open()

    def _imported(self, results):
        ids, warnings = [], []
        for path, r in results:
            part = r.scene_part
            for b in part.bodies.values():
                b.group = b.group or (path.stem if len(part.bodies) > 1 else "")
            ids += self.insert(part, f"Import {path.name}", rest_on_ground=True)
            warnings += r.warnings
        self.session.select(ids)
        self.window.frame(ids)
        self.say("ok", f"Imported {len(ids)} part{'s' * (len(ids) != 1)}")
        for w in dict.fromkeys(warnings):
            self.say("warning", w)

    def insert(self, part, label, rest_on_ground=False) -> list[str]:
        self.session.stop_to_edit()             # the free place depends on where the parts are now
        return self.session.insert_scene(part, label, free_offset(self.session.scene, part, rest_on_ground))

    def insert_hand(self, side="right", length=0.19):
        from ..templates.hand import build_hand
        ids = self.insert(build_hand(side=side, length=length), f"Insert {side} hand")
        self.window.frame(ids)
        return ids

    def insert_example(self, key):
        from ..templates.examples import EXAMPLES
        e = next(e for e in EXAMPLES if e.key == key)
        ids = self.insert(e.build(), f"Insert {e.title}")
        self.window.frame(ids)

    def decompose(self, body_id: str):
        """Convex pieces for a mesh body, on the worker thread."""
        from ..io import importers
        body = self.session.scene.bodies.get(body_id)
        if not body or body.shape != "mesh":
            return
        if self.task and self.task.running:
            self.say("info", "Another task is still running.")
            return
        asset = self.session.scene.assets[body.asset]
        progress = dialogs.ProgressDialog(self.window, "Preparing precise collisions", body.name)
        warnings = []
        self.task = task = Task(lambda report: importers.decompose_asset(asset, progress=report, warnings=warnings), self)
        task.progressed.connect(progress.show_progress)
        progress.cancelled.connect(task.cancel)
        task.succeeded.connect(lambda new: self._decomposed(asset, new, warnings))
        task.failed.connect(lambda e: self.say("error", str(e) or type(e).__name__))
        task.ended.connect(lambda: progress.accept())
        progress.open()

    def _decomposed(self, old, new, warnings=()):
        from dataclasses import replace

        from ..model import new_id
        asset = replace(new, id=new_id("asset"))         # assets are immutable: undo still refers to the old one
        with self.session.edit("Precise collisions") as s:
            s.assets[asset.id] = asset
            for b in s.bodies.values():
                if b.asset == old.id:
                    b.asset = asset.id
        self.say("ok", f"Collision shape now uses {max(1, len(asset.hulls))} convex pieces")
        for w in warnings:
            self.say("warning", w)

    # -- exporting ----------------------------------------------------------------------------
    def export(self, path=None):
        if not self.session.scene.bodies:
            self.say("info", "There is nothing to export yet.")
            return
        path = path or dialogs.ask_save_file(self.window, "Export 3D model", str(Path(self.folder()) / f"{self.name}.glb"),
                                             "glTF binary (*.glb)")
        if not path:
            return
        path = str(path) if str(path).lower().endswith(".glb") else f"{path}.glb"
        try:
            from ..io.export import export_scene_glb
            scene = self.session.scene.snapshot()       # as it stands now, also in the middle of a run
            for i, (p, q) in self.session.engine.poses().items():
                scene.bodies[i].position, scene.bodies[i].rotation = p.tolist(), q.tolist()
            export_scene_glb(scene, path)
        except Exception as e:
            self.say("error", f"Could not export: {e}")
        else:
            self.say("ok", f"Exported {Path(path).name}")

    # -- recovery --------------------------------------------------------------------------------
    def offer_recovery(self):
        left = self.autosave.leftovers()
        if not left:
            return
        file, meta = left[0]
        when = time.strftime("%d %b, %H:%M", time.localtime(meta.get("time", 0)))
        self.say("warning", f"Unsaved work from {when} was found: “{meta.get('name', 'Untitled')}”.",
                 [("Recover", lambda: self.recover(file)), ("Discard", lambda: self.autosave.remove(file))], sticky=True)

    def recover(self, file: Path):
        from ..io.project import load_project
        if not self.may_discard():
            return
        try:
            scene = load_project(file)
        except Exception as e:
            self.say("error", f"The recovered copy could not be read: {e}")
            return
        self.session.replace_scene(scene)       # no path: saving asks where, the original file stays as it was
        with self.session.edit("Recovered changes"):
            pass                                # marks the document as unsaved
        self.autosave.run(wait=True)            # safe again under our own name before dropping the old copy
        self.autosave.remove(file)
        self.window.frame()

    def shutdown(self):
        if self.task:
            self.task.cancel()
        self.autosave._timer.stop()
        self.autosave.clear()
