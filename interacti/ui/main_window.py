"""The main window: owns the layout and the actions, and wires the viewport and panels to the Session."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QByteArray, QEvent, QPoint, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractSpinBox, QApplication, QComboBox, QDockWidget, QLabel, QLineEdit, QMainWindow, QMenu, QMenuBar,
    QPlainTextEdit, QStatusBar, QTabWidget, QTextEdit, QToolButton, QWidget,
)

from ..mathx import quat_normalize
from ..session import Session
from ..viewport.widget import Tool, Viewport
from . import dialogs, theme
from .ai_join import AIJoin
from .clearance import ClearanceTool
from .constraint_tool import TYPES, ConstraintTool
from .files import Files
from .inspector import InspectorPanel
from .motion_panel import MotionPanel
from .overlay import Workspace, hbox, label, tool_button, vbox
from .pose_panel import PosePanel
from .scene_tree import SceneTree
from .theme import icon
from .mate import attach_mate_tool
from .top_bar import MODES, SPEEDS, ChoiceMenu, TopBar, fill_connect_menu
from .welcome import Welcome
from .widgets import Slider
from .world_panel import WorldPanel

IDENTITY = np.array([1.0, 0, 0, 0])
PRIMITIVES = (("box", "Box"), ("sphere", "Sphere"), ("cylinder", "Cylinder"), ("capsule", "Capsule"), ("cone", "Cone"))
DISPLAY = (("grid", "Grid", True), ("constraints", "Joints", True),
           ("all_joints", "Show all joints", False), ("limits", "Joint limits", True),
           ("contacts", "Contact points", False), ("forces", "Contact forces", False), ("shadows", "Shadows", True), ("labels", "Labels", False),
           ("wireframe", "Wireframe", False), ("xray", "See-through parts", False), ("axes", "Part axes", False),
           ("collision_shapes", "Show collision shapes", False))
SNAP_MOVE = (0.0005, 0.001, 0.005, 0.01, 0.05, 0.1)
SNAP_TURN = (1, 5, 15, 30, 45, 90)
GROUPS = ("Simulation", "Tools", "Edit", "Build", "View", "File")
LAYOUT_VERSION = 1


class DockTitle(QWidget):
    def __init__(self, text: str, close: QAction):
        super().__init__()
        self.setObjectName("Dock")
        self.setAttribute(Qt.WA_StyledBackground)
        row = hbox(self, (12, 5, 6, 3), 6)
        t = label(text.upper())
        t.setObjectName("DockTitle")
        row.addWidget(t)
        row.addStretch(1)
        x = tool_button(icon_name="close", tip=f"Hide ({close.shortcut().toString()})", size=13)
        x.clicked.connect(lambda: close.setChecked(False))
        row.addWidget(x)


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings or QSettings("Interacti", "Interacti")
        self.session = session or Session(parent=self)
        self.mode = "balanced"
        self.tool = Tool.MOVE
        self.world_aligned = False
        self.display = {k: self._flag(f"display/{k}", on) for k, _, on in DISPLAY}
        self._scene_stale = self._frame_stale = True
        self._gizmo_active = False
        self._closing = False
        self._tabbed = False                    # the focus arrived through the Tab key
        self.setObjectName("MainWindow")
        self.setMinimumSize(960, 600)
        self.resize(1440, 860)
        self.setAcceptDrops(True)

        self.viewport = Viewport()
        self.workspace = Workspace(self.viewport)
        self.setCentralWidget(self.workspace)
        self.files = Files(self)
        self.constraint_tool = ConstraintTool(self.session, self.viewport)
        self.workspace.add_card(self.constraint_tool)
        self.mate = attach_mate_tool(self.session, self.viewport, self.workspace)
        self.clearance = ClearanceTool(self.session, self.viewport)
        self.workspace.add_card(self.clearance)
        self.ai_join = AIJoin(self)
        self.welcome = Welcome()
        self.workspace.set_centre(self.welcome)

        self.acts: dict[str, QAction] = {}
        self.act_groups: dict[str, list[str]] = {g: [] for g in GROUPS}
        self._make_actions()
        self._make_menus()
        self.top_bar = TopBar(self)
        head = QWidget()
        head.setObjectName("Dock")
        col = vbox(head, spacing=0)
        col.addWidget(self.menu_bar)
        col.addWidget(self.top_bar)
        self.setMenuWidget(head)
        self._make_view_bar()
        self._make_docks()
        self._make_status()
        self._wire()

        self._flush_timer = QTimer(self, singleShot=True, interval=0)
        self._flush_timer.timeout.connect(self.flush)
        QApplication.instance().installEventFilter(self)
        self._restore()
        self._document_changed()
        self._state_changed()
        self.flush()

    # -- actions ----------------------------------------------------------------------
    def _flag(self, key, default) -> bool:
        return str(self.settings.value(key, default)).lower() in ("true", "1")

    def _act(self, key, text, slot=None, keys=(), ic=None, group=None, tip="", check=None):
        a = QAction(text, self)
        if ic:
            a.setIcon(icon(ic))
        keys = [keys] if isinstance(keys, str) else list(keys)
        a.setShortcuts([QKeySequence(k) for k in keys])
        shown = QKeySequence(keys[0]).toString(QKeySequence.NativeText) if keys else ""
        plain = text.replace("&", "").rstrip("…")
        a.setToolTip((tip or plain) + (f"  ({shown})" if shown else ""))
        if check is not None:
            a.setCheckable(True)
            a.setChecked(check)
            if slot:
                a.toggled.connect(slot)
        elif slot:
            a.triggered.connect(lambda *_: slot())
        self.addAction(a)
        self.acts[key] = a
        if group and keys:
            self.act_groups[group].append(key)
        return a

    def _make_actions(self):
        s, A, f = self.session, self._act, self.files
        A("simulate", "Simulation on", self._set_simulation, "Space", None, "Simulation", check=False)
        A("reset", "Reset pose", s.reset, "Home", "reset", "Simulation",
          "Turn the simulation off and put every part back to its reference pose")
        A("save_pose", "Save current pose as reference", s.save_reference, "Shift+Home", "keep_pose", "Simulation")
        A("gravity", "Gravity", self._set_gravity, "Shift+G", "gravity", "Simulation", "Gravity on or off", check=True)
        A("collisions", "Collisions", self._set_collisions, "Shift+C", "collisions", "Simulation",
          "Collisions on or off, for all parts and the ground", check=True)
        A("pause", "Pause", self._set_paused, "Shift+Space", "pause", "Simulation", "Pause or continue. The simulation stays on",
          check=False)
        A("step", "Single step", s.step, ".", "step", "Simulation", "Advance by one time step, paused")

        tools = QActionGroup(self)
        for key, tool, text, keys, tip in (
            ("select", Tool.SELECT, "Select", "V", "Select"), ("move", Tool.MOVE, "Move", ("M", "G"), "Move"),
            ("rotate", Tool.ROTATE, "Rotate", "R", "Rotate"), ("scale", Tool.SCALE, "Scale", "S", "Scale")):
            a = A(key, text, None, keys, key, "Tools", tip, check=tool is self.tool)
            a.triggered.connect(lambda *_, t=tool: self.set_tool(t))
            tools.addAction(a)
        A("snap", "Snap to steps", self._apply_snap, "X", "snap", "Tools", "Snap to steps. Right click to choose their size", check=False)
        A("assembly", "Move joined parts together", lambda on: setattr(s, "move_assembly", on), "J", "assembly", "Tools",
          "Move joined parts together. Off: only the selected part moves, and its joints stay in place", check=False)
        A("world_axes", "Align handles with the world", self._set_world_aligned, "L", None, "Tools", check=False)
        A("escape", "Cancel / deselect", self.escape, "Esc", None, "Tools")
        self.confirm_keys = A("confirm", "Create the joint or mate being placed", self._confirm, ("Return", "Enter"), None, "Tools")
        self.confirm_keys.setEnabled(False)

        A("undo", "Undo", s.undo, "Ctrl+Z", "undo", "Edit")
        A("redo", "Redo", s.redo, ("Ctrl+Shift+Z", "Ctrl+Y"), "redo", "Edit")
        A("duplicate", "Duplicate", s.duplicate_selection, "Ctrl+D", "duplicate", "Edit")
        A("delete", "Delete", s.delete_selection, ("Del", "Backspace"), "trash", "Edit")
        A("select_all", "Select all", s.select_all, "Ctrl+A", None, "Edit")
        A("rename", "Rename", self.rename, "F2", "rename", "Edit")
        A("hide", "Hide", self.toggle_hidden, "H", "eye_off", "Edit", "Hide or show the selected parts")
        A("show_all", "Show all parts", self.show_all, "Shift+H", "eye", "Edit")
        A("static", "Static (never moves)", self.toggle_static, "T", "pin", "Edit")
        A("drop", "Drop to ground", s.drop_to_ground, "End", "drop", "Edit")
        A("couple", "Couple two joints…", self.couple_selection, (), "coupling")

        A("add_menu", "Add a part", lambda: self._pop(self.top_bar.add), "A", "add", "Build")
        A("connect_menu", "Connect parts", lambda: self._pop(self.top_bar.connect_button), "C", "connect", "Build")
        A("mate", "Mate parts…", self.begin_mate, "P", "mate", "Build", "Line up two parts by clicking a hole, shaft or flat side on each, and join them")
        A("ai_join", "Join with AI…", self.ai_join.begin, "Ctrl+J", "ai", "Build", "Describe how two parts should move, and let AI propose the joint")
        for shape, text in PRIMITIVES:
            A(f"add_{shape}", text, lambda k=shape: self.add_primitive(k), (), shape)
        A("import", "Import CAD or mesh…", f.import_files, "Ctrl+I", "import", "Build")
        A("hand", "Articulated hand…", self.show_hand_dialog, (), "hand")

        A("frame", "Frame selection", self.frame_selection, "F", "frame", "View", "Fit the selection, or everything, in view")
        A("inspect_clearance", "Inspect clearance…", self.inspect_clearance, "I", "clearance", "View",
          "Measure the gap between two parts while they move, and see where they touch")
        A("frame_all", "Frame everything", lambda: self.frame(), "Shift+F", None, "View")
        for name, keys in (("front", "1"), ("back", "Ctrl+Shift+1"), ("right", "3"), ("left", "Ctrl+Shift+3"),
                           ("top", "7"), ("bottom", "Ctrl+Shift+7"), ("iso", "0")):
            A(f"view_{name}", "Isometric" if name == "iso" else name.capitalize(), lambda n=name: self.viewport.view(n), keys, None, "View")
        for key, text, on in DISPLAY:
            A(f"show_{key}", text, lambda v, k=key: self._set_display(k, v), (), None, check=self.display[key])
        A("theme", "Light theme", lambda on: self.set_theme("light" if on else "dark"), (), None,
          check=theme.current_theme() == "light")
        for i, (key, text, _) in enumerate(MODES, 1):
            A(f"mode_{key}", f"{text} mode", lambda k=key: self.set_mode(k), f"Ctrl+{i}", None, "View")

        A("new", "New", f.new, "Ctrl+N", "file", "File")
        A("open", "Open…", lambda: f.open(), "Ctrl+O", "open", "File")
        A("save", "Save", f.save, "Ctrl+S", "save", "File")
        A("save_as", "Save as…", f.save_as, "Ctrl+Shift+S", None, "File")
        A("export", "Export 3D model (GLB)…", lambda: f.export(), "Ctrl+E", "export", "File")
        A("examples", "Examples…", self.show_examples, "Ctrl+Shift+O", "gallery", "File")
        A("quit", "Quit", self.close, "Ctrl+Q", None, "File")
        A("shortcuts", "Keyboard shortcuts", self.show_shortcuts, "F1", "keyboard", "File")
        A("about", "About Interacti", lambda: dialogs.AboutDialog(self).open(), (), "info")

    def _make_menus(self):
        a = self.acts
        self.menu_bar = bar = QMenuBar()
        bar.setNativeMenuBar(False)

        def menu(title, *keys, parent=None):
            m = (parent or bar).addMenu(title)
            m.setToolTipsVisible(False)
            for k in keys:
                m.addSeparator() if k is None else m.addMenu(k) if isinstance(k, QMenu) else m.addAction(a[k])
            return m

        self.recent_menu = QMenu("Open recent", self)
        self.recent_menu.setIcon(icon("folder"))
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        menu("&File", "new", "open", self.recent_menu, "examples", None, "save", "save_as", None, "import", "export", None, "quit")

        self.snap_menu = QMenu("Snap size", self)
        self.snap_menu.setIcon(icon("snap"))
        self._fill_snap()
        menu("&Edit", "undo", "redo", None, "duplicate", "rename", "delete", "select_all", None, "drop", "static", "hide",
             "show_all", None, "snap", self.snap_menu, "assembly", "world_axes")

        self.template_menu = QMenu("Template", self)
        self.template_menu.setIcon(icon("gallery"))
        self.template_menu.aboutToShow.connect(self._fill_templates)
        self.add_menu = QMenu("Add", self)
        for shape, _ in PRIMITIVES:
            self.add_menu.addAction(a[f"add_{shape}"])
        self.add_menu.addSeparator()
        self.add_menu.addAction(a["import"])
        self.add_menu.addAction(a["hand"])
        self.add_menu.addMenu(self.template_menu)
        self.connect_menu = ChoiceMenu("Connect", self)
        fill_connect_menu(self.connect_menu, self.begin_constraint)
        self.connect_menu.addSeparator()
        self.connect_menu.add_choice("mate", "Mate parts", "Line up holes, shafts or flat sides, then join", self.begin_mate)
        self.connect_menu.add_choice("ai", "Join with AI…", "Describe the motion and get a joint to review", self.ai_join.begin)
        insert = bar.addMenu("&Insert")
        for act in self.add_menu.actions():
            insert.addAction(act)
        insert.addSeparator()
        insert.addAction(a["mate"])
        joints = insert.addMenu(icon("connect"), "Joint or link")
        for key, (title, _) in TYPES.items():
            joints.addAction(icon(key), title, lambda k=key: self.begin_constraint(k))
        insert.addAction(a["ai_join"])
        insert.addAction(a["couple"])

        self.time_menu = QMenu("Time", self)
        self.time_menu.setIcon(icon("step"))
        for k in ("pause", "step"):
            self.time_menu.addAction(a[k])
        self.time_menu.addSeparator()
        self.speed_acts = {}
        group = QActionGroup(self.time_menu)
        for v in SPEEDS:
            act = self.speed_acts[v] = self.time_menu.addAction(f"Speed {v:g}×")
            act.setCheckable(True)
            act.triggered.connect(lambda _=False, v=v: self.session.set_speed(v))
            group.addAction(act)
        group.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)     # the World panel allows speeds in between
        menu("&Simulation", "simulate", None, "reset", "save_pose", None, "gravity", "collisions", None, self.time_menu, None,
             "show_contacts", "show_forces")
        self.display_menu = QMenu("Show", self)
        self.display_menu.setIcon(icon("eye"))
        for key, _, _ in DISPLAY:
            self.display_menu.addAction(a[f"show_{key}"])
        self.angle_menu = QMenu("View from", self)
        for name in ("iso", "front", "back", "left", "right", "top", "bottom"):
            self.angle_menu.addAction(a[f"view_{name}"])
        self.panels_menu = QMenu("Panels", self)
        menu("&View", "frame", "frame_all", self.angle_menu, self.display_menu, "show_collision_shapes",
             "inspect_clearance", None,
             self.panels_menu, None, *(f"mode_{k}" for k, _, _ in MODES), None, "theme")
        menu("&Help", "shortcuts", "examples", None, "about")

    def _make_view_bar(self):
        lay = self.workspace.view_layout
        lay.addWidget(tool_button(self.acts["frame"]))
        lay.addWidget(tool_button(self.acts["inspect_clearance"]))
        for ic, tip, m in (("camera", "View from a direction", self.angle_menu), ("eye", "Choose what is shown", self.display_menu)):
            b = tool_button(icon_name=ic, tip=tip)
            b.setPopupMode(QToolButton.InstantPopup)
            b.setMenu(m)
            lay.addWidget(b)

    def _make_docks(self):
        s = self.session
        self.tree = SceneTree(s)
        self.inspector, self.pose, self.world, self.motion = InspectorPanel(s), PosePanel(s), WorldPanel(s), MotionPanel(s)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.tabBar().setExpanding(False)
        for w, title in ((self.inspector, "Inspector"), (self.pose, "Pose"), (self.world, "World")):
            self.tabs.addTab(w, title)
        self.docks: dict[str, QDockWidget] = {}
        self.setDockNestingEnabled(False)
        for key, title, widget, area, shortcut in (
            ("scene", "Scene", self.tree, Qt.LeftDockWidgetArea, "F6"),
            ("properties", "Properties", self.tabs, Qt.RightDockWidgetArea, "F7"),
            ("motion", "Motion", self.motion, Qt.BottomDockWidgetArea, "F8")):
            d = QDockWidget(title, self)
            d.setObjectName(f"dock_{key}")
            d.setFeatures(QDockWidget.NoDockWidgetFeatures)
            d.setAllowedAreas(area)
            a = self._act(f"panel_{key}", f"{title} panel", lambda on, k=key: self._show_panel(k, on), shortcut, None, "View", check=True)
            self.panels_menu.addAction(a)
            if key == "properties":
                blank = QWidget()                       # the tabs are title enough
                blank.setFixedHeight(0)
                d.setTitleBarWidget(blank)
                x = tool_button(icon_name="close", tip=f"Hide ({shortcut})", size=13)
                x.clicked.connect(lambda _=False, act=a: act.setChecked(False))
                corner = QWidget()
                hbox(corner, (0, 5, 6, 3)).addWidget(x)
                self.tabs.setCornerWidget(corner)
            else:
                d.setTitleBarWidget(DockTitle(title, a))
            d.setWidget(widget)
            self.addDockWidget(area, d)
            self.docks[key] = d
        self.tree.setMinimumWidth(190)
        self.tabs.setMinimumWidth(280)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        self.default_layout()

    def default_layout(self):
        self.resizeDocks([self.docks["scene"], self.docks["properties"]], [236, 320], Qt.Horizontal)
        self.resizeDocks([self.docks["motion"]], [222], Qt.Vertical)

    def _make_status(self):
        bar = QStatusBar()
        bar.setSizeGripEnabled(False)
        self.setStatusBar(bar)
        self.hint = QLabel()
        self.count = QLabel()
        self.warn = tool_button(icon_name="warning", tip="Show the notes about this model", size=15)
        self.warn.setIcon(icon("warning", "warning"))
        self.warn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.warn.clicked.connect(lambda: [self.workspace.toast("warning", w) for w in self.session.engine.warnings[:3]])
        bar.addWidget(self.hint, 1)
        bar.addPermanentWidget(self.warn)
        bar.addPermanentWidget(self.count)

    # -- wiring ----------------------------------------------------------------------------
    def _wire(self):
        s, v, c = self.session, self.viewport, self.constraint_tool
        s.scene_changed.connect(self._scene_dirty)
        s.transform_changed.connect(self._transform_changed)
        s.scene_replaced.connect(self._replaced)
        s.selection_changed.connect(self._selection_changed)
        s.state_changed.connect(self._state_changed)
        s.frame.connect(self._frame_dirty)
        s.history_changed.connect(self._document_changed)
        s.message.connect(self.workspace.toast)
        s.limits_changed.connect(self._limits_changed)

        v.body_clicked.connect(lambda i, add: self._clicked("bodies", i, add))
        v.constraint_clicked.connect(lambda i, add: self._clicked("constraints", i, add))
        v.constraint_activated.connect(self._inspect_constraint)
        v.limits_edited.connect(self._limits_edited)
        v.limits_drag_started.connect(s.begin_limit_drag)
        v.limits_drag_finished.connect(s.end_limit_drag)
        v.surface_picked.connect(self._picked)
        v.drag_started.connect(lambda i, p: (s.begin_drag(i, p), s.select([i])))
        v.drag_moved.connect(s.move_drag)
        v.drag_finished.connect(s.end_drag)
        v.gizmo_started.connect(self._gizmo_started)
        v.gizmo_changed.connect(self._gizmo_changed)
        v.gizmo_finished.connect(self._gizmo_finished)
        v.context_requested.connect(self._viewport_menu)
        v.files_dropped.connect(self.drop_files)

        c.finished.connect(self._constraint_tool_closed)
        c.created.connect(lambda cid: self.tabs.setCurrentWidget(self.inspector))
        c.hint_changed.connect(lambda _: self._update_hint())
        self.mate.finished.connect(self._constraint_tool_closed)
        self.mate.created.connect(lambda cid: self.tabs.setCurrentWidget(self.inspector))
        self.mate.hint_changed.connect(lambda _: self._update_hint())
        self.clearance.closed.connect(self.workspace.arrange)
        self.ai_join.changed.connect(lambda: (self._update_hint(), self._frame_dirty()))
        self.inspector.pick_anchor_requested.connect(self.begin_reanchor)
        self.inspector.decompose_requested.connect(self.files.decompose)
        self.tree.context_requested.connect(self._tree_menu)
        self.tree.activated.connect(self._tree_activated)
        self.workspace.pill.continue_clicked.connect(s.play)
        self.workspace.pill.off_clicked.connect(s.stop)
        w = self.welcome
        w.add_requested.connect(lambda: self.add_menu.popup(w.buttons["add"].mapToGlobal(QPoint(0, w.buttons["add"].height() + 4))))
        w.import_requested.connect(self.files.import_files)
        w.examples_requested.connect(self.show_examples)
        w.hand_requested.connect(self.show_hand_dialog)
        w.recent_requested.connect(self.files.open)
        self.files.recent_changed.connect(self._update_recent)
        self._update_recent()

    def _update_recent(self):
        self.welcome.set_recent(self.files.recent())
        self.workspace.arrange()

    def _scene_dirty(self):
        self._scene_stale = self._frame_stale = True
        self._flush_timer.start()

    def _transform_changed(self):
        self.viewport.update_scene(self.session.scene)
        self._frame_dirty()

    def _frame_dirty(self):
        self._frame_stale = True
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def flush(self):
        """Bring the viewport up to date. Runs at most once per event loop turn, however many signals arrived."""
        self._flush_timer.stop()
        s, v = self.session, self.viewport
        if self._scene_stale:
            self._scene_stale = False
            v.set_scene(s.scene)
            v.set_selection(s.selected_bodies, s.selected_constraints)
            self._scene_updated()
        if self._frame_stale:
            self._frame_stale = False
            v.set_poses(self.mate.posed(s.poses()))
            if self.display["constraints"] or self.display["limits"]:
                # During an OFF transform the scene is ahead of the engine; glyphs derive values from the scene.
                v.set_constraint_values({} if s.transforming else self._constraint_values())
            v.set_contacts(s.engine.contacts() if self.display["contacts"] or self.display["forces"] else [])
            v.set_drag_line(s.engine.drag_line)
            self._place_gizmo()
            self.top_bar.show_time(s.engine.time)
            if self.workspace.pill.isVisible():
                self._update_pill()

    def _constraint_values(self):
        out = {}
        for cid in self.session.scene.constraints:
            st = self.session.engine.constraint_state(cid)
            if st is not None:
                out[cid] = (st.value, st.value2)
        return out

    def _scene_updated(self):
        s = self.session.scene
        n, m = len(s.bodies), len(s.constraints)
        self.count.setText(f"{n} part{'s' * (n != 1)}  ·  {m} joint{'s' * (m != 1)}")
        self.welcome.setVisible(not n and not self.constraint_tool.active)
        for key, on in (("gravity", s.world.gravity_enabled), ("collisions", s.collisions_enabled)):
            with _quiet(self.acts[key]):
                self.acts[key].setChecked(on)
        self._update_hint()
        self._update_warnings()
        self._update_actions()

    def _update_warnings(self):
        n = len(self.session.engine.warnings)
        self.warn.setVisible(n > 0 and self.mode != "simple")
        self.warn.setText(f"{n} note{'s' * (n != 1)}")

    def _replaced(self):
        self.constraint_tool.cancel()
        self.mate.cancel()
        self.clearance.close_card()
        for t in list(self.workspace.toasts):
            if not t.sticky:
                t.dismiss()
        self._scene_updated()           # the new scene's switches and actions take effect before the next event loop turn

    def _document_changed(self):
        s = self.session
        self.setWindowTitle(f"{self.files.name}[*] – Interacti")
        self.setWindowModified(s.dirty)
        for key, text in (("undo", s.undo_label), ("redo", s.redo_label)):
            self.acts[key].setEnabled(text is not None)
            self.acts[key].setText(f"{key.capitalize()} {text[0].lower() + text[1:]}" if text else key.capitalize())
        self._update_actions()          # edits that change reset / reference availability take effect at once

    def _state_changed(self):
        s = self.session
        self.viewport.physics_drag = s.playing
        self.top_bar.show_state(s.simulating, s.paused, s.speed)
        self._show_simulation()
        self._auto_move_selected_joint()
        for v, act in self.speed_acts.items():
            act.setChecked(v == s.speed)
        self._document_changed()                # undo may now take back the run
        with _quiet(self.acts["assembly"]):
            self.acts["assembly"].setChecked(s.move_assembly)
        self._update_pill()
        self._update_hint()
        self._update_actions()
        self._update_warnings()
        self._frame_dirty()

    def _update_pill(self):
        s = self.session
        text = f"Simulation paused at {s.engine.time:.2f} s"
        if s.paused != self.workspace.pill.isVisible() or text != self.workspace.pill.text.text():
            self.workspace.pill.text.setText(text)
            self.workspace.pill.setVisible(s.paused)
            self.workspace.arrange()

    def _selection_changed(self):
        s = self.session
        self.viewport.set_selection(s.selected_bodies, s.selected_constraints)
        self._auto_move_selected_joint()
        self._update_hint()
        self._update_actions()
        self._frame_dirty()

    def _auto_move_selected_joint(self):
        """Show the Move arrows for one selected joint when the Select tool is active during assembly."""
        s = self.session
        if (self.tool is Tool.SELECT and s.editable and not s.simulating
                and not s.selected_bodies and len(s.selected_constraints) == 1
                and not self.constraint_tool.active and not self.mate.active
                and not self.ai_join.picking and self.viewport.tool is not Tool.PICK
                and not self._gizmo_active):
            self.set_tool(Tool.MOVE)

    def _update_actions(self):
        s = self.session
        bodies, any_ = bool(s.selected_bodies), bool(s.selected_bodies or s.selected_constraints)
        for k in ("duplicate", "hide", "static", "drop"):
            self.acts[k].setEnabled(bodies)
        self.acts["drop"].setEnabled(bodies and s.editable)
        self.acts["reset"].setEnabled(s.can_reset)
        self.acts["save_pose"].setEnabled(s.can_save_reference)
        self.acts["delete"].setEnabled(any_)
        self.acts["rename"].setEnabled(any_)
        self.acts["couple"].setEnabled(len(s.selected_constraints) == 2 and not bodies)
        self.acts["couple"].setVisible(self.mode != "simple")

    # -- viewport events ---------------------------------------------------------------------
    def _clicked(self, kind, id, additive):
        if id is None:
            if not additive:
                self.session.select()
        else:
            self.session.select(**{kind: [id]}, additive=additive)
            if kind == "constraints" and self.tabs.currentWidget() is not self.inspector:
                self.tabs.setCurrentWidget(self.inspector)

    def _inspect_constraint(self, cid):
        """Show one constraint in the Inspector, opening the panel and switching to it if needed."""
        s = self.session
        if cid not in s.scene.constraints:
            return
        if s.selected_constraints != [cid] or s.selected_bodies:
            s.select([], [cid])
        with _quiet(self.acts["panel_properties"]):
            self.acts["panel_properties"].setChecked(True)
        self.docks["properties"].setVisible(True)
        self.tabs.setCurrentWidget(self.inspector)
        self.inspector.refresh()

    def _tree_activated(self, kind, id):
        if kind == "constraint":
            self._inspect_constraint(id)

    def _limits_edited(self, cid, lower, upper, second):
        if cid in self.session.scene.constraints:
            self.session.set_limits(cid, lower, upper, second)

    def _limits_changed(self, cid):
        if cid in self.session.scene.constraints:
            self.viewport.refresh_limits(cid)

    def _picked(self, body, point, normal):
        if not self.ai_join.take(body, point, normal):
            self.constraint_tool.take(body, point, normal)

    def _gizmo_started(self):
        self._gizmo_active = self.session.begin_transform()

    def _gizmo_changed(self, d):
        if self._gizmo_active:
            self.session.update_transform(d.kind, d.translation, d.rotation, d.scale, d.pivot)

    def _gizmo_finished(self, committed):
        self._gizmo_active = False
        self.session.end_transform(committed)
        self.flush()                    # handles land on the final pose without a flicker

    def _place_gizmo(self):
        """At the selection's pivot; hidden whenever a drag could not be applied."""
        s = self.session
        if self._gizmo_active:
            return                      # the viewport moves its own handles during a drag
        frame = None
        if s.editable and not self.constraint_tool.active and not self.mate.active and not self.ai_join.picking \
                and self.tool in (Tool.MOVE, Tool.ROTATE, Tool.SCALE):
            bodies = [s.scene.bodies[i] for i in s.selected_bodies]
            if len(bodies) == 1:
                frame = s.scene.body_frame(bodies[0].id)
            elif bodies and self.tool is not Tool.SCALE:
                frame = np.mean([b.position for b in bodies], axis=0), IDENTITY
            elif bodies:
                frame = np.mean([b.position for b in bodies], axis=0), quat_normalize(bodies[-1].rotation)
            elif len(s.selected_constraints) == 1 and self.tool is not Tool.SCALE:
                frame = s.scene.world_frame(s.scene.constraints[s.selected_constraints[0]], "a")
            if frame and self.world_aligned and self.tool is not Tool.SCALE:
                frame = frame[0], IDENTITY
        if frame is None:
            self.viewport.set_gizmo_frame(None)
        else:
            self.viewport.set_gizmo_frame(*frame)

    # -- tools ----------------------------------------------------------------------------------
    def set_tool(self, tool: Tool):
        self.ai_join.cancel()
        self.mate.cancel()
        if self.constraint_tool.active:
            self.constraint_tool.cancel()
        self.tool = tool
        self.acts[tool.name.lower()].setChecked(True)
        self.viewport.set_tool(tool)
        self._update_hint()
        self._frame_dirty()

    def escape(self):
        if self._gizmo_active:          # let the viewport undo its own drag
            for t in (QEvent.KeyPress, QEvent.KeyRelease):
                QApplication.sendEvent(self.viewport, QKeyEvent(t, Qt.Key_Escape, Qt.NoModifier))
            if self._gizmo_active:
                self._gizmo_finished(False)
        elif self.constraint_tool.active:
            self.constraint_tool.cancel()
        elif self.mate.active:
            self.mate.cancel()
        elif not self.ai_join.cancel():
            if not (self.session.selected_bodies or self.session.selected_constraints):
                self.clearance.close_card()
            self.session.select()
            self.viewport.setFocus()

    def _set_world_aligned(self, on):
        self.world_aligned = on
        self._frame_dirty()

    def _apply_snap(self, *_):
        on = self.acts["snap"].isChecked()
        self.viewport.snap = (self.snap_step[0], np.radians(self.snap_step[1])) if on else None
        self._update_hint()

    def _fill_snap(self):
        self.snap_step = [float(self.settings.value("snap/move", 0.005)), float(self.settings.value("snap/turn", 15))]
        for i, (values, text) in enumerate(((SNAP_MOVE, lambda v: f"{v * 1000:g} mm"), (SNAP_TURN, lambda v: f"{v}°"))):
            if i:
                self.snap_menu.addSeparator()
            group = QActionGroup(self.snap_menu)
            for v in values:
                a = self.snap_menu.addAction(text(v))
                a.setCheckable(True)
                a.setChecked(abs(v - self.snap_step[i]) < 1e-9)
                a.triggered.connect(lambda _=False, i=i, v=v: self._set_snap(i, v))
                group.addAction(a)

    def _set_snap(self, i, v):
        self.snap_step[i] = v
        self.settings.setValue(("snap/move", "snap/turn")[i], v)
        self.acts["snap"].setChecked(True)
        self._apply_snap()

    def begin_constraint(self, type: str):
        self.ai_join.close()
        self.mate.cancel()
        self.constraint_tool.begin(type)
        self._constraint_tool_opened()

    def begin_reanchor(self, cid: str):
        self.ai_join.close()
        self.mate.cancel()
        self.constraint_tool.begin_reanchor(cid)
        self._constraint_tool_opened()

    def begin_mate(self):
        self.ai_join.close()
        self.constraint_tool.cancel()
        self.mate.begin()
        self._constraint_tool_opened()

    def inspect_clearance(self):
        self.ai_join.close()
        self.mate.cancel()
        self.constraint_tool.cancel()
        self.clearance.begin()
        self.workspace.arrange()

    def _confirm(self):
        (self.mate if self.mate.active else self.constraint_tool).confirm()

    def _constraint_tool_opened(self):
        on = self.constraint_tool.active or self.mate.active
        self.confirm_keys.setEnabled(on)
        if on:
            self.clearance.close_card()         # the cards share one place
        self.welcome.setVisible(not on and not self.session.scene.bodies)
        self._update_hint()
        self._frame_dirty()
        self.workspace.arrange()

    def _constraint_tool_closed(self):
        self.confirm_keys.setEnabled(False)
        self.viewport.set_tool(self.tool)
        self._auto_move_selected_joint()
        self._update_hint()
        self._frame_dirty()
        self.workspace.arrange()

    def _update_hint(self):
        s = self.session
        orbit = "Orbit: middle or right drag  ·  Zoom: wheel"
        chosen = bool(s.selected_bodies or s.selected_constraints)
        if self.constraint_tool.active:
            text = self.constraint_tool.prompt.text() + "   Esc cancels"
        elif self.mate.active:
            text = self.mate.prompt.text() + "   Esc cancels"
        elif self.ai_join.hint:
            text = self.ai_join.hint
        elif s.playing:
            still = "" if s.scene.world.gravity_enabled else "Gravity is off (Shift+G)  ·  "
            text = f"Drag a part to pull it  ·  {still}Space turns the simulation off  ·  {orbit}"
        elif s.paused:
            text = f"Paused. Shift+Space continues, Space turns the simulation off  ·  {orbit}"
        elif self.tool is Tool.SELECT or not chosen:
            text = f"Click a part or joint to select it, Ctrl adds more  ·  {orbit}"
        else:
            verb = {Tool.MOVE: "move", Tool.ROTATE: "turn", Tool.SCALE: "resize"}[self.tool]
            what = "the joint" if not s.selected_bodies else "the selection"
            text = f"Drag a handle to {verb} {what}" + (", in steps" if self.acts["snap"].isChecked() else "") + f"  ·  {orbit}"
        self.hint.setText(text)

    # -- commands ---------------------------------------------------------------------------------
    @staticmethod
    def _pop(button):
        if button.isEnabled():
            button.showMenu()

    def add_primitive(self, shape: str):
        first = not self.session.scene.bodies
        i = self.session.add_primitive(shape)
        if first:
            self.frame([i])
        self.viewport.setFocus()
        return i

    def frame(self, ids=None):
        self.flush()
        v = self.viewport
        v.camera.resize(v.width(), v.height())      # may still be unknown before the first paint
        v.frame(ids)

    def frame_selection(self):
        s = self.session
        ids = list(s.selected_bodies)
        for cid in s.selected_constraints:
            c = s.scene.constraints[cid]
            ids += [b for b in (c.body_a, c.body_b) if b]
        self.frame(list(dict.fromkeys(ids)) or None)

    def rename(self):
        self.acts["panel_scene"].setChecked(True)
        self.tree.rename_current()

    def _set_bodies(self, label, **values):
        with self.session.edit(label) as scene:
            for i in self.session.selected_bodies:
                for k, v in values.items():
                    setattr(scene.bodies[i], k, v)

    def _selected(self):
        return [self.session.scene.bodies[i] for i in self.session.selected_bodies]

    def toggle_hidden(self):
        if self._selected():
            show = not any(b.visible for b in self._selected())
            self._set_bodies("Show" if show else "Hide", visible=show)

    def show_all(self):
        with self.session.edit("Show all parts") as scene:
            for b in scene.bodies.values():
                b.visible = True

    def toggle_static(self):
        if self._selected():
            free = all(b.motion == "static" for b in self._selected())
            self._set_bodies("Make movable" if free else "Make static", motion="dynamic" if free else "static")

    def _set_gravity(self, on):
        with self.session.edit("Gravity on" if on else "Gravity off") as scene:
            scene.world.gravity_enabled = bool(on)

    def _set_collisions(self, on):
        with self.session.edit("Collisions on" if on else "Collisions off") as scene:
            scene.collisions_enabled = bool(on)

    def _set_simulation(self, on):
        self.session.set_simulating(on)
        self._show_simulation()         # the session may have refused, in the middle of a drag

    def _set_paused(self, on):
        self.session.pause() if on else self.session.play()

    def _show_simulation(self):
        s = self.session
        for key, on in (("simulate", s.simulating), ("pause", s.paused)):
            with _quiet(self.acts[key]):
                self.acts[key].setChecked(on)
        self.acts["pause"].setEnabled(s.simulating)

    def couple_selection(self):
        s = self.session
        if len(s.selected_constraints) != 2:
            return
        a, b = s.selected_constraints
        d = dialogs.CouplingDialog(self, s.scene.constraints[a], s.scene.constraints[b])
        d.accepted.connect(lambda: s.add_coupling(a, b, name=s.unique_name("Coupling", s.scene.couplings), **d.options()))
        d.open()

    def edit_coupling(self, cid):
        s = self.session
        c = s.scene.couplings[cid]
        d = dialogs.CouplingDialog(self, s.scene.constraints[c.leader], s.scene.constraints[c.follower], c.ratio, c.offset, True)

        def apply():
            with s.edit("Edit coupling") as scene:
                for k, v in d.options().items():
                    setattr(scene.couplings[cid], k, v)
        d.accepted.connect(apply)
        d.open()

    def show_examples(self):
        from ..templates.examples import EXAMPLES
        d = dialogs.ExamplesDialog(self, EXAMPLES)
        d.chosen.connect(self.files.open_example)
        d.open()

    def show_hand_dialog(self):
        d = dialogs.HandDialog(self)
        d.accepted.connect(lambda: self.files.insert_hand(**d.options()))
        d.open()

    def show_shortcuts(self):
        names = {"undo": "Undo", "redo": "Redo", "simulate": "Simulation on / off", "pause": "Pause / continue"}
        groups = {g: [(names.get(k) or self.acts[k].text().replace("&", "").rstrip("…"),
                       "  or  ".join(q.toString(QKeySequence.NativeText) for q in self.acts[k].shortcuts()))
                      for k in keys] for g, keys in self.act_groups.items()}
        dialogs.ShortcutsDialog(self, groups).open()

    def drop_files(self, paths):
        paths = [str(p) for p in paths]
        project = next((p for p in paths if p.lower().endswith(".interacti")), None)
        if project:
            self.files.open(project)
        elif paths:
            self.files.import_files(paths)

    # -- menus built on demand --------------------------------------------------------------------
    def _fill_recent(self):
        m = self.recent_menu
        m.clear()
        for p in self.files.recent():
            m.addAction(p.rsplit("/", 1)[-1], lambda p=p: self.files.open(p)).setToolTip(p)
        if m.isEmpty():
            m.addAction("Nothing yet").setEnabled(False)
        else:
            m.addSeparator()
            m.addAction("Clear list", self.files.clear_recent)

    def _fill_templates(self):
        from ..templates.examples import EXAMPLES
        self.template_menu.clear()
        for e in EXAMPLES:
            self.template_menu.addAction(e.title, lambda k=e.key: self.files.insert_example(k))

    def body_menu(self) -> QMenu:
        """For the current selection of parts."""
        a, s = self.acts, self.session
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        bodies = self._selected()
        m.addAction(a["frame"])
        joints = m.addMenu(icon("connect"), "Connect the two parts" if len(bodies) == 2 else "Connect to…")
        joints.setEnabled(len(bodies) in (1, 2))
        for key, (title, _) in TYPES.items():
            joints.addAction(icon(key), title, lambda k=key: self.begin_constraint(k))
        if len(bodies) in (1, 2):
            m.addAction(a["mate"])
            m.addAction(a["ai_join"])
            m.addAction(a["inspect_clearance"])
        m.addSeparator()
        for k in ("duplicate", "rename"):
            m.addAction(a[k])
        hidden = bodies and not any(b.visible for b in bodies)
        m.addAction(icon("eye" if hidden else "eye_off"), "Show" if hidden else "Hide", self.toggle_hidden)
        static = bodies and all(b.motion == "static" for b in bodies)
        m.addAction(icon("unlock" if static else "pin"), "Make movable" if static else "Make static", self.toggle_static)
        m.addAction(a["drop"])
        m.addAction("Move to folder…", self.move_to_folder)
        if len(s.scene.connected(bodies[-1].id)) > 1 if bodies else False:
            m.addAction(icon("assembly"), "Select everything joined to it",
                        lambda i=bodies[-1].id: s.select(s.scene.connected(i)))
        m.addSeparator()
        m.addAction(a["delete"])
        return m

    def constraint_menu(self) -> QMenu:
        a, s = self.acts, self.session
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        cons = [s.scene.constraints[i] for i in s.selected_constraints]
        m.addAction(a["frame"])
        if len(cons) == 1:
            m.addAction(icon("pick"), "Move anchor…", lambda: self.begin_reanchor(cons[0].id))
        m.addAction(a["rename"])
        on = any(c.enabled for c in cons)

        def switch():
            with s.edit("Disable joint" if on else "Enable joint") as scene:
                for c in cons:
                    scene.constraints[c.id].enabled = not on
        m.addAction(icon("power"), "Disable" if on else "Enable", switch)
        if self.mode != "simple":
            m.addAction(a["couple"])
        m.addSeparator()
        m.addAction(a["delete"])
        return m

    def coupling_menu(self, cid) -> QMenu:
        s = self.session
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        m.addAction(icon("coupling"), "Edit ratio…", lambda: self.edit_coupling(cid))

        def delete():
            with s.edit("Delete coupling") as scene:
                scene.couplings.pop(cid, None)
        m.addSeparator()
        m.addAction(icon("trash"), "Delete coupling", delete)
        return m

    def _viewport_menu(self, body, pos):
        if self.constraint_tool.active or self.mate.active or self.ai_join.picking:
            return
        s = self.session
        if body is not None:
            if body not in s.selected_bodies:
                s.select([body])
            self.body_menu().popup(pos)
            return
        hit = self.viewport.context_hit
        if hit is not None and hit.constraint in s.scene.constraints:
            if hit.constraint not in s.selected_constraints or s.selected_bodies:
                s.select([], [hit.constraint])
            self.constraint_menu().popup(pos)
            return
        self.empty_menu().popup(pos)

    def empty_menu(self) -> QMenu:
        m = QMenu(self)
        m.setAttribute(Qt.WA_DeleteOnClose)
        sub = m.addMenu(icon("add"), "Add")
        for shape, _ in PRIMITIVES:
            sub.addAction(self.acts[f"add_{shape}"])
        for k in ("import", None, "frame_all", "select_all", "show_all"):
            m.addSeparator() if k is None else m.addAction(self.acts[k])
        return m

    def _tree_menu(self, entry, pos):
        s = self.session
        kind, id = entry or (None, None)
        if kind == "coupling" and id in s.scene.couplings:
            self.coupling_menu(id).popup(pos)
        elif s.selected_bodies:
            self.body_menu().popup(pos)
        elif s.selected_constraints:
            self.constraint_menu().popup(pos)
        else:
            self.empty_menu().popup(pos)

    def move_to_folder(self):
        bodies = self._selected()
        if not bodies:
            return
        text = dialogs.ask_text(self, "Move to folder", "Folder name. Use / for a folder inside a folder.", bodies[-1].group)
        if text is not None:
            self._set_bodies("Move to folder", group="/".join(p.strip() for p in text.split("/") if p.strip()))

    # -- appearance ---------------------------------------------------------------------------------
    def set_mode(self, mode: str, remember=True):
        if mode not in {k for k, _, _ in MODES}:
            mode = "balanced"
        self.mode = mode
        self.top_bar.set_mode(mode)
        for p in (self.inspector, self.pose, self.world, self.motion, self.tree, self.constraint_tool):
            p.set_mode(mode)
        simple = mode == "simple"
        self.acts["scale"].setVisible(not simple)
        self.top_bar.tools["scale"].setVisible(not simple)
        self.acts["world_axes"].setVisible(not simple)
        if simple and self.tool is Tool.SCALE:
            self.set_tool(Tool.MOVE)
        for k in ("wireframe", "axes"):
            self.acts[f"show_{k}"].setVisible(not simple)
        with _quiet(self.acts["panel_motion"]):
            show = self._flag(f"motion/{mode}", mode == "engineering")
            self.acts["panel_motion"].setChecked(show)
            self.docks["motion"].setVisible(show)
        self._update_actions()
        self._update_warnings()
        if remember:
            self.settings.setValue("mode", mode)

    def _show_panel(self, key, on):
        self.docks[key].setVisible(on)
        if key == "motion":
            self.settings.setValue(f"motion/{self.mode}", on)

    def _set_display(self, key, on):
        self.display[key] = on
        self.settings.setValue(f"display/{key}", on)
        self.viewport.set_display(**{key: on})
        self._frame_dirty()

    def set_theme(self, name: str, remember=True):
        theme.apply_theme(QApplication.instance(), name)
        with _quiet(self.acts["theme"]):
            self.acts["theme"].setChecked(name == "light")
        self.viewport.set_theme(name)
        self.tree.refresh(force=True)
        if remember:
            self.settings.setValue("theme", name)

    # -- window state ----------------------------------------------------------------------------------
    def _restore(self):
        g = self.settings
        if g.value("layout/version") is not None and int(g.value("layout/version")) == LAYOUT_VERSION:
            self.restoreGeometry(g.value("layout/geometry", QByteArray()))
            self.restoreState(g.value("layout/state", QByteArray()), LAYOUT_VERSION)
        for key in ("scene", "properties"):
            with _quiet(self.acts[f"panel_{key}"]):
                self.acts[f"panel_{key}"].setChecked(not self.docks[key].isHidden())
        self.viewport.set_display(**self.display)
        self.viewport.set_tool(self.tool)
        self.viewport.set_theme(theme.current_theme())
        self._apply_snap()
        self.set_mode(str(g.value("mode", "balanced")), remember=False)

    def closeEvent(self, e):
        if not self._closing and not self.files.may_discard():
            e.ignore()
            return
        self._closing = True
        self.session.pause()
        self.constraint_tool.cancel()
        self.mate.cancel()
        self.ai_join.close()
        self.clearance.shutdown()
        self.settings.setValue("layout/version", LAYOUT_VERSION)
        self.settings.setValue("layout/geometry", self.saveGeometry())
        self.settings.setValue("layout/state", self.saveState(LAYOUT_VERSION))
        self.settings.sync()
        self.files.shutdown()
        QApplication.instance().removeEventFilter(self)
        super().closeEvent(e)

    # -- keyboard and drops -------------------------------------------------------------------------------
    def eventFilter(self, obj, e):
        t = e.type()
        if t == QEvent.FocusIn:
            self._tabbed = e.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason)
        elif t == QEvent.ShortcutOverride:
            w = QApplication.focusWidget()       # ask Qt: `obj` can arrive wrapped as the wrong Python type
            if w is None or w.window() is not self:
                return False
            mods = e.modifiers() & ~(Qt.ShiftModifier | Qt.KeypadModifier)
            if not mods and self._keeps(w, e.key()):
                e.accept()              # the widget gets the key, not the shortcut
                return True
        return False

    def _keeps(self, w, key) -> bool:
        if isinstance(w, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)) or (isinstance(w, QComboBox) and w.isEditable()):
            return key not in (Qt.Key_Escape, Qt.Key_Return, Qt.Key_Enter) and not Qt.Key_F1 <= key <= Qt.Key_F12
        if isinstance(w, (QAbstractButton, QComboBox)) and self._tabbed:
            return key in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter)
        if isinstance(w, Slider) and self._tabbed:
            return key in (Qt.Key_Home, Qt.Key_End, Qt.Key_PageUp, Qt.Key_PageDown)
        return False

    def dragEnterEvent(self, e):
        if any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.drop_files([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])


class _quiet:
    """Block the signals of a QObject for a moment."""

    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        self.was = self.obj.blockSignals(True)

    def __exit__(self, *_):
        self.obj.blockSignals(self.was)
        if isinstance(self.obj, QAction):
            self.obj.changed.emit()     # buttons showing the action still have to repaint
