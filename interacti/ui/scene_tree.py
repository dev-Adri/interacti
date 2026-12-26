"""Scene tree: parts by folder, joints and couplings. Selection is kept in step with the session both ways."""
from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLineEdit, QTreeWidget, QTreeWidgetItem, QWidget

from .overlay import label, vbox
from .theme import COLORS, icon

KIND, ID, PATH = Qt.UserRole, Qt.UserRole + 1, Qt.UserRole + 2
STORES = {"body": "bodies", "constraint": "constraints", "coupling": "couplings"}
FLAG = {"body": "visible", "constraint": "enabled", "coupling": "enabled"}
SECTIONS = (("body", "Parts"), ("constraint", "Joints"), ("coupling", "Couplings"))


CROWDED = 24


def body_tint(color) -> str:
    """The part's own colour, nudged towards the text colour so it stays legible."""
    t = QColor(COLORS["text"])
    mixed = [0.72 * a + 0.28 * b for a, b in zip(color[:3], (t.redF(), t.greenF(), t.blueF()))]
    return QColor.fromRgbF(*(min(1.0, max(0.0, v)) for v in mixed)).name()


class _Tree(QTreeWidget):
    toggle_requested = Signal(object)
    activate_requested = Signal(object)

    def mousePressEvent(self, e):
        item = self.itemAt(e.position().toPoint())
        if item and e.button() == Qt.LeftButton and self.columnAt(int(e.position().x())) == 1:
            self.toggle_requested.emit(item)        # a toggle never disturbs the selection
            return
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        p = e.position().toPoint()
        item = self.itemAt(p)
        if self.columnAt(int(e.position().x())) == 1:
            return self.mousePressEvent(e)
        if item and e.button() == Qt.LeftButton and item.data(0, ID):
            self.activate_requested.emit(item)      # names are edited with F2; double click inspects
            e.accept()
            return
        super().mouseDoubleClickEvent(e)

    def keyPressEvent(self, e):
        item = self.currentItem()
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and self.state() != QAbstractItemView.EditingState \
                and item and item.data(0, ID):
            self.activate_requested.emit(item)
            e.accept()
            return
        super().keyPressEvent(e)


class SceneTree(QWidget):
    context_requested = Signal(object, object)      # (kind, id) of the item under the cursor or None, global QPoint
    activated = Signal(str, str)                    # kind, id: double click on the icon area / Enter

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self._signature = None
        self._syncing = False
        self._mode = "balanced"
        self._collapsed: set[tuple] = set()
        self._items: dict[tuple, QTreeWidgetItem] = {}
        col = vbox(self, (8, 6, 4, 4), 6)
        self.filter = QLineEdit(placeholderText="Filter")
        self.filter.setClearButtonEnabled(True)
        self.filter.addAction(icon("search", "muted"), QLineEdit.LeadingPosition)
        self.filter.setAccessibleName("Filter the scene tree")
        self.filter.textChanged.connect(self._apply_filter)
        col.addWidget(self.filter)
        t = self.tree = _Tree()
        t.setAccessibleName("Scene")
        t.setColumnCount(2)
        t.setHeaderHidden(True)
        t.setIndentation(15)
        t.setIconSize(QSize(18, 18))
        t.setUniformRowHeights(True)
        t.setMouseTracking(True)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.setEditTriggers(QAbstractItemView.EditKeyPressed | QAbstractItemView.DoubleClicked)
        t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        t.setTextElideMode(Qt.ElideRight)
        t.header().setStretchLastSection(False)
        t.header().setMinimumSectionSize(20)
        t.header().setSectionResizeMode(0, QHeaderView.Stretch)
        t.header().setSectionResizeMode(1, QHeaderView.Fixed)
        t.header().resizeSection(1, 28)
        t.setContextMenuPolicy(Qt.CustomContextMenu)
        t.customContextMenuRequested.connect(self._context)
        t.itemSelectionChanged.connect(self._to_session)
        t.itemChanged.connect(self._renamed)
        t.toggle_requested.connect(self.toggle)
        t.activate_requested.connect(self._activated)
        t.itemCollapsed.connect(lambda i: self._collapsed.add(self._key(i)))
        t.itemExpanded.connect(lambda i: self._collapsed.discard(self._key(i)))
        col.addWidget(t, 1)
        self.empty = label("Nothing here yet.\nUse Add to create a part.", muted=True, wrap=True)
        self.empty.setAlignment(Qt.AlignCenter)
        col.addWidget(self.empty, 1)
        session.scene_changed.connect(self.refresh)
        session.scene_replaced.connect(self._replaced)
        session.selection_changed.connect(self._from_session)
        self.refresh()

    # -- building ------------------------------------------------------------
    @staticmethod
    def _key(item):
        return item.data(0, KIND), item.data(0, ID), item.data(0, PATH)

    def set_mode(self, mode: str):
        self._mode = mode
        self.refresh(force=True)

    def _replaced(self):
        self._collapsed.clear()
        self.filter.clear()
        self.refresh(force=True)
        if len(self._items) > CROWDED:          # start with an overview; selecting a part opens its folder
            for item in self._walk():
                if item.data(0, PATH):
                    item.setExpanded(False)

    def _state(self):
        s = self.session.scene
        return (
            tuple((b.id, b.name, b.group, b.shape, b.visible, b.motion, tuple(b.color)) for b in s.bodies.values()),
            tuple((c.id, c.name, c.group, c.type, c.enabled) for c in s.constraints.values()),
            tuple((c.id, c.name, c.enabled) for c in s.couplings.values()),
        )

    def refresh(self, *_, force=False):
        state = self._state()
        if state == self._signature and not force:
            return
        self._signature = state
        s = self.session.scene
        scroll = self.tree.verticalScrollBar().value()
        self._syncing = True
        with QSignalBlocker(self.tree):
            self.tree.clear()
            self._items.clear()
            for kind, title in SECTIONS:
                objects = getattr(s, STORES[kind])
                if not objects or (kind == "coupling" and self._mode == "simple"):
                    continue
                root = self._folder(None, kind, "", title)
                root.setText(0, f"{title}   {len(objects)}")
                folders = {"": root}
                for o in objects.values():
                    self._add(self._parent_for(kind, getattr(o, "group", ""), folders), kind, o)
                for path, item in folders.items():
                    self._show_flag(item, any(getattr(o, FLAG[kind]) for o in objects.values()
                                              if not path or f"{getattr(o, 'group', '')}/".startswith(f"{path}/")))
            for item in self._walk():
                if item.childCount():
                    item.setExpanded(self._key(item) not in self._collapsed)
        self._syncing = False
        self.tree.setVisible(bool(s.bodies or s.constraints))
        self.empty.setVisible(not (s.bodies or s.constraints))
        self._from_session(scroll=False)
        self._apply_filter()
        self.tree.verticalScrollBar().setValue(scroll)

    def _parent_for(self, kind, group, folders):
        path = ""
        for part in filter(None, (p.strip() for p in group.split("/"))):
            parent, path = folders[path], f"{path}/{part}" if path else part
            if path not in folders:
                folders[path] = self._folder(parent, kind, path, part)
        return folders[path]

    def _folder(self, parent, kind, path, title):
        item = QTreeWidgetItem(parent if parent is not None else self.tree, [title, ""])
        item.setData(0, KIND, f"{kind}-folder")
        item.setData(0, PATH, path)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        if parent is None:
            f = self.tree.font()
            f.setBold(True)
            f.setPixelSize(12)
            item.setFont(0, f)
            item.setForeground(0, QColor(COLORS["muted"]))
        else:
            item.setIcon(0, icon("folder", "muted"))
        return item

    def _add(self, parent, kind, o):
        item = QTreeWidgetItem(parent, [o.name, ""])
        item.setData(0, KIND, kind)
        item.setData(0, ID, o.id)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
        on = getattr(o, FLAG[kind])
        if kind == "body":
            item.setIcon(0, icon(o.shape, body_tint(o.color)))
            item.setToolTip(0, f"{o.name}\n{'Static: never moves' if o.motion == 'static' else 'Moves freely'}")
        else:
            item.setIcon(0, icon(o.type if kind == "constraint" else "coupling"))
            item.setToolTip(0, o.name + ("" if on else "\nDisabled"))
        if not on:
            item.setForeground(0, QColor(COLORS["disabled"]))
        self._show_flag(item, on)
        self._items[kind, o.id] = item

    def _show_flag(self, item, on):
        body = item.data(0, KIND).startswith("body")
        item.setIcon(1, icon("eye" if on else "eye_off", "muted" if on else "disabled") if body
                     else icon("power", "accent" if on else "disabled"))
        item.setToolTip(1, ("Hide" if on else "Show") if body else ("Disable" if on else "Enable"))

    def _walk(self, item=None):
        root = item or self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            child = root.child(i)
            yield child
            yield from self._walk(child)

    def contents(self, item) -> list[tuple[str, str]]:
        """The (kind, id) pairs an item stands for: itself, or everything in the folder."""
        if item.data(0, ID):
            return [(item.data(0, KIND), item.data(0, ID))]
        return [(i.data(0, KIND), i.data(0, ID)) for i in self._walk(item) if i.data(0, ID)]

    def item(self, kind: str, id: str):
        return self._items.get((kind, id))

    # -- filter -------------------------------------------------------------------
    def _apply_filter(self, *_):
        text = self.filter.text().strip().lower()

        def visit(item, inherited):
            hit = inherited or text in item.text(0).lower()
            below = [visit(item.child(i), hit and bool(item.data(0, PATH))) for i in range(item.childCount())]
            show = (any(below) or bool(hit and item.data(0, PATH))) if item.childCount() else hit
            item.setHidden(not show)
            if text and show and item.childCount():
                with QSignalBlocker(self.tree):
                    item.setExpanded(True)
            return show
        root = self.tree.invisibleRootItem()
        for i in range(root.childCount()):
            visit(root.child(i), False)
        if not text:
            with QSignalBlocker(self.tree):
                for item in self._walk():
                    if item.childCount():
                        item.setExpanded(self._key(item) not in self._collapsed)

    # -- selection ------------------------------------------------------------------
    def _activated(self, item):
        if not self._syncing and item.data(0, ID):
            self.activated.emit(item.data(0, KIND), item.data(0, ID))

    def _to_session(self):
        if self._syncing:
            return
        bodies, constraints = [], []
        for item in self.tree.selectedItems():
            for kind, id in self.contents(item):
                if kind == "coupling":
                    c = self.session.scene.couplings.get(id)
                    constraints += [i for i in (c.leader, c.follower) if i not in constraints] if c else []
                else:
                    target = bodies if kind == "body" else constraints
                    if id not in target:
                        target.append(id)
        current = self.tree.currentItem()       # the item just clicked becomes the primary selection
        if current and current.data(0, ID) in bodies:
            bodies.remove(current.data(0, ID))
            bodies.append(current.data(0, ID))
        self._syncing = True
        try:
            self.session.select(bodies, constraints)
        finally:
            self._syncing = False

    def _from_session(self, scroll=True):
        if self._syncing:
            return
        self._syncing = True
        s = self.session
        wanted = [self._items.get(("body", i)) for i in s.selected_bodies]
        wanted = [i for i in wanted + [self._items.get(("constraint", i)) for i in s.selected_constraints] if i]
        with QSignalBlocker(self.tree):
            self.tree.clearSelection()
            if wanted:
                self.tree.setCurrentItem(wanted[-1], 0, QItemSelectionModel.NoUpdate)
            for item in wanted:
                item.setSelected(True)
        if wanted and scroll:
            self.tree.scrollToItem(wanted[-1])
        self.tree.viewport().update()
        self._syncing = False

    # -- editing ----------------------------------------------------------------------
    def toggle(self, item):
        entries = self.contents(item)
        s = self.session
        objects = [getattr(s.scene, STORES[k]).get(i) for k, i in entries]
        if not entries or None in objects:
            return
        kind = entries[0][0]
        value = not any(getattr(o, FLAG[kind]) for o in objects)
        verb = ("Show" if value else "Hide") if kind == "body" else ("Enable" if value else "Disable")
        name = objects[0].name if len(objects) == 1 else item.data(0, PATH) or dict(SECTIONS)[kind].lower()
        with s.edit(f"{verb} {name}") as scene:
            for k, i in entries:
                setattr(getattr(scene, STORES[k])[i], FLAG[k], value)

    def _renamed(self, item, column):
        if self._syncing or column or not item.data(0, ID):
            return
        kind, id = item.data(0, KIND), item.data(0, ID)
        o = getattr(self.session.scene, STORES[kind]).get(id)
        name = " ".join(item.text(0).split())
        if not o or name == o.name:
            return
        if not name:
            with QSignalBlocker(self.tree):
                item.setText(0, o.name)
            return
        with self.session.edit(f"Rename {o.name}") as scene:
            getattr(scene, STORES[kind])[id].name = name

    def rename_current(self):
        s = self.session
        key = (("body", s.selected_bodies[-1]) if s.selected_bodies else
               ("constraint", s.selected_constraints[-1]) if s.selected_constraints else None)
        item = self._items.get(key)
        if item:
            self.filter.clear()
            self.tree.scrollToItem(item)
            self.tree.setFocus()
            self.tree.editItem(item, 0)

    def _context(self, pos):
        item = self.tree.itemAt(pos)
        entry = None
        if item:
            if not item.isSelected():
                self.tree.setCurrentItem(item)
            entry = (item.data(0, KIND), item.data(0, ID) or item.data(0, PATH))
        self.context_requested.emit(entry, self.tree.viewport().mapToGlobal(pos))
