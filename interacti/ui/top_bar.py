"""The slim bar under the menus: build, tools, simulation and mode."""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QComboBox, QFrame, QGridLayout, QLabel, QMenu, QPushButton, QToolButton, QWidget, QWidgetAction

from .constraint_tool import TYPES
from .overlay import hbox, tool_button
from .segmented import Segmented
from .theme import icon
from .welcome import ChoiceRow

SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
MODES = (("simple", "Simple", "The essentials: build, connect, simulate"),
         ("balanced", "Balanced", "Common properties and tools"),
         ("engineering", "Engineering", "Every parameter, plots and solver settings"))


class ChoiceMenu(QMenu):
    """A menu of icon + title + explanation rows. Arrow keys and Enter work as in any menu."""

    def add_choice(self, icon_name, title, text, slot):
        row = ChoiceRow(icon_name, title, text)
        row.setStyleSheet("#ChoiceRow { background: transparent; border-color: transparent; }")
        row.setFocusPolicy(Qt.StrongFocus)
        action = QWidgetAction(self)
        action.setText(title)
        action.setDefaultWidget(row)
        row.clicked.connect(lambda: (self.close(), slot()))
        self.addAction(action)
        return action


def divider() -> QFrame:
    f = QFrame()
    f.setObjectName("Divider")
    f.setFixedSize(1, 22)
    return f


class SimulationSwitch(QAbstractButton):
    """The main switch. It only shows the state: clicks go to the action, and the session decides."""

    def __init__(self, action):
        super().__init__()
        self.setCheckable(True)
        self.setAccessibleName("Simulation")
        self.setFocusPolicy(Qt.TabFocus)
        self.setCursor(Qt.PointingHandCursor)
        self.clicked.connect(lambda: action.trigger())
        self.paused = self.compact = False
        self.setFixedHeight(32)
        self.set_compact(False)

    def nextCheckState(self):
        pass

    def _state_font(self):
        f = QFont(self.font())
        f.setWeight(QFont.Bold)
        return f

    def set_compact(self, on: bool):
        """Narrow windows: without the word Simulation."""
        self.compact = on
        self.setFixedWidth(self._text_x() + QFontMetrics(self._state_font()).horizontalAdvance("OFF") + 13)
        self.update()

    def _text_x(self) -> int:
        return 50 + (0 if self.compact else self.fontMetrics().horizontalAdvance("Simulation") + 6)

    def show_state(self, on: bool, paused: bool):
        self.setChecked(on)
        self.paused = paused
        self.setToolTip(("Simulation is paused. Turn it off to edit; the parts stay where they are" if paused else
                         "Turn the simulation off. The parts stay where they are, ready to edit" if on else
                         "Turn the simulation on: parts move, and you can pull them with the mouse") + "  (Space)")
        self.setAccessibleDescription("paused" if paused else "on" if on else "off")
        self.update()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (e.Type.FontChange, e.Type.StyleChange):
            self.set_compact(self.compact)

    def paintEvent(self, _):
        from .theme import COLORS
        c = {k: QColor(v) for k, v in COLORS.items()}
        on, running = self.isChecked(), self.isChecked() and not self.paused
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        fill = c["accent"] if running else c["accent_soft"] if on else c["raised"]
        if self.underMouse():
            fill = fill.lighter(112) if running else c["hover"]
        ink = c["accent_text"] if running else c["text"]
        p.setBrush(fill)
        p.setPen(QPen(c["text"] if self.hasFocus() else c["accent"] if on else c["muted"], 1.5 if self.hasFocus() else 1))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)
        track = QRectF(10, 8, 31, 16)
        p.setPen(Qt.NoPen if on else QPen(c["muted"], 1))
        p.setBrush(c["accent_text"] if running else c["accent"] if on else c["field"])
        p.drawRoundedRect(track, 8, 8)
        p.setPen(Qt.NoPen)
        p.setBrush(c["accent"] if running else c["accent_text"] if on else c["muted"])
        p.drawEllipse(QRectF(track.right() - 14 if on else track.left() + 2, track.top() + 2, 12, 12))
        p.setPen(ink)
        if not self.compact:
            p.drawText(QRectF(50, 0, 200, self.height()), Qt.AlignVCenter, "Simulation")
        p.setFont(self._state_font())
        p.drawText(QRectF(self._text_x(), 0, 60, self.height()), Qt.AlignVCenter, "ON" if on else "OFF")


class TopBar(QFrame):
    def __init__(self, window):
        super().__init__(window)
        self.setObjectName("TopBar")
        self.setFixedHeight(46)
        a, session = window.acts, window.session
        grid = QGridLayout(self)
        grid.setContentsMargins(10, 0, 10, 0)
        grid.setHorizontalSpacing(12)

        left = hbox(spacing=3)
        self.add = self._menu_button("Add", "add", "Add a part (A)", window.add_menu)
        self.connect_button = self._menu_button("Connect", "connect", "Connect two parts with a joint (C)", window.connect_menu)
        left.addWidget(self.add)
        left.addSpacing(3)
        left.addWidget(self.connect_button)
        left.addSpacing(3)
        self.mate = QPushButton(icon("mate"), "Mate")
        self.mate.setObjectName("BarButton")
        self.mate.setToolTip(a["mate"].toolTip())
        self.mate.setAccessibleName("Mate parts")
        self.mate.setIconSize(QSize(17, 17))
        self.mate.setFocusPolicy(Qt.TabFocus)
        self.mate.clicked.connect(lambda: a["mate"].trigger())
        left.addWidget(self.mate)
        self._labels = {b: b.text() for b in (self.add, self.connect_button, self.mate)}
        for b, text in self._labels.items():
            b.setAccessibleName(b.accessibleName() or text)
        left.addSpacing(7)
        left.addWidget(divider())
        left.addSpacing(7)
        self.tools = {k: tool_button(a[k]) for k in ("select", "move", "rotate", "scale")}
        for b in self.tools.values():
            left.addWidget(b)
        left.addSpacing(5)
        self.snap = tool_button(a["snap"])
        self.snap.setPopupMode(QToolButton.DelayedPopup)
        self.snap.setContextMenuPolicy(Qt.CustomContextMenu)
        self.snap.customContextMenuRequested.connect(lambda p: window.snap_menu.popup(self.snap.mapToGlobal(p)))
        left.addWidget(self.snap)
        left.addWidget(tool_button(a["assembly"]))
        left.addStretch(1)

        mid = hbox(spacing=4)
        self.simulation = SimulationSwitch(a["simulate"])
        mid.addWidget(self.simulation)
        self.reset = tool_button(a["reset"])
        mid.addWidget(self.reset)
        self.gravity, self.collisions = tool_button(a["gravity"]), tool_button(a["collisions"])
        mid.addWidget(self.gravity)
        mid.addWidget(self.collisions)
        self.pause, self.step = tool_button(a["pause"]), tool_button(a["step"])
        line = divider()
        mid.addWidget(line)
        mid.addWidget(self.pause)
        mid.addWidget(self.step)
        self.time = QLabel("0.00 s")
        self.time.setObjectName("TimeLabel")
        self.time.setFixedWidth(74)
        self.time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.time.setToolTip("Simulated time")
        font = self.time.font()
        try:
            from PySide6.QtGui import QFont
            font.setFeature(QFont.Tag("tnum"), 1)       # digits that do not wobble
            self.time.setFont(font)
        except (AttributeError, TypeError):
            pass
        mid.addWidget(self.time)
        self.speed = QComboBox()
        self.speed.setToolTip("Simulation speed")
        self.speed.setAccessibleName("Simulation speed")
        self.speed.setFixedWidth(68)
        for s in SPEEDS:
            self.speed.addItem(f"{s:g}×", s)
        self.speed.activated.connect(lambda i: (session.set_speed(self.speed.itemData(i)), window.viewport.setFocus()))
        mid.addWidget(self.speed)
        self.time_tools = (line, self.pause, self.step, self.time, self.speed)      # Engineering mode
        self.advanced = False

        right = hbox(spacing=8)
        right.addStretch(1)
        self.mode = Segmented([(k, t, f"{tip} (Ctrl+{i})") for i, (k, t, tip) in enumerate(MODES, 1)])
        self.mode.changed.connect(window.set_mode)
        right.addWidget(self.mode, 0, Qt.AlignVCenter)

        self._groups = []
        for i, lay in enumerate((left, mid, right)):
            w = QWidget()
            self._groups.append(w)
            lay.setContentsMargins(0, 0, 0, 0)
            w.setLayout(lay)
            grid.addWidget(w, 0, i)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)

    @staticmethod
    def _menu_button(text, icon_name, tip, menu):
        b = QPushButton(icon(icon_name), text)
        b.setObjectName("BarButton")
        b.setToolTip(tip)
        b.setIconSize(QSize(17, 17))
        b.setFocusPolicy(Qt.TabFocus)
        b.setMenu(menu)
        return b

    def _fits(self) -> bool:
        grid = self.layout()            # asks the three groups directly: the grid itself only notices changes later
        margins = grid.contentsMargins()
        need = sum(w.layout().minimumSize().width() for w in self._groups) + 2 * grid.horizontalSpacing()
        return need + margins.left() + margins.right() <= self.width()

    def resizeEvent(self, e):
        self._arrange()
        super().resizeEvent(e)

    def _activate(self):
        for w in self._groups:
            w.layout().activate()
        self.mode.layout().activate()
        self.layout().activate()

    def _arrange(self):
        """Narrow windows: first the buttons on the left lose their labels, then the time readout goes, then the word
        Simulation, then the mode names shorten, so nothing overlaps."""
        for b, text in self._labels.items():
            b.setText(text)
        for key, text, _ in MODES:
            self.mode.buttons[key].setText(text)
        self.simulation.set_compact(False)
        for w in self.time_tools:
            w.setVisible(self.advanced)
        self._activate()
        if not self._fits():
            for b in self._labels:
                b.setText("")
            self._activate()
        if self.advanced and not self._fits():
            self.time.hide()
            self._activate()
        if not self._fits():
            self.simulation.set_compact(True)
            self._activate()
        if not self._fits():
            for key, short in (("simple", "Sim"), ("balanced", "Bal"), ("engineering", "Eng")):
                self.mode.buttons[key].setText(short)
            self._activate()

    def set_mode(self, mode: str):
        """Time controls are in the bar in Engineering mode, and always in the Simulation menu."""
        self.mode.set_value(mode)
        self.advanced = mode == "engineering"
        self._arrange()

    def show_state(self, on: bool, paused: bool, speed: float):
        self.simulation.show_state(on, paused)
        i = self.speed.findData(speed)
        if i < 0:
            self.speed.addItem(f"{speed:g}×", speed)
            i = self.speed.count() - 1
        self.speed.setCurrentIndex(i)

    def show_time(self, t: float):
        self.time.setText(f"{t:.2f} s" if t < 1000 else f"{t:.0f} s")


def fill_connect_menu(menu: ChoiceMenu, begin):
    for key, (title, text) in TYPES.items():
        menu.add_choice(key, title, text, lambda k=key: begin(k))
