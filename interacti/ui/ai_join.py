"""Connects the optional AI chat (interacti.ai) to the main window: part selection, picking, preview and Apply."""
from __future__ import annotations

from PySide6.QtCore import QObject, QTimer, Signal

from ..viewport.widget import Tool


class AIJoin(QObject):
    changed = Signal()                  # `hint` or `picking` changed

    def __init__(self, window):
        super().__init__(window)
        self.window, self.session, self.viewport = window, window.session, window.viewport
        self.dialog = None              # kept after closing, so the same two parts continue the same chat
        self.choosing = self.picking = False
        self._first: str | None = None
        self.session.selection_changed.connect(self._selection)
        self.session.scene_changed.connect(self._scene_changed)
        self.session.scene_replaced.connect(self._forget)
        self.session.state_changed.connect(self._state_changed)

    @property
    def hint(self) -> str:
        if self.picking:
            return "Click a point on one of the two parts for the AI chat   Esc returns to the chat"
        if self.choosing:
            return ("Now click the second part to join with AI" if self._first else "Click the first of two parts to join with AI") \
                + "   Esc cancels"
        return ""

    # -- start ---------------------------------------------------------------------
    def begin(self):
        s, w = self.session, self.window
        w.constraint_tool.cancel()
        w.mate.cancel()
        self.cancel()
        if len(s.scene.bodies) < 2:
            w.workspace.toast("info", "Joining with AI needs two parts. Add another part first.")
            return
        s.stop_to_edit()
        if len(s.selected_bodies) == 2:
            self._open(*s.selected_bodies)
        else:
            if len(s.selected_bodies) > 2:
                s.select()              # which two is unclear, so ask
            self._first = s.selected_bodies[0] if s.selected_bodies else None
            self.choosing = True
            self.viewport.setFocus()
            self.changed.emit()
            w.workspace.toast("info", "Click the second part to join." if self._first else "Click the two parts to join.")

    def cancel(self) -> bool:
        """Leave part selection or picking. True if there was something to leave."""
        was_picking, active = self.picking, self.picking or self.choosing
        self.choosing = self.picking = False
        self._first = None
        if active:
            if was_picking:
                self.viewport.set_tool(self.window.tool)
                self._show()
            self.changed.emit()
        return active

    def close(self):
        """Put everything away. The chat itself is kept."""
        self.choosing = self.picking = False
        if self.dialog is not None:
            self.dialog.reject()
        self.viewport.set_tool(self.window.tool)
        self.changed.emit()

    def _selection(self):
        if not self.choosing:
            return
        chosen = list(self.session.selected_bodies)
        if self._first in self.session.scene.bodies and self._first not in chosen and len(chosen) == 1:
            chosen.insert(0, self._first)               # a plain click also counts as adding the second part
            self.choosing = False
            self.session.select(chosen)
        if len(chosen) == 2:
            self.choosing, self._first = False, None
            self.changed.emit()
            QTimer.singleShot(0, self, lambda: self._open(*chosen))       # after everyone saw the new selection
        else:
            self.choosing = True
            self._first = chosen[0] if len(chosen) == 1 else None
            self.changed.emit()

    # -- chat ------------------------------------------------------------------------
    def _open(self, a, b):
        s = self.session
        if a not in s.scene.bodies or b not in s.scene.bodies or self.window.mate.active:
            return
        if self.dialog is not None and {self.dialog.body_a, self.dialog.body_b} == {a, b}:
            self._show()
            return
        self._forget()
        from ..ai import ConstraintChatDialog
        self.dialog = d = ConstraintChatDialog(s.scene, a, b, scene_provider=lambda: s.scene, validator=self._check,
                                               parent=self.window)
        d.draft_changed.connect(self.viewport.set_draft_constraint)
        d.constraint_ready.connect(self._add)
        d.pick_requested.connect(self._begin_pick)
        self._show()

    def _show(self):
        if self.dialog is not None:
            self.dialog.open_chat()

    def _forget(self):
        d, self.dialog = self.dialog, None
        self.cancel()
        if d is not None:
            d.reject()
            d.deleteLater()

    def _check(self, constraint):
        from ..ai import physics_check
        if self.session.simulating:
            raise ValueError("Turn the simulation off before applying a joint")
        return physics_check(self.session.scene, constraint)

    def _add(self, constraint):
        s = self.session
        constraint.name = s.unique_name(constraint.name, s.scene.constraints)
        s.add_constraint(constraint)
        if constraint.id in s.scene.constraints:
            self.window.tabs.setCurrentWidget(self.window.inspector)

    # -- picking ---------------------------------------------------------------------
    def _begin_pick(self):
        s = self.session
        if s.simulating:
            self.dialog.note("Turn the simulation off to pick points.")
            return
        self.picking = True
        self.dialog.hide()              # it would cover the parts
        self.viewport.set_tool(Tool.PICK)
        self.window.activateWindow()
        self.viewport.setFocus()
        self.changed.emit()

    def take(self, body, point, normal) -> bool:
        """A clicked surface point. False if the chat did not ask for one."""
        if not self.picking:
            return False
        if body is not None and body not in (self.dialog.body_a, self.dialog.body_b):
            self.window.workspace.toast("info", "Pick a point on one of the two parts being joined.")
            return True
        self.cancel()
        self.dialog.add_pick(body, point, normal)
        return True

    # -- outside changes ----------------------------------------------------------------
    def _scene_changed(self):
        d = self.dialog
        if d is not None and not {d.body_a, d.body_b} <= set(self.session.scene.bodies):
            shown = d.isVisible() or self.picking
            self._forget()
            if shown:
                self.window.workspace.toast("info", "The AI chat was closed because one of its parts was removed.")

    def _state_changed(self):
        if (self.choosing or self.picking) and self.session.simulating:
            self.cancel()
