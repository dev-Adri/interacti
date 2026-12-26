"""Scenes with many joints draw only the joints of the selection unless all are asked for."""
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from interacti.mathx import quat_from_z
from interacti.model import Body, Constraint, Scene
from interacti.viewport import Viewport, configure_surface_format
from interacti.viewport.glyphs import DRAFT
from interacti.viewport.widget import DENSE_JOINTS


@pytest.fixture(scope="session")
def qapp():
    configure_surface_format()
    yield QApplication.instance() or QApplication([])


def chain(joints):
    s = Scene()
    for i in range(joints + 1):
        s.add_body(Body(id=f"b{i}", name=f"B{i}", position=[0.2 * i, 0, 0.05]))
    for i in range(joints):
        s.connect("hinge", f"b{i}", f"b{i + 1}", (0.2 * i + 0.1, 0, 0.05), quat_from_z([0, -1, 0]), id=f"j{i}", name=f"J{i}")
    return s


@pytest.fixture
def make(qtbot):
    def build(joints):
        v = Viewport()
        qtbot.addWidget(v)
        v.set_scene(chain(joints))
        return v
    return build


def drawn(v):
    v._refresh_glyphs()
    return {c.id for c in v.constraint_layer.items}


def test_only_dense_scenes_are_decluttered(make):
    assert len(drawn(make(DENSE_JOINTS))) == DENSE_JOINTS
    v = make(DENSE_JOINTS + 1)
    assert drawn(v) == set()
    v.scene.constraints["j0"].enabled = False       # disabled joints do not count
    v.set_scene(v.scene)
    assert len(drawn(v)) == DENSE_JOINTS + 1


def test_selection_and_draft_reveal_joints(make):
    v = make(DENSE_JOINTS + 1)
    v.set_selection(["b3"], [])
    assert drawn(v) == {"j2", "j3"}
    v.set_selection([], ["j7"])
    assert drawn(v) == {"j7"}
    v.set_selection([], [])
    v.set_draft_constraint(Constraint(id="new", type="ball", body_a="b0", body_b="b5"))
    assert drawn(v) == {DRAFT}


def test_show_all_joints(make):
    v = make(DENSE_JOINTS + 1)
    v.set_display(all_joints=True)
    assert len(drawn(v)) == DENSE_JOINTS + 1
    v.set_display(constraints=False)                # the main toggle still wins
    assert "constraints" not in dict(v.annotation_batches())


def test_view_menu_option(qtbot, tmp_path):
    from interacti.ui.main_window import MainWindow
    w = MainWindow(settings=QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(w)
    act = w.acts["show_all_joints"]
    assert act in w.display_menu.actions() and not act.isChecked()
    act.trigger()
    assert w.viewport.flags["all_joints"]
    w._closing = True
