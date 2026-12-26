import copy

import numpy as np
import pytest
import trimesh
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget

from interacti.mathx import euler_to_quat, quat_rotate, quat_to_mat
from interacti.model import Body, MeshAsset, Scene
from interacti.session import Session
from interacti.ui.mate import MateTool, anchors_at, attach_mate_tool
from interacti.viewport import Tool, Viewport

Z = np.array([0, 0, 1.0])


def ring(scene, name="Ring", hole=0.005, outer=0.015, height=0.01, **kw):
    """An imported-looking part: a disc with a round hole through it."""
    m = trimesh.creation.annulus(r_min=hole, r_max=outer, height=height, sections=48)
    a = MeshAsset(f"asset_{name}", name, np.array(m.vertices), np.array(m.faces, np.int32))
    scene.assets[a.id] = a
    return scene.add_body(Body(name=name, shape="mesh", asset=a.id, **kw))


def on(body, local, normal):
    """World point and normal of a click at a local position."""
    return np.array(body.position) + quat_rotate(body.rotation, local), quat_rotate(body.rotation, normal)


@pytest.fixture
def rig(qtbot):
    """Session, viewport and tool around: a ring lying at the origin, a tilted pin, two boxes."""
    def build(change=None):
        s = Scene()
        parts = {
            "ring": ring(s, position=[0, 0, 0.05]),
            "pin": s.add_body(Body(name="Pin", shape="cylinder", size={"radius": 0.0048, "length": 0.04},
                                   position=[0.1, 0.02, 0.08], rotation=euler_to_quat([70, 10, 5]).tolist())),
            "box": s.add_body(Body(name="Box", size={"x": 0.04, "y": 0.04, "z": 0.02}, position=[0, 0.2, 0.05])),
            "lid": s.add_body(Body(name="Lid", size={"x": 0.03, "y": 0.02, "z": 0.01}, position=[0.1, 0.2, 0.09],
                                   rotation=euler_to_quat([20, 30, 40]).tolist())),
        }
        if change:
            change(s, parts)
        session = Session()
        session.replace_scene(s)
        view = Viewport()
        view.set_scene(session.scene)
        session.scene_changed.connect(lambda: view.set_scene(session.scene))
        session.frame.connect(lambda: view.set_poses(session.engine.poses()))
        qtbot.addWidget(view)
        tool = MateTool(session, view)
        qtbot.addWidget(tool)
        r = Rig()
        r.session, r.view, r.tool, r.ids = session, view, tool, {k: b.id for k, b in parts.items()}
        r.messages = []
        session.message.connect(lambda level, text: r.messages.append((level, text)))
        return r
    return build


class Rig:
    def body(self, name):
        return self.session.scene.bodies[self.ids[name]]

    def click(self, name, local, normal):
        b = self.body(name)
        self.tool.take(b.id, *on(b, local, normal))

    def click_hole(self):
        self.click("ring", [0.005, 0, 0.002], [-1, 0, 0])

    def click_pin(self):
        self.click("pin", [0.0048, 0, 0.006], [1, 0, 0])

    def pin_in_hole(self):
        self.tool.begin()
        self.click_pin()
        self.click_hole()

    def lid_on_box(self):
        self.tool.begin()
        self.click("lid", [0.01, 0, -0.005], -Z)
        self.click("box", [0, 0.015, 0.01], Z)

    def shown(self, name):
        i = self.view.bodies.index[self.ids[name]]
        return self.view.bodies.positions[i].copy(), self.view.bodies.quats[i].copy()


def axis(body):
    return quat_to_mat(body.rotation)[:, 2]


# -- finding the feature under a click ------------------------------------------------------------
def test_click_inside_a_hole_finds_its_axis():
    s = Scene()
    b = ring(s, position=[1, 2, 3], rotation=euler_to_quat([90, 0, 0]).tolist())
    best = anchors_at(s, b.id, *on(b, [0.005, 0, 0.004], [-1, 0, 0]))[0]
    assert (best.kind, best.feature) == ("axis", "hole")
    assert best.radius == pytest.approx(0.005, rel=0.01)
    np.testing.assert_allclose(best.point, [1, 2, 3], atol=1e-6)
    assert abs(best.axis @ [0, 1, 0]) == pytest.approx(1)


def test_click_on_the_outside_finds_the_outer_cylinder_not_the_hole():
    s = Scene()
    b = ring(s)
    best = anchors_at(s, b.id, np.array([0.015, 0, 0]), np.array([1.0, 0, 0]))[0]
    assert best.feature == "shaft" and best.radius == pytest.approx(0.015, rel=0.01)


def test_click_on_a_flat_side_finds_that_side():
    s = Scene()
    b = s.add_body(Body(size={"x": 0.1, "y": 0.2, "z": 0.3}))
    best = anchors_at(s, b.id, np.array([0.05, 0.03, 0.1]), np.array([1.0, 0, 0]))[0]
    assert best.kind == "face"
    np.testing.assert_allclose(best.point, [0.05, 0, 0], atol=1e-9)
    np.testing.assert_allclose(best.axis, [1, 0, 0], atol=1e-9)


def test_unrecognised_surface_falls_back_to_the_click():
    s = Scene()
    b = s.add_body(Body(shape="cone", size={"radius": 0.05, "length": 0.1}))
    n = np.array([2.0, 0, 1]) / np.sqrt(5)
    best = anchors_at(s, b.id, np.array([0.025, 0, 0]), n)[0]
    assert best.kind == "face"
    np.testing.assert_allclose(best.point, [0.025, 0, 0])
    np.testing.assert_allclose(best.axis, n)


def test_other_features_of_the_part_are_offered_as_alternatives():
    s = Scene()
    b = ring(s)
    found = anchors_at(s, b.id, np.array([0.01, 0, 0.005]), Z)
    assert found[0].kind == "face" and "hole" in [a.feature for a in found[1:]]


# -- aligning -------------------------------------------------------------------------------------
def test_pin_goes_into_hole(rig):
    r = rig()
    before = copy.deepcopy(r.body("ring"))
    r.pin_in_hole()
    r.tool.set_joint("none")
    r.tool.apply()
    np.testing.assert_allclose(r.body("pin").position, [0, 0, 0.05], atol=1e-6)
    assert abs(axis(r.body("pin")) @ Z) == pytest.approx(1)
    assert r.body("ring") == before
    assert not r.session.scene.constraints and not r.tool.active


def test_two_hole_axes_line_up(rig):
    r = rig(lambda s, p: p.update(other=ring(s, "Other", position=[0.1, 0.1, 0.1], rotation=euler_to_quat([50, 0, 0]).tolist())))
    r.tool.begin()
    r.click("other", [0.005, 0, 0], [-1, 0, 0])
    r.click_hole()
    r.tool.set_offset(0.01)
    r.tool.set_joint("none")
    r.tool.apply()
    p = np.array(r.body("other").position)
    np.testing.assert_allclose(p[:2], 0, atol=1e-6)
    assert abs(p[2] - 0.05) == pytest.approx(0.01, abs=1e-6)
    assert abs(axis(r.body("other")) @ Z) == pytest.approx(1)


def test_surfaces_meet_face_to_face_with_gap(rig):
    r = rig()
    r.lid_on_box()
    r.tool.set_offset(0.003)
    r.tool.apply()
    np.testing.assert_allclose(r.body("lid").position, [0, 0.2, 0.05 + 0.01 + 0.003 + 0.005], atol=1e-9)
    np.testing.assert_allclose(axis(r.body("lid")), Z, atol=1e-9)


def test_flip_turns_the_part_over(rig):
    r = rig()
    r.lid_on_box()
    r.tool.set_flip(True)
    r.tool.apply()
    np.testing.assert_allclose(axis(r.body("lid")), -Z, atol=1e-9)


def test_twist_turns_about_the_mating_axis(rig):
    r = rig()
    r.lid_on_box()
    x0 = quat_to_mat(r.shown("lid")[1])[:, 0]
    p0 = r.shown("lid")[0]
    r.tool.set_twist(np.radians(90))
    p1, q1 = r.shown("lid")
    np.testing.assert_allclose(quat_to_mat(q1)[:, 0], np.cross(Z, x0), atol=1e-9)
    np.testing.assert_allclose(p1, p0, atol=1e-9)


def test_line_up_clicked_points(rig):
    r = rig()
    r.lid_on_box()
    r.tool.set_line_up("clicked")
    r.tool.apply()
    np.testing.assert_allclose(on(r.body("lid"), [0.01, 0, -0.005], Z)[0], [0, 0.215, 0.06], atol=1e-9)


def test_line_up_keep_only_makes_surfaces_flush(rig):
    r = rig()
    r.lid_on_box()
    centre = on(r.body("lid"), [0, 0, -0.005], Z)[0]
    r.tool.set_line_up("keep")
    r.tool.apply()
    np.testing.assert_allclose(on(r.body("lid"), [0, 0, -0.005], Z)[0], [*centre[:2], 0.06], atol=1e-9)


def test_line_up_keep_leaves_depth_along_an_axis(rig):
    r = rig()
    depth = r.body("pin").position[2]
    r.pin_in_hole()
    r.tool.set_line_up("keep")
    r.tool.apply()
    np.testing.assert_allclose(r.body("pin").position, [0, 0, depth], atol=1e-6)


def test_part_can_be_put_on_the_ground(rig):
    r = rig()
    r.tool.begin()
    r.click("lid", [0, 0, -0.005], -Z)
    r.tool.take(None, np.array([0.3, 0.1, 0]), Z)
    r.tool.apply()
    np.testing.assert_allclose(r.body("lid").position, [0.3, 0.1, 0.005], atol=1e-9)


# -- preview --------------------------------------------------------------------------------------
def test_preview_moves_the_view_but_not_the_document(rig):
    r = rig()
    before = r.session.scene.to_dict()
    r.pin_in_hole()
    np.testing.assert_allclose(r.shown("pin")[0], [0, 0, 0.05], atol=1e-6)
    assert r.session.scene.to_dict() == before
    assert not r.session.dirty and r.session.undo_label is None
    assert r.view._draft.type == "hinge"


def test_cancel_restores_the_view(rig):
    r = rig()
    was = r.shown("pin")
    r.pin_in_hole()
    r.tool.cancel()
    np.testing.assert_allclose(r.shown("pin")[0], was[0])
    np.testing.assert_allclose(r.shown("pin")[1], was[1])
    assert r.view._draft is None and r.view.tool is Tool.SELECT and not r.session.dirty


def test_clicking_the_previewed_part_again_repicks_it_where_it_really_is(rig):
    r = rig()
    r.lid_on_box()
    p, q = r.shown("lid")
    r.tool.take(r.ids["lid"], p + quat_rotate(q, [0, 0, 0.005]), quat_rotate(q, Z))     # its top side, as previewed
    r.tool.apply()
    np.testing.assert_allclose(axis(r.body("lid")), -Z, atol=1e-9)
    np.testing.assert_allclose(r.body("lid").position, [0, 0.2, 0.065], atol=1e-9)


def test_preview_survives_an_unrelated_edit(rig, qtbot):
    r = rig()
    r.pin_in_hole()
    with r.session.edit("Rename") as s:
        s.bodies[r.ids["box"]].name = "Crate"
    qtbot.waitUntil(lambda: np.allclose(r.shown("pin")[0], [0, 0, 0.05], atol=1e-6))
    assert r.tool.active


def test_moving_a_picked_part_elsewhere_restarts_picking(rig):
    r = rig()
    r.pin_in_hole()
    with r.session.edit("Move") as s:
        s.bodies[r.ids["pin"]].position[0] += 0.1
    assert r.tool.active and r.tool.step == 1


# -- joining --------------------------------------------------------------------------------------
def test_align_and_hinge_is_one_undo_step(rig):
    r = rig()
    before = r.session.scene.to_dict()
    made = []
    r.tool.created.connect(made.append)
    r.pin_in_hole()                                 # a pin in a hole suggests a hinge
    r.tool.set_limits(np.radians(-30), np.radians(60))
    r.tool.apply()
    (c,) = r.session.scene.constraints.values()
    assert made == [c.id] and r.session.selected_constraints == [c.id]
    assert (c.type, c.body_a, c.body_b, c.limited) == ("hinge", r.ids["ring"], r.ids["pin"], True)
    assert (c.lower, c.upper) == pytest.approx((np.radians(-30), np.radians(60)))
    (pa, qa), (pb, qb) = (r.session.scene.world_frame(c, side) for side in "ab")
    np.testing.assert_allclose(pa, pb, atol=1e-9)
    np.testing.assert_allclose(quat_to_mat(qa), quat_to_mat(qb), atol=1e-9)
    np.testing.assert_allclose(pa, [0, 0, 0.05], atol=1e-6)
    assert abs(quat_to_mat(qa)[:, 2] @ Z) == pytest.approx(1)
    r.session.undo()
    assert r.session.scene.to_dict() == before and r.session.undo_label is None
    r.session.redo()
    assert len(r.session.scene.constraints) == 1


@pytest.mark.parametrize("kind", ["fixed", "hinge", "slider", "ball", "universal"])
def test_every_joint_type_can_be_made_and_simulated(rig, kind):
    r = rig()
    r.pin_in_hole()
    r.tool.set_joint(kind)
    r.tool.apply()
    (c,) = r.session.scene.constraints.values()
    assert c.type == kind
    r.session.advance(0.05)
    assert r.session.engine.constraint_state(c.id).error < 1e-3


def test_slider_limits_are_lengths(rig):
    r = rig()
    r.pin_in_hole()
    r.tool.set_joint("slider")
    r.tool.set_limits(-0.01, 0.02)
    r.tool.apply()
    (c,) = r.session.scene.constraints.values()
    assert (c.lower, c.upper) == pytest.approx((-0.01, 0.02))


def test_reversed_limits_cannot_be_applied(rig):
    r = rig()
    r.pin_in_hole()
    r.tool.set_limits(1.0, -1.0)
    assert not r.tool.apply_button.isEnabled()
    r.tool.apply()
    assert r.tool.active and not r.session.scene.constraints and not r.session.dirty


# -- assemblies -----------------------------------------------------------------------------------
def joined(*pairs):
    def change(s, p):
        for a, b in pairs:
            s.connect("fixed", p[a].id if a else None, p[b].id, p[b].position)
    return change


def test_loose_part_moves_instead_of_a_joined_one(rig):
    r = rig(joined(("pin", "box")))
    before = copy.deepcopy([r.body("pin"), r.body("box")])
    r.pin_in_hole()                                 # the pin was clicked first, but it is part of an assembly
    r.tool.apply()
    assert [r.body("pin"), r.body("box")] == before
    assert abs(axis(r.body("ring")) @ axis(r.body("pin"))) == pytest.approx(1)
    np.testing.assert_allclose(r.body("ring").position, r.body("pin").position, atol=1e-6)


def test_choosing_the_assembly_moves_all_of_it_rigidly(rig):
    r = rig(joined(("pin", "box")))
    (old,) = r.session.scene.constraints.values()
    r.pin_in_hole()
    r.tool.set_moving("a")
    r.tool.apply()
    np.testing.assert_allclose(r.body("pin").position, [0, 0, 0.05], atol=1e-6)
    pa, qa = r.session.scene.world_frame(old, "a")
    pb, qb = r.session.scene.world_frame(old, "b")
    np.testing.assert_allclose(pa, pb, atol=1e-9)
    np.testing.assert_allclose(quat_to_mat(qa), quat_to_mat(qb), atol=1e-9)


def test_part_joined_to_the_world_stays_put(rig):
    r = rig(joined((None, "pin")))
    r.pin_in_hole()
    assert not r.tool.moving_choice.buttons["a"].isEnabled()
    r.tool.set_moving("a")                          # ignored
    before = copy.deepcopy(r.body("pin"))
    r.tool.apply()
    assert r.body("pin") == before


@pytest.mark.parametrize("pairs", [((None, "pin"), (None, "ring")), (("pin", "box"), ("box", "ring"))])
def test_nothing_moves_when_both_parts_are_held(rig, pairs):
    r = rig(joined(*pairs))
    before = r.session.scene.to_dict()
    r.pin_in_hole()
    assert not r.tool.apply_button.isEnabled() and r.tool.status.text()
    r.tool.apply()
    assert r.session.scene.to_dict() == before and not r.session.dirty


def test_disabled_joint_still_counts_as_an_assembly(rig):
    def change(s, p):
        joined((None, "pin"))(s, p)
        next(iter(s.constraints.values())).enabled = False
    r = rig(change)
    r.pin_in_hole()
    assert not r.tool.moving_choice.buttons["a"].isEnabled()


def test_static_part_stays_and_the_dynamic_one_moves(rig):
    r = rig(lambda s, p: setattr(p["pin"], "motion", "static"))
    before = copy.deepcopy(r.body("pin"))
    r.pin_in_hole()
    r.tool.apply()
    assert r.body("pin") == before


def test_loop_can_be_closed_when_the_parts_already_line_up(rig):
    r = rig(joined(("pin", "box"), ("box", "ring")))
    with r.session.edit("Place") as s:
        s.bodies[r.ids["pin"]].position = [0, 0, 0.05]
        s.bodies[r.ids["pin"]].rotation = [1, 0, 0, 0]
    before = {k: copy.deepcopy(b) for k, b in r.session.scene.bodies.items()}
    r.pin_in_hole()
    r.tool.apply()
    assert len(r.session.scene.constraints) == 3 and r.session.scene.bodies == before


# -- guidance -------------------------------------------------------------------------------------
def test_same_part_twice_is_refused(rig):
    r = rig()
    r.tool.begin()
    r.click_pin()
    r.click_pin()
    assert r.tool.step == 2 and "Pin" in r.tool.prompt.text()


def test_begin_turns_the_simulation_off_and_turning_it_on_cancels(rig):
    r = rig()
    r.session.advance(0.1)
    r.tool.begin()
    assert not r.session.simulating and r.tool.active and r.view.tool is Tool.PICK
    r.click_pin()
    r.click_hole()
    r.session.play()
    assert not r.tool.active
    r.session.pause()


def test_deleting_a_picked_part_cancels(rig):
    r = rig()
    r.pin_in_hole()
    r.session.select([r.ids["pin"]])
    r.session.delete_selection()
    assert not r.tool.active


def test_fit_reports_clearance_in_scene_units(rig):
    r = rig()
    r.pin_in_hole()
    assert "mm" in r.tool.fit.text() and "clearance" in r.tool.fit.text()


def test_feature_can_be_changed_from_the_list(rig):
    r = rig()
    r.tool.begin()
    r.click_pin()
    r.click("ring", [0.01, 0, 0.005], Z)            # the flat side beside the hole
    names = [r.tool.feature_choice["b"].itemText(i) for i in range(r.tool.feature_choice["b"].count())]
    i = next(i for i, n in enumerate(names) if n.startswith("Hole"))
    r.tool.feature_choice["b"].setCurrentIndex(i)
    r.tool.feature_choice["b"].activated.emit(i)
    assert r.tool.second.feature == "hole"


def test_attach_wires_clicks_and_docks_the_card(rig):
    r = rig()

    class Workspace(QWidget):
        cards = []

        def add_card(self, card):
            card.setParent(self)
            self.cards.append(card)
    w = Workspace()
    tool = attach_mate_tool(r.session, r.view, w)
    assert w.cards == [tool]
    b = r.body("pin")
    r.view.surface_picked.emit(b.id, *on(b, [0.0048, 0, 0], [1, 0, 0]))
    assert not tool.active                          # idle tools ignore clicks
    tool.begin()
    r.view.surface_picked.emit(b.id, *on(b, [0.0048, 0, 0], [1, 0, 0]))
    assert tool.step == 2 and tool.first.feature == "shaft"


def test_recolouring_a_picked_part_keeps_the_picks(rig):
    r = rig()
    r.pin_in_hole()
    with r.session.edit("Colour") as s:
        s.bodies[r.ids["pin"]].color = [1, 0, 0, 1]
    assert r.tool.active and r.tool.step == 3


def test_first_pick_is_marked_with_its_feature_name(rig):
    r = rig()
    r.tool.begin()
    r.click_pin()
    assert r.view._draft.name == "Shaft Ø 9.6 mm"


def test_preview_survives_a_host_that_updates_the_view_later(rig, qtbot):
    """MainWindow.flush() poses the viewport once per event loop turn, also after mere selection changes."""
    r = rig()
    flushed = []

    def flush():
        r.view.set_scene(r.session.scene)
        r.view.set_poses(r.tool.posed(r.session.engine.poses()))
        flushed.append(1)
    r.session.selection_changed.connect(lambda: QTimer.singleShot(0, flush))
    r.pin_in_hole()
    qtbot.waitUntil(lambda: len(flushed) >= 2)
    np.testing.assert_allclose(r.shown("pin")[0], [0, 0, 0.05], atol=1e-6)
    r.tool.cancel()
    flush()
    np.testing.assert_allclose(r.shown("pin")[0], r.body("pin").position)
