"""Import tests. Fixture files are generated on the fly; `write_step_assembly` & co. also make examples/imports."""
import base64
import json
import struct
import threading
import time
import zipfile

import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull

from interacti.io import importers
from interacti.io._meshops import is_closed, orient, triangle_dets, triangulate, weld
from interacti.io.importers import ImportError_, decompose_asset, import_file
from interacti.mathx import matrix, quat_axis_angle


# -- fixture builders --------------------------------------------------------------------------------
def _occ_bracket():
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    plate = BRepPrimAPI_MakeBox(60.0, 40.0, 10.0).Shape()
    wall = BRepPrimAPI_MakeBox(10.0, 40.0, 50.0).Shape()
    body = BRepAlgoAPI_Fuse(plate, wall).Shape()
    bore = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-5, 20, 30), gp_Dir(1, 0, 0)), 6.0, 30.0).Shape()
    return BRepAlgoAPI_Cut(body, bore).Shape()          # L-bracket 60 x 40 x 50 mm, bore d12 along X


def _occ_pin():
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    return BRepPrimAPI_MakeCylinder(5.8, 40.0).Shape()  # along Z


def _transform(axis=(0, 0, 1), angle=0.0, move=(0, 0, 0)):
    from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*map(float, axis))), float(angle))
    t.SetTranslationPart(gp_Vec(*map(float, move)))
    return t


def _color(r, g, b):
    from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor
    return Quantity_Color(r, g, b, Quantity_TypeOfColor.Quantity_TOC_sRGB)


def write_step_assembly(path, unit="MM", kind="step"):
    """Bracket with two instances of one pin; the second pin has its own colour and sits in a rotated sub-assembly."""
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Writer
    from OCP.TCollection import TCollection_ExtendedString as Text
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool
    doc = TDocStd_Document(Text("XmlOcaf"))
    shapes, colors = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()), XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    surface = XCAFDoc_ColorType.XCAFDoc_ColorSurf

    def name(label, text):
        TDataStd_Name.Set_s(label, Text(text, True))

    bracket, pin = shapes.AddShape(_occ_bracket(), False), shapes.AddShape(_occ_pin(), False)
    name(bracket, "Bracket é")
    name(pin, "Pin")
    colors.SetColor(bracket, _color(0.2, 0.4, 0.8), surface)
    colors.SetColor(pin, _color(0.9, 0.5, 0.1), surface)
    root, sub = shapes.NewShape(), shapes.NewShape()
    name(root, "Assembly")
    name(sub, "Pins")
    shapes.AddComponent(root, bracket, TopLoc_Location(_transform(move=(100, 0, 0))))
    first = shapes.AddComponent(root, pin, TopLoc_Location(_transform((0, 1, 0), np.pi / 2, (90, 20, 30))))
    name(first, "Hinge pin")
    spare = shapes.AddComponent(sub, pin, TopLoc_Location(_transform(move=(10, 0, 0))))
    name(spare, "Spare pin")
    group = shapes.AddComponent(root, sub, TopLoc_Location(_transform((0, 0, 1), np.pi / 2, (0, 0, 0))))
    name(group, "Pins")
    shapes.UpdateAssemblies()
    Interface_Static.SetCVal_s("write.step.unit", unit)
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    assert writer.Transfer(doc)
    writer.Write(str(path))
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    return path


def linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def build_gltf(meshes, nodes, roots, materials=(), **extra):
    """meshes: [(vertices, faces, material | None, {extra attribute: float array})] -> (document, blob)"""
    blob, doc = b"", {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": roots}], "nodes": nodes,
                      "meshes": [], "accessors": [], "bufferViews": [], **extra}
    if materials:
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [*linear(c).tolist(), 1.0]}} for c in materials]

    def add(a, kind, component):
        nonlocal blob
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "count": len(a), "type": kind,
                                 "componentType": component})
        blob += a.tobytes()
        return len(doc["accessors"]) - 1

    for v, f, material, attributes in meshes:
        v = np.asarray(v, "<f4")
        p = {"attributes": {"POSITION": add(v, "VEC3", 5126)},
             "indices": add(np.asarray(f, "<u4").ravel(), "SCALAR", 5125)}
        for key, a in attributes.items():
            p["attributes"][key] = add(np.asarray(a, "<f4"), f"VEC{np.shape(a)[1]}", 5126)
        if material is not None:
            p["material"] = material
        doc["meshes"].append({"name": f"mesh{len(doc['meshes'])}", "primitives": [p]})
    doc["buffers"] = [{"byteLength": len(blob)}]
    return doc, blob


def write_glb(path, doc, blob):
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\0" * (-len(blob) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A)
                     + text + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return path


def sample_glb_parts():
    """Y-up scene: a base, and an arm (parent, turned 90 deg about Y) carrying two instances of one knob."""
    box = trimesh.creation.box((0.2, 0.02, 0.1))
    arm = trimesh.creation.box((0.12, 0.02, 0.02))
    knob = trimesh.creation.icosphere(subdivisions=2, radius=0.015)
    s = float(np.sqrt(0.5))
    nodes = [
        {"name": "Base", "mesh": 0, "translation": [0, 0.01, 0]},
        {"name": "Arm", "mesh": 1, "translation": [0, 0.1, 0], "rotation": [0, s, 0, s], "children": [2, 3]},
        {"name": "Knob left", "mesh": 2, "translation": [0.06, 0, 0]},
        {"name": "Knob right", "mesh": 2, "translation": [-0.06, 0, 0], "scale": [2, 2, 2]},
    ]
    return build_gltf([(box.vertices, box.faces, 0, {}), (arm.vertices, arm.faces, 1, {}), (knob.vertices, knob.faces, 2, {})],
                      nodes, [0, 1], [(0.25, 0.3, 0.35), (0.9, 0.55, 0.1), (0.8, 0.15, 0.2)])


def write_sample_stl(path):
    """Two-lug clevis, 40 x 30 x 30 mm, as unitless millimetres."""
    v = np.array([(0, 0), (40, 0), (40, 30), (30, 30), (30, 8), (10, 8), (10, 30), (0, 30)], float)
    outline = np.column_stack([v, np.zeros(8)])
    cap = triangulate(outline, [list(range(8))])
    side = [[i, (i + 1) % 8, (i + 1) % 8 + 8, i + 8] for i in range(8)]
    points = np.vstack([outline, outline + [0, 0, 30]])
    faces = np.vstack([cap[:, ::-1], cap + 8, triangulate(points, side)])
    trimesh.Trimesh(points, faces, process=False).export(path)
    return path


# -- helpers -----------------------------------------------------------------------------------------
def volume(asset):
    return triangle_dets(asset.vertices, asset.faces).sum() / 6


def check(result):
    """Invariants of every import."""
    s = result.scene_part
    s.validate()
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for b in s.bodies.values():
        a = s.assets[b.asset]
        assert b.shape == "mesh" and b.motion == "dynamic" and b.mass >= 0.001 and b.rotation == [1, 0, 0, 0]
        assert a.vertices.dtype == np.float64 and a.faces.dtype == np.int32
        w = a.vertices + b.position
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    np.testing.assert_allclose(result.bounds_m, [lo, hi], atol=1e-12)
    assert set(s.assets) == {b.asset for b in s.bodies.values()}
    return {b.name: (b, s.assets[b.asset]) for b in s.bodies.values()}


def assert_solid(asset, expected=None, rel=1e-6):
    assert is_closed(asset.faces)
    v = volume(asset)
    assert v > 0
    if expected is not None:
        assert v == pytest.approx(expected, rel=rel)
    # the origin is the centre of mass
    t = trimesh.Trimesh(asset.vertices, asset.faces, process=False)
    assert np.linalg.norm(t.center_mass) < 1e-6 * np.ptp(asset.vertices)


def extents(result):
    return result.bounds_m[1] - result.bounds_m[0]


def box_mesh(size=(20, 30, 40), at=(100, 0, 0)):
    m = trimesh.creation.box(size)
    m.apply_translation(at)
    return m


# -- CAD ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("unit", ["MM", "INCH", "M"])
def test_step_assembly(tmp_path, unit):
    r = import_file(write_step_assembly(tmp_path / "gripper.step", unit))
    parts = check(r)
    assert list(parts) == ["Bracket é", "Hinge pin", "Spare pin"] and not r.warnings
    bracket, a = parts["Bracket é"]
    exact = (60 * 40 * 10 + 10 * 40 * 40 - np.pi * 36 * 10) * 1e-9
    assert_solid(a, exact, rel=2e-3)
    assert bracket.mass == pytest.approx(exact * 1000, rel=2e-3)
    np.testing.assert_allclose(np.ptp(a.vertices, axis=0), [0.06, 0.04, 0.05], atol=1e-6)
    np.testing.assert_allclose((a.vertices + bracket.position).min(0), [0.1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(bracket.color, [0.2, 0.4, 0.8, 1], atol=1e-4)
    assert bracket.group == "gripper"
    pin, a = parts["Hinge pin"]
    assert_solid(a, np.pi * 5.8 ** 2 * 40e-9, rel=2e-2)
    np.testing.assert_allclose(pin.position, [0.11, 0.02, 0.03], atol=1e-6)
    np.testing.assert_allclose(np.ptp(a.vertices, axis=0), [0.04, 0.0116, 0.0116], atol=1e-4)
    np.testing.assert_allclose(pin.color, [0.9, 0.5, 0.1, 1], atol=1e-4)
    # nested placement: (10, 0, 20) turned 90 degrees about Z
    np.testing.assert_allclose(parts["Spare pin"][0].position, [0, 0.01, 0.02], atol=1e-6)


def test_step_unsplit_is_one_body(tmp_path):
    r = import_file(write_step_assembly(tmp_path / "gripper.stp"), split=False)
    parts = check(r)
    assert list(parts) == ["gripper"] and parts["gripper"][0].group == ""
    assert volume(parts["gripper"][1]) > 4.4e-5


def test_step_mirrored_reversed_and_multi_solid(tmp_path):
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound
    t = gp_Trsf()
    t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    builder.Add(compound, _occ_bracket())
    builder.Add(compound, BRepBuilderAPI_Transform(_occ_bracket(), t, True).Shape())
    builder.Add(compound, _occ_pin().Moved(TopLoc_Location(_transform(move=(0, 100, 0)))).Reversed())
    w = STEPControl_Writer()
    w.Transfer(compound, STEPControl_StepModelType.STEPControl_AsIs)
    w.Write(str(tmp_path / "multi.step"))
    parts = check(import_file(tmp_path / "multi.step"))
    assert len(parts) == 3
    for _, a in parts.values():
        assert_solid(a)
    x = sorted(b.position[0] for b, _ in parts.values())
    assert x[0] == pytest.approx(-x[2], abs=1e-9) and x[2] > 0.01


def test_brep_and_iges(tmp_path):
    from OCP.BRepTools import BRepTools
    from OCP.IGESControl import IGESControl_Writer
    assert BRepTools.Write_s(_occ_bracket(), str(tmp_path / "b.brep"))
    exact = (60 * 40 * 10 + 10 * 40 * 40 - np.pi * 36 * 10) * 1e-9
    (b, a), = check(import_file(tmp_path / "b.brep")).values()
    assert b.name == "b"
    assert_solid(a, exact, rel=2e-3)
    np.testing.assert_allclose(extents(import_file(tmp_path / "b.brep", unit="cm")), [0.6, 0.4, 0.5], atol=1e-5)
    w = IGESControl_Writer("MM", 0)
    assert w.AddShape(_occ_bracket())
    w.ComputeModel()
    assert w.Write(str(tmp_path / "b.igs"))
    (b, a), = check(import_file(tmp_path / "b.igs")).values()
    assert_solid(a, exact, rel=2e-3)


def test_cad_unit_is_authoritative(tmp_path):
    r = import_file(write_step_assembly(tmp_path / "a.step"), unit="m")
    assert extents(r).max() < 0.2 and "own units" in r.warnings[0]


def test_cad_keeps_the_interpreter_responsive_and_cancellable(tmp_path):
    path = write_step_assembly(tmp_path / "a.step")
    gaps, stop = [], threading.Event()

    def beat():
        last = time.monotonic()
        while not stop.is_set():
            time.sleep(0.005)
            gaps.append(time.monotonic() - last)
            last = time.monotonic()
    t = threading.Thread(target=beat)
    t.start()
    try:
        import_file(path)
    finally:
        stop.set()
        t.join()
    assert max(gaps) < 0.5

    class Stop(Exception):
        pass

    def cancel(text, fraction):
        if fraction > 0:
            raise Stop("user")
    with pytest.raises(Stop):
        import_file(path, progress=cancel)


# -- STL / PLY / OFF / 3MF ------------------------------------------------------------------------------
@pytest.mark.parametrize("unit,scale", [(None, 1e-3), ("mm", 1e-3), ("cm", 1e-2), ("m", 1.0), ("in", 0.0254)])
def test_stl_units(tmp_path, unit, scale):
    p = tmp_path / "block.stl"
    box_mesh().export(p)
    r = import_file(p, unit=unit)
    (b, a), = check(r).values()
    assert b.name == "block" and b.group == "" and len(a.vertices) == 8
    np.testing.assert_allclose(extents(r), np.array([20, 30, 40]) * scale, rtol=1e-6)
    np.testing.assert_allclose(b.position, [100 * scale, 0, 0], atol=1e-6)
    assert_solid(a, 24000 * scale ** 3)
    assert b.mass == pytest.approx(24000 * scale ** 3 * 1000, rel=1e-5)
    assert bool(r.warnings) == (scale == 1.0)
    if r.warnings:
        assert "mm" in r.warnings[0]


def test_tiny_model_warns(tmp_path):
    box_mesh((0.02, 0.03, 0.04), (0, 0, 0)).export(tmp_path / "t.stl")
    r = import_file(tmp_path / "t.stl")
    assert "too small" in r.warnings[0] and "m" in r.warnings[0]


def test_ascii_stl_with_two_named_solids(tmp_path):
    a, b = box_mesh(), box_mesh((10, 10, 10), (0, 0, 50))
    text = a.export(file_type="stl_ascii").replace("solid ", "solid Left jaw", 1) \
        + b.export(file_type="stl_ascii").replace("solid ", "solid Right jaw", 1)
    (tmp_path / "jaws.stl").write_text(text)
    parts = check(import_file(tmp_path / "jaws.stl"))
    assert list(parts) == ["Left jaw", "Right jaw"]
    np.testing.assert_allclose(parts["Right jaw"][0].position, [0, 0, 0.05], atol=1e-9)


@pytest.mark.parametrize("ext", ["stl", "ply", "off"])
def test_disconnected_components(tmp_path, ext):
    m = trimesh.util.concatenate([box_mesh(at=(k * 50, 0, 0)) for k in range(3)])
    p = tmp_path / f"three.{ext}"
    m.export(p)
    r = import_file(p)
    assert list(check(r)) == ["three 1", "three 2", "three 3"]
    assert {b.group for b in r.scene_part.bodies.values()} == {"three"}
    assert len(check(import_file(p, split=False))) == 1
    np.testing.assert_allclose(extents(r), [0.12, 0.03, 0.04], atol=1e-7)


def test_too_many_components_stay_together(tmp_path):
    m = trimesh.util.concatenate([box_mesh((1, 1, 1), (3 * k, 0, 0)) for k in range(70)])
    m.export(tmp_path / "dust.stl")
    r = import_file(tmp_path / "dust.stl")
    assert len(check(r)) == 1 and "disconnected" in r.warnings[0]


def test_ply_vertex_colour(tmp_path):
    m = box_mesh()
    m.visual.vertex_colors = np.tile([255, 51, 0, 255], (len(m.vertices), 1))
    m.export(tmp_path / "c.ply")
    (b, _), = check(import_file(tmp_path / "c.ply")).values()
    np.testing.assert_allclose(b.color, [1, 0.2, 0, 1], atol=1e-6)


def write_3mf(path, unit="millimeter", model_extra="", objects=None, build=None):
    m = trimesh.creation.box((10, 20, 30))
    mesh = "<mesh><vertices>" + "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in m.vertices) \
        + "</vertices><triangles>" + "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in m.faces) \
        + "</triangles></mesh>"
    objects = objects or (
        '<basematerials id="9"><base name="red" displaycolor="#FF0000"/><base name="g" displaycolor="#00FF00FF"/></basematerials>'
        f'<object id="1" type="model" name="Brick" pid="9" pindex="1">{mesh}</object>'
        '<object id="2" type="model" name="Pair"><components><component objectid="1"/>'
        '<component objectid="1" transform="0 1 0 -1 0 0 0 0 1 100 0 0"/></components></object>')
    build = build or '<item objectid="2" transform="1 0 0 0 1 0 0 0 1 0 0 15"/>'
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("_rels/.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="r" Target="/3D/3dmodel.model" '
                   'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        z.writestr("3D/3dmodel.model", f'<?xml version="1.0"?>{model_extra}<model unit="{unit}" '
                   'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
                   f"<resources>{objects}</resources><build>{build}</build></model>")
    return path


def test_3mf(tmp_path):
    r = import_file(write_3mf(tmp_path / "p.3mf"))
    parts = check(r)
    assert list(parts) == ["Brick", "Brick 2"]
    (b1, a1), (b2, a2) = parts.values()
    np.testing.assert_allclose(b1.position, [0, 0, 0.015], atol=1e-9)
    np.testing.assert_allclose(b2.position, [0.1, 0, 0.015], atol=1e-9)
    np.testing.assert_allclose(np.ptp(a2.vertices, axis=0), [0.02, 0.01, 0.03], atol=1e-9)
    assert b1.color == [0, 1, 0, 1]
    assert_solid(a1, 6e-6)
    assert_solid(a2, 6e-6)
    np.testing.assert_allclose(extents(import_file(write_3mf(tmp_path / "i.3mf", "inch")))[2], 0.762)
    np.testing.assert_allclose(extents(import_file(tmp_path / "i.3mf", unit="mm"))[2], 0.03)


# -- OBJ ---------------------------------------------------------------------------------------------
BLENDER_OBJ = """# Blender 4
mtllib scene.mtl
o Cube
v 0.1 0.2 -0.1
v 0.1 0.0 -0.1
v 0.1 0.2 0.1
v 0.1 0.0 0.1
v -0.1 0.2 -0.1
v -0.1 0.0 -0.1
v -0.1 0.2 0.1
v -0.1 0.0 0.1
vn 0 1 0
usemtl Red
f 1//1 5//1 7//1 3//1
f 4//1 3//1 7//1 8//1
f 8//1 7//1 5//1 6//1
f 6//1 2//1 4//1 8//1
f 2//1 1//1 3//1 4//1
f 6//1 5//1 1//1 2//1
o Wedge
v 1 0 0
v 1.1 0 0
v 1 0.3 0
v 1 0 0.2
usemtl Blue
f -4 -3 -1
f -4 -1 -2
f -4 -2 -3
f -3 -2 -1
"""


def test_obj_blender_style(tmp_path):
    (tmp_path / "scene.obj").write_text(BLENDER_OBJ)
    (tmp_path / "scene.mtl").write_text("newmtl Red\nKd 0.8 0.1 0.1\nd 1.0\nnewmtl Blue\nKd 0.1 0.1 0.9\nd 0.5\n")
    r = import_file(tmp_path / "scene.obj")
    parts = check(r)
    assert list(parts) == ["Cube", "Wedge"] and not r.warnings
    cube, a = parts["Cube"]
    np.testing.assert_allclose(cube.position, [0, 0, 0.1], atol=1e-9)       # Y-up became Z-up
    assert_solid(a, 0.008)
    assert cube.color == [0.8, 0.1, 0.1, 1.0]
    wedge, a = parts["Wedge"]
    np.testing.assert_allclose(np.ptp(a.vertices, axis=0), [0.1, 0.2, 0.3], atol=1e-9)
    assert_solid(a, 0.001)
    assert wedge.color == [0.1, 0.1, 0.9, 0.5]
    z = check(import_file(tmp_path / "scene.obj", up="z", unit="cm"))
    np.testing.assert_allclose(z["Cube"][0].position, [0, 0.001, 0], atol=1e-9)


def test_obj_outside_resources_are_not_opened(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "secret.mtl").write_text("newmtl Red\nKd 0 1 0\n")
    (tmp_path / "in" / "link.mtl").symlink_to(tmp_path / "secret.mtl")
    for name in ("../secret.mtl", str(tmp_path / "secret.mtl"), "link.mtl", "file:///etc/passwd"):
        (tmp_path / "in" / "a.obj").write_text(BLENDER_OBJ.replace("scene.mtl", name))
        r = import_file(tmp_path / "in" / "a.obj")
        assert "outside" in r.warnings[0]
        assert check(r)["Cube"][0].color == [0.36, 0.58, 0.85, 1.0]


def test_obj_concave_polygon(tmp_path):
    # a U profile extruded; both caps are 8-sided concave polygons
    outline = [(0, 0), (4, 0), (4, 3), (3, 3), (3, 1), (1, 1), (1, 3), (0, 3)]
    lines = [f"v {x} {y} {z}" for z in (0, 2) for x, y in outline]
    lines += ["f " + " ".join(str(i) for i in range(8, 0, -1)), "f " + " ".join(str(i) for i in range(9, 17))]
    lines += [f"f {i + 1} {(i + 1) % 8 + 1} {(i + 1) % 8 + 9} {i + 9}" for i in range(8)]
    (tmp_path / "u.obj").write_text("\n".join(lines))
    (b, a), = check(import_file(tmp_path / "u.obj")).values()
    assert_solid(a, (12 - 4) * 2)
    area = trimesh.Trimesh(a.vertices, a.faces, process=False).area
    assert area == pytest.approx(2 * 8 + 2 * (4 + 3 + 1 + 2 + 2 + 2 + 1 + 3))


# -- glTF --------------------------------------------------------------------------------------------
def test_glb_hierarchy_names_colours_instances(tmp_path):
    r = import_file(write_glb(tmp_path / "rig.glb", *sample_glb_parts()))
    parts = check(r)
    assert list(parts) == ["Base", "Arm", "Knob left", "Knob right"] and not r.warnings
    for _, a in parts.values():
        assert_solid(a)
    np.testing.assert_allclose(np.ptp(parts["Base"][1].vertices, axis=0), [0.2, 0.1, 0.02], atol=1e-6)
    # local +X, turned 90 deg about Y (-> -Z in glTF) is +Y in our Z-up world
    np.testing.assert_allclose(parts["Knob left"][0].position, [0, 0.06, 0.1], atol=1e-6)
    np.testing.assert_allclose(parts["Knob right"][0].position, [0, -0.06, 0.1], atol=1e-6)
    np.testing.assert_allclose(np.ptp(parts["Knob right"][1].vertices, axis=0), 0.06, atol=1e-6)
    np.testing.assert_allclose(parts["Arm"][0].color, [0.9, 0.55, 0.1, 1], atol=1e-6)
    assert {b.group for b, _ in parts.values()} == {"rig"}


def test_glb_shares_translated_instances_and_flips_mirrored(tmp_path):
    m = trimesh.creation.box((1, 1, 1))
    m.apply_translation([5, 0, 0])
    nodes = [{"mesh": 0, "name": "A"}, {"mesh": 0, "name": "B", "translation": [0, 3, 0]},
             {"mesh": 0, "name": "M", "scale": [-1, 1, 1]}]
    parts = check(import_file(write_glb(tmp_path / "i.glb", *build_gltf([(m.vertices, m.faces, None, {})], nodes, [0, 1, 2]))))
    assert parts["A"][0].asset == parts["B"][0].asset != parts["M"][0].asset
    np.testing.assert_allclose(parts["B"][0].position, [5, 0, 3], atol=1e-6)
    np.testing.assert_allclose(parts["M"][0].position, [-5, 0, 0], atol=1e-6)
    assert_solid(parts["M"][1], 1.0)


def test_glb_vertex_colours_and_skin(tmp_path):
    m = trimesh.creation.box((0.1, 0.1, 0.1))
    n = len(m.vertices)
    doc, blob = build_gltf([(m.vertices, m.faces, None, {
        "COLOR_0": np.tile(linear([0.2, 0.6, 0.4]), (n, 1)), "JOINTS_0": np.tile([0.0, 0, 0, 0], (n, 1)),
        "WEIGHTS_0": np.tile([1.0, 0, 0, 0], (n, 1))})],
        [{"name": "Skin", "mesh": 0, "skin": 0, "translation": [9, 9, 9]}, {"name": "Bone", "translation": [0, 1, 0]}], [0, 1],
        skins=[{"joints": [1]}])
    (b, _), = check(import_file(write_glb(tmp_path / "s.glb", doc, blob))).values()
    np.testing.assert_allclose(b.color, [0.2, 0.6, 0.4, 1], atol=1e-6)
    np.testing.assert_allclose(b.position, [0, 0, 1], atol=1e-6)


def test_gltf_external_and_embedded_buffers(tmp_path):
    doc, blob = sample_glb_parts()
    doc["buffers"][0]["uri"] = "my%20data.bin"
    (tmp_path / "rig.gltf").write_text(json.dumps(doc))
    with pytest.raises(ImportError_, match="missing"):
        import_file(tmp_path / "rig.gltf")
    (tmp_path / "my data.bin").write_bytes(blob)
    assert len(check(import_file(tmp_path / "rig.gltf"))) == 4
    doc["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
    (tmp_path / "e.gltf").write_text(json.dumps(doc))
    assert len(check(import_file(tmp_path / "e.gltf"))) == 4
    (tmp_path / "in").mkdir()
    for uri in ("../my%20data.bin", str(tmp_path / "my data.bin"), "https://example.com/a.bin"):
        doc["buffers"][0]["uri"] = uri
        (tmp_path / "in" / "x.gltf").write_text(json.dumps(doc))
        with pytest.raises(ImportError_, match="outside"):
            import_file(tmp_path / "in" / "x.gltf")


def test_gltf_compressed_files_explain_themselves(tmp_path):
    doc, blob = sample_glb_parts()
    doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]
    for mesh in doc["meshes"]:
        mesh["primitives"][0]["extensions"] = {"KHR_draco_mesh_compression": {"bufferView": 0, "attributes": {"POSITION": 0}}}
    for a in doc["accessors"]:
        del a["bufferView"]
    with pytest.raises(ImportError_, match="Draco"):
        import_file(write_glb(tmp_path / "d.glb", doc, blob))
    doc["extensionsRequired"] = ["EXT_meshopt_compression"]
    with pytest.raises(ImportError_, match="meshopt"):
        import_file(write_glb(tmp_path / "m.glb", doc, blob))


def test_glb_written_by_trimesh(tmp_path):
    s = trimesh.Scene()
    s.add_geometry(box_mesh((0.1, 0.2, 0.3), (0, 0, 0)), node_name="Lever", geom_name="lever",
                   transform=matrix([0, 1, 0], quat_axis_angle([0, 0, 1], np.pi / 2)))
    s.export(tmp_path / "t.glb")
    (b, a), = check(import_file(tmp_path / "t.glb")).values()
    assert b.name == "Lever"
    np.testing.assert_allclose(b.position, [0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(np.ptp(a.vertices, axis=0), [0.2, 0.3, 0.1], atol=1e-6)


# -- mesh repair -------------------------------------------------------------------------------------
def test_inverted_and_randomly_flipped_faces_are_fixed(tmp_path):
    m = trimesh.creation.torus(30, 8)
    f = np.array(m.faces)
    flip = np.random.default_rng(1).random(len(f)) < 0.5
    f[flip] = f[flip][:, ::-1]
    for faces, name in ((f, "random"), (np.array(m.faces)[:, ::-1], "inverted")):
        t = trimesh.Trimesh(m.vertices, faces, process=False)
        t.export(tmp_path / f"{name}.stl")
        (_, a), = check(import_file(tmp_path / f"{name}.stl")).values()
        assert_solid(a, m.volume * 1e-9, rel=1e-5)


@pytest.mark.parametrize("inverted", [False, True])
def test_cavity_stays_a_cavity_and_loose_part_inside_is_separate(tmp_path, inverted):
    outer, void, ball = box_mesh((40, 40, 40), (0, 0, 0)), box_mesh((30, 30, 30), (0, 0, 0)), box_mesh((5, 5, 5), (0, 0, 0))
    void.invert()
    m = trimesh.util.concatenate([outer, void, ball])
    if inverted:
        m.invert()
    m.export(tmp_path / "h.stl")
    parts = list(check(import_file(tmp_path / "h.stl")).values())
    assert len(parts) == 2
    assert sorted(volume(a) for _, a in parts) == pytest.approx([125e-9, (64000 - 27000) * 1e-9], rel=1e-5)


def test_side_by_side_inverted_part(tmp_path):
    a, b = box_mesh((40, 40, 40), (0, 0, 0)), box_mesh((10, 10, 10), (100, 0, 0))
    b.invert()
    trimesh.util.concatenate([a, b]).export(tmp_path / "s.stl")
    for split in (True, False):
        parts = check(import_file(tmp_path / "s.stl", split=split))
        assert sum(volume(x) for _, x in parts.values()) == pytest.approx(65e-6, rel=1e-5)


def test_weld_drops_duplicates_and_degenerates():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1e-9, 0, 0], [0.5, 0, 0], [7, 7, 7]], float)
    nv, nf = weld(v, np.array([[0, 1, 2], [2, 3, 1], [0, 3, 1], [0, 4, 1]]))
    assert len(nf) == 1 and len(nv) == 3


def test_orient_survives_moebius_strip():
    n = 40
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = [np.stack([(1 + s * .3 * np.cos(t / 2)) * np.cos(t), (1 + s * .3 * np.cos(t / 2)) * np.sin(t), s * .3 * np.sin(t / 2)], 1)
           for s in (-1, 1)]
    v = np.vstack(rim)
    f = []
    for i in range(n):
        j = (i + 1) % n
        a, b, c, d = i, i + n, (j if i < n - 1 else j + n), (j + n if i < n - 1 else j)
        f += [[a, c, b], [b, c, d]]
    assert len(orient(v, np.array(f))[0]) == 2 * n


def test_open_mesh_uses_hull_mass(tmp_path):
    m = box_mesh()
    trimesh.Trimesh(m.vertices, m.faces[2:], process=False).export(tmp_path / "open.stl")
    r = import_file(tmp_path / "open.stl")
    (b, _), = check(r).values()
    assert b.mass == pytest.approx(0.024, rel=1e-5) and "not closed" in r.warnings[0]
    np.testing.assert_allclose(b.position, [0.1, 0, 0], atol=1e-7)


def test_flat_mesh(tmp_path):
    trimesh.Trimesh([[0, 0, 0], [10, 0, 0], [0, 10, 0]], [[0, 1, 2]], process=False).export(tmp_path / "f.stl")
    r = import_file(tmp_path / "f.stl")
    (b, _), = check(r).values()
    assert b.mass == 0.001 and "flat" in r.warnings[0]


def test_dense_mesh_is_simplified(tmp_path):
    m = trimesh.creation.icosphere(subdivisions=7, radius=50)
    m.export(tmp_path / "dense.stl")
    assert len(m.faces) > 300_000
    start = time.monotonic()
    r = import_file(tmp_path / "dense.stl")
    assert time.monotonic() - start < 20
    (_, a), = check(r).values()
    assert len(a.faces) <= 210_000 and "simplified" in r.warnings[0]
    assert_solid(a, 4 / 3 * np.pi * 0.05 ** 3, rel=1e-3)


# -- bad files ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("ext", sorted(importers.SUPPORTED))
def test_garbage_empty_and_truncated(tmp_path, ext):
    p = tmp_path / f"bad{ext}"
    rng = np.random.default_rng(0)
    for data in (b"", b"\0" * 200, rng.bytes(5000), b"hello world\n" * 50, b"solid x\nfacet normal 0 0 1\nvertex 1 2\n",
                 b"glTF" + rng.bytes(300), b"PK\3\4" + rng.bytes(300), b"OFF\n999999999 9 9\n1 2 3\n",
                 b"ply\nformat binary_little_endian 1.0\nelement vertex 4000000000\nproperty float x\nproperty float y\n"
                 b"property float z\nelement face 4000000000\nproperty list uchar int vertex_indices\nend_header\nabc",
                 b"ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=GARBAGE(#2);\nENDSEC;\nEND-ISO-10303-21;\n",
                 b"DBRep_DrawableShape\n\nCASCADE Topology V1, (c) Matra-Datavision\nLocations 99999\n1 2 3"):
        p.write_bytes(data)
        with pytest.raises(ImportError_) as e:
            import_file(p)
        assert len(str(e.value)) > 10 and "Traceback" not in str(e.value)


def test_truncated_real_files(tmp_path):
    box_mesh().export(tmp_path / "a.stl")
    box_mesh().export(tmp_path / "a.ply")
    write_glb(tmp_path / "a.glb", *sample_glb_parts())
    write_3mf(tmp_path / "a.3mf")
    (tmp_path / "b.stl").write_text(box_mesh().export(file_type="stl_ascii"))
    for name in ("a.stl", "a.ply", "a.glb", "a.3mf", "b.stl"):
        p = tmp_path / name
        data = p.read_bytes()
        p.write_bytes(data[: len(data) * 2 // 3])
        with pytest.raises(ImportError_):
            import_file(p)


def test_nan_and_bad_indices(tmp_path):
    m = box_mesh()
    v = np.array(m.vertices)
    v[3, 1] = np.nan
    record = np.zeros(12, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    record["v"] = v[m.faces]
    (tmp_path / "n.stl").write_bytes(b"\0" * 80 + struct.pack("<I", 12) + record.tobytes())
    with pytest.raises(ImportError_, match="NaN"):
        import_file(tmp_path / "n.stl")
    (tmp_path / "i.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n")
    with pytest.raises(ImportError_, match="does not exist"):
        import_file(tmp_path / "i.obj")
    (tmp_path / "l.obj").write_text("v 0 0 0\nv 1 zero 0\n")
    with pytest.raises(ImportError_, match="line 2"):
        import_file(tmp_path / "l.obj")


def test_gltf_hierarchy_loop_and_lying_accessor(tmp_path):
    doc, blob = sample_glb_parts()
    doc["nodes"][2]["children"] = [1]
    with pytest.raises(ImportError_, match="loop"):
        import_file(write_glb(tmp_path / "l.glb", doc, blob))
    doc, blob = sample_glb_parts()
    doc["accessors"][0]["count"] = 50_000_000
    with pytest.raises(ImportError_, match="incomplete"):
        import_file(write_glb(tmp_path / "c.glb", doc, blob))


def test_3mf_entity_bomb(tmp_path):
    bomb = '<!DOCTYPE m [<!ENTITY a "aaaaaaaaaaaaaaaaaaaa">' + "".join(
        f'<!ENTITY {chr(98 + i)} "{("&" + chr(97 + i) + ";") * 20}">' for i in range(9)) + "]>"
    start = time.monotonic()
    with pytest.raises(ImportError_):
        import_file(write_3mf(tmp_path / "b.3mf", model_extra=bomb, objects='<object id="1" name="x">&j;</object>'))
    assert time.monotonic() - start < 5


def test_arguments(tmp_path):
    (tmp_path / "a.xyz").write_text("1 2 3")
    for call in (lambda: import_file(tmp_path / "a.xyz"), lambda: import_file(tmp_path / "missing.stl"),
                 lambda: import_file(tmp_path / "a.stl", unit="ft"), lambda: import_file(tmp_path / "a.stl", up="x")):
        with pytest.raises(ImportError_):
            call()
    assert issubclass(ImportError_, ValueError)
    assert "*.step" in importers.FILE_FILTER and "*.STL" in importers.FILE_FILTER


def test_no_qt_import():
    import subprocess
    import sys
    code = "import sys, interacti.io.importers, interacti.io.project, interacti.io.export; " \
           "assert not [m for m in sys.modules if m.startswith(('PySide', 'OCP'))]"
    subprocess.run([sys.executable, "-c", code], check=True)


# -- convex decomposition ------------------------------------------------------------------------------
def test_decompose(tmp_path):
    calls = []
    r = import_file(write_step_assembly(tmp_path / "a.step"), decompose=True, progress=lambda t, x: calls.append((t, x)))
    parts = check(r)
    bracket = parts["Bracket é"][1]
    assert 2 <= len(bracket.hulls) <= 24 and len(parts["Hinge pin"][1].hulls) == 1
    pieces = [trimesh.Trimesh(v, f, process=False) for v, f in bracket.hulls]
    assert all(p.is_watertight and p.volume > 0 for p in pieces)
    assert sum(p.volume for p in pieces) == pytest.approx(volume(bracket), rel=0.15)
    lo, hi = np.min([p.bounds[0] for p in pieces], axis=0), np.max([p.bounds[1] for p in pieces], axis=0)
    np.testing.assert_allclose([lo, hi], [bracket.vertices.min(0), bracket.vertices.max(0)], atol=0.002)
    fractions = [x for _, x in calls]
    assert fractions == sorted(fractions) and fractions[0] == 0 and fractions[-1] == 1


def test_decompose_asset_returns_a_new_asset(tmp_path):
    (_, a), = check(import_file(write_sample_stl(tmp_path / "clevis.stl"))).values()
    assert_solid(a, (40 * 8 + 2 * 10 * 22) * 30e-9)
    d = decompose_asset(a)
    assert d.id != a.id and not a.hulls and d.vertices is a.vertices and len(d.hulls) >= 3
    # the slot between the lugs stays open
    slot, lug = [0, a.vertices[:, 1].max() - 0.005, 0], [0.015, a.vertices[:, 1].max() - 0.005, 0]

    def inside(point, v):
        return (ConvexHull(v).equations @ [*point, 1] < -1e-6).all()
    assert not any(inside(slot, v) for v, _ in d.hulls)
    assert any(inside(lug, v) for v, _ in d.hulls)


def test_worker_crash_is_contained(tmp_path, monkeypatch):
    path = write_step_assembly(tmp_path / "a.step")
    real = importers.subprocess.Popen
    monkeypatch.setattr(importers.subprocess, "Popen",
                        lambda c, **k: real([c[0], "-c", "import os; os.kill(os.getpid(), 11)"], **k))
    with pytest.raises(ImportError_, match="crashed"):
        import_file(path)
    monkeypatch.setattr(importers.subprocess, "Popen", lambda c, **k: real([c[0], "-c", "import time; time.sleep(60)"], **k))
    monkeypatch.setattr(importers, "CAD_TIMEOUT", 0.5)
    with pytest.raises(ImportError_, match="too long"):
        import_file(path)
