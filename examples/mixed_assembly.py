"""Generate a small mixed-format assembly: a CAD bracket (STEP) and a mesh lever with its shaft (GLB).

    .venv/bin/python examples/mixed_assembly.py [output folder]       default: examples/mixed

The files follow what the usual tools write: FreeCAD exports STEP in millimetres, Z up, with names and colours;
Blender exports GLB in metres, Y up, with a base colour material. See examples/README.md for what to do with them.
"""
import sys
from pathlib import Path

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.Quantity import Quantity_Color, Quantity_TypeOfColor
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_ColorType, XCAFDoc_DocumentTool

# Millimetres
HOLE_DIAMETER, HOLE_HEIGHT, WALL = 10.0, 75.0, 12.0
SHAFT_DIAMETER, SHAFT_LENGTH, HUB_HEIGHT, ARM_LENGTH = 9.6, 16.0, 12.0, 80.0
SLATE, AMBER = (0.33, 0.43, 0.52), (0.88, 0.58, 0.26)       # sRGB


def _cylinder(radius, height, at=(0, 0, 0), along=(0, 0, 1)):
    axis = gp_Ax2(gp_Pnt(*map(float, at)), gp_Dir(*map(float, along)))
    return BRepPrimAPI_MakeCylinder(axis, radius, height).Shape()


def _box(low, high):
    return BRepPrimAPI_MakeBox(gp_Pnt(*map(float, low)), gp_Pnt(*map(float, high))).Shape()


def bracket_shape():
    """A base plate with two screw holes and an upright with a round top. The pivot hole runs along Y."""
    y = -WALL / 2
    shape = _box((-35, -25, 0), (35, 25, 8))
    for part in (_box((-17, y, 0), (17, -y, HOLE_HEIGHT)), _cylinder(17, WALL, (0, y, HOLE_HEIGHT), (0, 1, 0))):
        shape = BRepAlgoAPI_Fuse(shape, part).Shape()
    for hole in (_cylinder(HOLE_DIAMETER / 2, WALL + 2, (0, y - 1, HOLE_HEIGHT), (0, 1, 0)),
                 _cylinder(2.75, 10, (-26, 0, -1)), _cylinder(2.75, 10, (26, 0, -1))):
        shape = BRepAlgoAPI_Cut(shape, hole).Shape()
    return shape


def lever_shape():
    """An arm along X with a hub at one end, a grip at the other and a shaft standing up from the hub."""
    shape = _cylinder(11, HUB_HEIGHT)
    for part in (_box((0, -5, 2), (ARM_LENGTH, 5, 10)), _cylinder(8, HUB_HEIGHT, (ARM_LENGTH, 0, 0)),
                 _cylinder(SHAFT_DIAMETER / 2, HUB_HEIGHT + SHAFT_LENGTH)):
        shape = BRepAlgoAPI_Fuse(shape, part).Shape()
    return shape


def write_step(shape, path, name, color):
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    label = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()).AddShape(shape, False)
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))
    XCAFDoc_DocumentTool.ColorTool_s(doc.Main()).SetColor(
        label, Quantity_Color(*color, Quantity_TypeOfColor.Quantity_TOC_sRGB), XCAFDoc_ColorType.XCAFDoc_ColorSurf)
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    writer.SetColorMode(True)
    if not writer.Transfer(doc):
        raise RuntimeError("The STEP translation failed.")
    writer.Write(str(path))
    if not Path(path).is_file():
        raise RuntimeError(f"{path} could not be written.")


def tessellate(shape) -> trimesh.Trimesh:
    BRepMesh_IncrementalMesh(shape, 0.05, False, 0.2)
    vertices, faces = [], []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face, where = TopoDS.Face(explorer.Current()), TopLoc_Location()
        patch, start = BRep_Tool.Triangulation_s(face, where), len(vertices)
        for i in range(1, patch.NbNodes() + 1):
            p = patch.Node(i).Transformed(where.Transformation())
            vertices.append((p.X(), p.Y(), p.Z()))
        for i in range(1, patch.NbTriangles() + 1):
            corners = [start + n - 1 for n in patch.Triangle(i).Get()]
            faces.append(corners[::-1] if face.Orientation() == TopAbs_REVERSED else corners)
        explorer.Next()
    mesh = trimesh.Trimesh(np.array(vertices), np.array(faces), process=False)
    mesh.merge_vertices()
    return mesh


def write_glb(shape, path, name, color):
    mesh = tessellate(shape)
    mesh.apply_scale(0.001)
    mesh.apply_transform([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])        # Z up -> Y up
    linear = [((c + 0.055) / 1.055) ** 2.4 for c in color]                                 # glTF factors are linear
    mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
        name=name, baseColorFactor=[*linear, 1.0], metallicFactor=0.0, roughnessFactor=0.6))
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name=name, geom_name=name)
    scene.export(path)


def generate(folder) -> tuple[Path, Path]:
    """Write bracket.step and lever.glb into ``folder``; returns both paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bracket, lever = folder / "bracket.step", folder / "lever.glb"
    write_step(bracket_shape(), bracket, "Bracket", SLATE)
    write_glb(lever_shape(), lever, "Lever", AMBER)
    return bracket, lever


if __name__ == "__main__":
    for written in generate(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "mixed"):
        print(written)
