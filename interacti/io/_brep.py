"""Exact CAD geometry inside the helper process: placing parts, closest distance and overlap.

Only imported by _worker.py; must not import the interacti package. All lengths are millimetres.
"""
import json
import os

import numpy as np

TOUCH = 1e-5                # mm; closer than this counts as touching, deeper than this as overlapping
MAX_TRIANGLES = 20_000      # highlighted per body


# -- shapes ----------------------------------------------------------------------------------------
def explore(shape, what, avoid=None):
    from OCP.TopAbs import TopAbs_ShapeEnum
    from OCP.TopExp import TopExp_Explorer
    e = TopExp_Explorer(shape, what, avoid if avoid is not None else TopAbs_ShapeEnum.TopAbs_SHAPE)
    while e.More():
        yield e.Current()
        e.Next()


def compound(shapes):
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    out, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(out)
    for s in shapes:
        builder.Add(out, s)
    return out


def write(shape, path):
    """Binary BREP without the display triangles."""
    from OCP.BinTools import BinTools, BinTools_FormatVersion as V
    if not BinTools.Write_s(shape, path, False, False, V.BinTools_FormatVersion_CURRENT):
        raise ValueError("the CAD shape could not be written")


def read(path):
    from OCP.TopoDS import TopoDS_Shape
    shape = TopoDS_Shape()
    with open(path, "rb") as fh:
        text = fh.read(64).lstrip().startswith((b"CASCADE Topology", b"DBRep_DrawableShape"))
    if text:
        from OCP.BRep import BRep_Builder
        from OCP.BRepTools import BRepTools
        ok = BRepTools.Read_s(shape, path, BRep_Builder())
    else:
        from OCP.BinTools import BinTools
        ok = BinTools.Read_s(shape, path)
    if not ok or shape.IsNull():
        raise ValueError("the stored CAD shape is damaged")
    return shape


def place(shape, matrix):
    """Apply a 3x4 matrix. Similarities keep the analytic surfaces; uneven scaling turns them into NURBS."""
    from OCP.gp import gp_GTrsf, gp_Trsf
    m = np.asarray(matrix, float)[:3]
    gram = m[:, :3].T @ m[:, :3]
    s2 = np.trace(gram) / 3
    if not np.isfinite(m).all() or not s2 > 0:
        raise ValueError("a part has an invalid placement")
    if np.abs(gram - s2 * np.eye(3)).max() < 1e-9 * s2:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform as Transform
        t = gp_Trsf()
        t.SetValues(*m.ravel().tolist())
    else:
        from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform as Transform
        t = gp_GTrsf()
        for r in range(3):
            for c in range(4):
                t.SetValue(r + 1, c + 1, float(m[r, c]))
    result = Transform(shape, t, True)
    if not result.IsDone() or result.Shape().IsNull():
        raise ValueError("a CAD shape could not be placed")
    return result.Shape()


def primitive(shape, size):
    """The native shapes: centred on the origin, lengths along Z."""
    from OCP.BRepPrimAPI import (BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder,
                                 BRepPrimAPI_MakeSphere)
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    if shape == "box":
        x, y, z = size["x"], size["y"], size["z"]
        return BRepPrimAPI_MakeBox(gp_Pnt(-x / 2, -y / 2, -z / 2), x, y, z).Shape()
    r = size["radius"]
    if shape == "sphere":
        return BRepPrimAPI_MakeSphere(r).Shape()
    length = size["length"]
    axis = gp_Ax2(gp_Pnt(0, 0, -length / 2), gp_Dir(0, 0, 1))
    if shape == "cone":
        return BRepPrimAPI_MakeCone(axis, r, 0.0, length).Shape()
    cylinder = BRepPrimAPI_MakeCylinder(axis, r, length).Shape()
    if shape == "cylinder":
        return cylinder
    if shape == "capsule":      # overlapping solids are fine: they are always examined one by one
        return compound([cylinder, *(BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, z), r).Shape()
                                     for z in (-length / 2, length / 2))])
    raise ValueError(f"unknown shape {shape}")


def solids_of(shape):
    """(solids, whether open surfaces are left over). Closed shells enclose a volume, so they become solids."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepLib import BRepLib
    from OCP.TopAbs import TopAbs_ShapeEnum as A
    from OCP.TopoDS import TopoDS
    solids = [TopoDS.Solid(s) for s in explore(shape, A.TopAbs_SOLID)]
    loose = []
    for s in explore(shape, A.TopAbs_SHELL, A.TopAbs_SOLID):
        if BRep_Tool.IsClosed_s(s):
            solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(s)).Solid()
            if BRepLib.OrientClosedSolid_s(solid):
                solids.append(solid)
                continue
        loose.append(s)
    loose += explore(shape, A.TopAbs_FACE, A.TopAbs_SHELL)
    return solids, loose


def bounds(shape):
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box)
    box.Enlarge(TOUCH)
    return box


def mesh(shape):
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    box = bounds(shape)
    if not box.IsVoid():
        BRepMesh_IncrementalMesh(shape, max(float(np.sqrt(box.SquareExtent())) * 2e-3, 1e-6), False, 0.3, True)


def triangles(face):
    """(N,3,3) corners of a meshed face, wound like the face."""
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_Orientation
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    location = TopLoc_Location()
    t = BRep_Tool.Triangulation_s(TopoDS.Face(face), location)
    if t is None or not t.NbTriangles():
        return np.zeros((0, 3, 3))
    move = location.Transformation()
    points = [t.Node(i).Transformed(move) for i in range(1, t.NbNodes() + 1)]
    v = np.array([(p.X(), p.Y(), p.Z()) for p in points])
    f = np.array([[t.Triangle(i).Value(k) for k in (1, 2, 3)] for i in range(1, t.NbTriangles() + 1)]) - 1
    return v[f[:, ::-1] if face.Orientation() == TopAbs_Orientation.TopAbs_REVERSED else f]


# -- importing --------------------------------------------------------------------------------------
def bake(folder, say):
    """jobs.json: [[[brep number, matrix], ...], ...] -> baked_<job>.brep in the part's local coordinates."""
    with open(os.path.join(folder, "jobs.json")) as fh:
        jobs = json.load(fh)
    for n, job in enumerate(jobs):
        say("P", n / len(jobs), "Keeping exact CAD shapes")
        try:
            shapes = [place(read(os.path.join(folder, f"{i}.brep")), m) for i, m in job]
            write(shapes[0] if len(shapes) == 1 else compound(shapes), os.path.join(folder, "partial"))
        except Exception:       # this part only keeps its mesh; the importer reports it
            continue
        os.replace(os.path.join(folder, "partial"), os.path.join(folder, f"baked_{n}.brep"))


# -- inspecting ---------------------------------------------------------------------------------------
def inspect(folder):
    """request.json -> result.json. A first result is stored before the overlap test, which may take long or crash."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    with open(os.path.join(folder, "request.json")) as fh:
        request = json.load(fh)
    sides = []
    for part in request:
        shape = read(os.path.join(folder, part["brep"])) if "brep" in part else primitive(part["shape"], part["size"])
        solids, loose = solids_of(place(shape, part["matrix"]))
        if not solids and not loose:
            raise ValueError("a part contains no surfaces")
        sides.append((solids, loose, compound(solids + loose)))
    (solids_a, loose_a, a), (solids_b, loose_b, b) = sides

    extrema = BRepExtrema_DistShapeShape(a, b)
    if not extrema.IsDone() or not extrema.NbSolution() or not np.isfinite(extrema.Value()):
        raise ValueError("the closest points could not be computed")
    distance = float(extrema.Value())
    hit = distance <= TOUCH
    p, q = extrema.PointOnShape1(1), extrema.PointOnShape2(1)
    result = {"status": "contact" if hit else "clear", "distance": 0.0 if hit else distance,
              "point_a": [p.X(), p.Y(), p.Z()], "point_b": [q.X(), q.Y(), q.Z()],
              "triangles_a": [], "triangles_b": [], "note": "", "complete": False}
    _store(folder, result)

    # Also when a distance was found: curved surfaces can cross without the extrema search noticing.
    overlap, unsure = _overlap(solids_a, solids_b)
    if overlap:
        point, ta, tb = overlap
        result.update(status="overlap", distance=0.0, point_a=point, point_b=point,
                      triangles_a=ta, triangles_b=tb)
    elif hit:
        patch = _patch(a, b)
        result.update(triangles_a=patch, triangles_b=patch)
        if unsure:
            result["note"] = "The parts meet, but whether they overlap could not be determined."
        elif loose_a or loose_b:
            result["note"] = "A part has open surfaces without volume, so overlap cannot be ruled out."
    elif unsure:
        result["note"] = "The overlap cross-check could not be completed."
    result["complete"] = True
    _store(folder, result)


def _store(folder, result):
    temporary = os.path.join(folder, "partial")
    with open(temporary, "w") as fh:
        json.dump(result, fh, allow_nan=False)
    os.replace(temporary, os.path.join(folder, "result.json"))


def _overlap(solids_a, solids_b):
    """((point inside both, triangles of A, triangles of B) or None, whether some pair stayed undecided)"""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.TopAbs import TopAbs_ShapeEnum as A
    witness, found_a, found_b, unsure = None, [], [], False
    boxes_b = [bounds(s) for s in solids_b]
    for a in solids_a:
        box = bounds(a)
        for b, other in zip(solids_b, boxes_b):
            if box.IsOut(other):
                continue
            try:
                common = BRepAlgoAPI_Common(a, b)
                if not common.IsDone():
                    unsure = True
                    continue
                shape = common.Shape()
                pieces = [] if shape.IsNull() else list(explore(shape, A.TopAbs_SOLID))
                if not pieces:
                    continue
                mesh(shape)
                point = next(filter(None, (_witness(s, a, b) for s in pieces)), None)
                if point is None:       # a sliver within tolerance, or a wrong result
                    unsure = True
                    continue
                witness = witness or point
                found_a += _surviving(common, a)
                found_b += _surviving(common, b)
            except Exception:
                unsure = True
    return (witness, _limited(found_a), _limited(found_b)) if witness else None, unsure


def _witness(piece, a, b):
    """A point strictly inside both solids: the proof that they overlap, independent of the boolean operation."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.BRepGProp import BRepGProp
    from OCP.gp import gp_Pnt
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_ShapeEnum as A, TopAbs_State
    volume, surface = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(piece, volume)
    BRepGProp.SurfaceProperties_s(piece, surface)
    if not abs(volume.Mass()) > 0 or not surface.Mass() > 0:
        return None
    c = volume.CentreOfMass()
    candidates = [np.array([c.X(), c.Y(), c.Z()])]
    thickness = 2 * abs(volume.Mass()) / surface.Mass()
    for n, face in enumerate(explore(piece, A.TopAbs_FACE)):
        t = triangles(face)
        if n >= 12 or not len(t):
            continue
        normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        size = np.linalg.norm(normal, axis=1)
        k = int(size.argmax())
        if size[k] > 0:
            candidates += [t[k].mean(axis=0) - normal[k] / size[k] * thickness * depth for depth in (0.5, 0.1)]
    for point in candidates:
        at = gp_Pnt(*point.tolist())
        if all(BRepClass3d_SolidClassifier(s, at, TOUCH).State() == TopAbs_State.TopAbs_IN for s in (a, b)):
            return point.tolist()
    return None


def _surviving(common, solid):
    """Triangles of the parts of the solid's own surface that lie inside the other one."""
    from OCP.TopAbs import TopAbs_ShapeEnum as A
    out = []
    for face in explore(solid, A.TopAbs_FACE):
        images = list(common.Modified(face))
        if not images and not common.IsDeleted(face):
            images = [face]
        out += [triangles(f) for f in images]
    return out


def _patch(a, b):
    """Triangles of the area where the surfaces coincide; empty for contact in a point or along a line."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
    from OCP.TopAbs import TopAbs_ShapeEnum as A
    try:
        boxes = bounds(a), bounds(b)
        near = [[f for f in explore(s, A.TopAbs_FACE) if not bounds(f).IsOut(box)]
                for s, box in ((a, boxes[1]), (b, boxes[0]))]
        if not all(near):
            return []
        common = BRepAlgoAPI_Common(compound(near[0]), compound(near[1]))
        if not common.IsDone() or common.Shape().IsNull():
            return []
        mesh(common.Shape())
        return _limited([triangles(f) for f in explore(common.Shape(), A.TopAbs_FACE)])
    except Exception:           # only the highlight is lost
        return []


def _limited(parts):
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts)[:MAX_TRIANGLES].tolist() if parts else []
