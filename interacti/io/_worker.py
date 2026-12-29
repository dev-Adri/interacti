"""Stand-alone helper process for the heavy native libraries (OpenCASCADE and CoACD).

Neither library can be interrupted, OpenCASCADE holds the GIL while it works (which would freeze the
UI even from a worker thread) and both may crash outright on malformed input. Running them here makes
imports cancellable, time-limited and crash-proof. Run by path; must not import the interacti package.

    _worker.py cad <file> <kind> <out dir>        -> meta.json + <n>.npz (v, f) + <n>.brep in millimetres
    _worker.py hulls <dir> <seconds>              -> for every <n>.npz (v, f) a hulls_<n>.npz (v0, f0, ..., filled)
    _worker.py bake <dir>                         -> exact CAD shapes in part coordinates, see _brep.bake
    _worker.py inspect <dir>                      -> exact distance and overlap, see _brep.inspect

Protocol on stdout: "P <fraction> <text>" for progress, "E <text>" for a readable error.
"""
import json
import os
import re
import sys
import time

import numpy as np

_channel = None


def say(kind, *parts):
    _channel.write(" ".join([kind, *(str(p).replace("\n", " ") for p in parts)]) + "\n")
    _channel.flush()


class Readable(Exception):
    pass


# -- CAD ------------------------------------------------------------------------------------------
_JUNK_NAME = re.compile(r"^(NAUO\d*|=>.*|\d+|SOLID|COMPOUND|COMPSOLID|SHELL|FACE|PRODUCT|ASSEMBLY|"
                        r"Open CASCADE STEP translator.*|)$", re.I)


def _srgb(c):
    c = min(max(float(c), 0.0), 1.0)
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


class Cad:
    def __init__(self):
        self.meshes, self.shapes, self.parts, self.warnings = [], [], [], []
        self.cache = {}

    # reading ----------------------------------------------------------------
    def read(self, path, kind):
        from OCP.IFSelect import IFSelect_ReturnStatus
        if kind == "brep":
            from OCP.BRep import BRep_Builder
            from OCP.BRepTools import BRepTools
            from OCP.TopoDS import TopoDS_Shape
            shape = TopoDS_Shape()
            if not BRepTools.Read_s(shape, path, BRep_Builder()) or shape.IsNull():
                raise Readable("The BREP file could not be read; it may be damaged.")
            self.color_tool = None
            say("P", 0.4, "Meshing")
            self.simple_shape(shape, "", None, np.eye(4), None, "")
            return

        from OCP.TCollection import TCollection_ExtendedString
        from OCP.TDocStd import TDocStd_Document
        from OCP.XCAFDoc import XCAFDoc_DocumentTool
        if kind == "iges":
            from OCP.IGESCAFControl import IGESCAFControl_Reader as Reader
        else:
            from OCP.STEPCAFControl import STEPCAFControl_Reader as Reader
        reader = Reader()
        reader.SetNameMode(True)
        reader.SetColorMode(True)
        if reader.ReadFile(path) != IFSelect_ReturnStatus.IFSelect_RetDone:
            raise Readable(f"The {kind.upper()} file could not be read; it may be damaged or incomplete.")
        say("P", 0.25, "Building CAD shapes")
        doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
        if not reader.Transfer(doc):
            raise Readable(f"The {kind.upper()} file contains no usable shapes.")
        say("P", 0.4, "Meshing")
        self.color_tool = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
        tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        roots = self.sequence()
        tool.GetFreeShapes(roots)
        roots = list(roots)
        for i, label in enumerate(roots):
            self.label(label, np.eye(4), "", None, 0)
            say("P", 0.4 + 0.5 * (i + 1) / len(roots), "Meshing")
        self.doc = doc  # keep alive

    @staticmethod
    def sequence():
        from OCP.collections import Sequence_TDF_Label
        return Sequence_TDF_Label()

    @staticmethod
    def name_of(label):
        from OCP.TDataStd import TDataStd_Name
        attribute = TDataStd_Name()
        if not label.FindAttribute(TDataStd_Name.GetID_s(), attribute):
            return ""
        name = str(attribute.Get().ToExtString()).strip()
        return "" if _JUNK_NAME.match(name) else name

    def color_of(self, target):
        """sRGB colour of a label or a shape, or None."""
        if self.color_tool is None:
            return None
        from OCP.Quantity import Quantity_ColorRGBA
        from OCP.TDF import TDF_Label
        from OCP.XCAFDoc import XCAFDoc_ColorType as T
        get = self.color_tool.GetColor_s if isinstance(target, TDF_Label) else self.color_tool.GetColor
        for kind in (T.XCAFDoc_ColorSurf, T.XCAFDoc_ColorGen):
            c = Quantity_ColorRGBA()
            if get(target, kind, c):
                rgb = c.GetRGB()
                return [_srgb(rgb.Red()), _srgb(rgb.Green()), _srgb(rgb.Blue()), float(c.Alpha())]
        return None

    @staticmethod
    def matrix_of(location):
        t = location.Transformation()
        m = np.eye(4)
        m[:3] = [[t.Value(r, c) for c in (1, 2, 3, 4)] for r in (1, 2, 3)]
        return m

    # traversal ----------------------------------------------------------------
    def label(self, label, matrix, name, inherited, depth):
        from OCP.TDF import TDF_Label
        from OCP.XCAFDoc import XCAFDoc_ShapeTool as S
        if depth > 64:
            raise Readable("The assembly structure is nested too deeply.")
        if S.IsAssembly_s(label):
            components = self.sequence()
            S.GetComponents_s(label, components)
            inherited = self.color_of(label) or inherited
            for component in components:
                target = TDF_Label()
                if not S.GetReferredShape_s(component, target):
                    continue
                self.label(target, matrix @ self.matrix_of(S.GetLocation_s(component)),
                           self.name_of(component), self.color_of(component) or inherited, depth + 1)
                # a colour on the instance itself wins over the part's own
                own = self.color_of(component)
                if own and not S.IsAssembly_s(target):
                    for part in self.parts[self.last_start:]:
                        part["color"] = own
            return
        from OCP.TCollection import TCollection_AsciiString
        from OCP.TDF import TDF_Tool
        entry = TCollection_AsciiString()
        TDF_Tool.Entry_s(label, entry)
        self.simple_shape(S.GetShape_s(label), name or self.name_of(label), self.color_of(label),
                          matrix, inherited, entry.ToCString())

    def simple_shape(self, shape, name, color, matrix, inherited, key):
        self.last_start = len(self.parts)
        if key not in self.cache:
            self.cache[key] = self.tessellate_solids(shape)
        for index, solid_color in self.cache[key]:
            self.parts.append({"name": name, "mesh": index, "matrix": matrix.tolist(),
                               "color": solid_color or color or inherited})

    # geometry -------------------------------------------------------------------
    @staticmethod
    def explore(shape, what, avoid=None):
        from OCP.TopAbs import TopAbs_ShapeEnum
        from OCP.TopExp import TopExp_Explorer
        e = TopExp_Explorer(shape, what, avoid if avoid is not None else TopAbs_ShapeEnum.TopAbs_SHAPE)
        while e.More():
            yield e.Current()
            e.Next()

    def tessellate_solids(self, shape):
        from OCP.TopAbs import TopAbs_ShapeEnum as A
        if shape.IsNull():
            return []
        solids = list(self.explore(shape, A.TopAbs_SOLID))
        pieces = [(s, self.color_of(s)) for s in solids]
        if not solids:  # surface model (typical for IGES): stitch the faces together
            pieces = [(s, None) for s in self.sew(shape)]
        elif next(self.explore(shape, A.TopAbs_FACE, A.TopAbs_SOLID), None) is not None:
            self.warnings.append("Loose surfaces that do not belong to a solid were ignored.")
        result = []
        for piece, color in pieces:
            mesh, face_color = self.tessellate(piece)
            if mesh is not None:
                self.meshes.append(mesh)
                self.shapes.append(piece)
                result.append((len(self.meshes) - 1, color or face_color))
        return result

    def sew(self, shape):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
        from OCP.TopAbs import TopAbs_ShapeEnum as A
        if next(self.explore(shape, A.TopAbs_FACE), None) is None:
            return []
        diagonal = self.diagonal(shape)
        sewing = BRepBuilderAPI_Sewing(max(diagonal * 1e-5, 1e-6))
        sewing.Add(shape)
        sewing.Perform()
        sewn = sewing.SewedShape()
        if sewn.IsNull():
            return [shape]
        pieces = list(self.explore(sewn, A.TopAbs_SHELL)) + list(self.explore(sewn, A.TopAbs_FACE, A.TopAbs_SHELL))
        return pieces if 0 < len(pieces) <= 256 else [sewn]

    @staticmethod
    def diagonal(shape):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib
        box = Bnd_Box()
        BRepBndLib.Add_s(shape, box)
        if box.IsVoid():
            return 0.0
        a, b = box.CornerMin(), box.CornerMax()
        return float(np.linalg.norm([b.X() - a.X(), b.Y() - a.Y(), b.Z() - a.Z()]))

    def tessellate(self, shape):
        from OCP.BRep import BRep_Tool
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.TopAbs import TopAbs_Orientation, TopAbs_ShapeEnum
        from OCP.TopLoc import TopLoc_Location
        from OCP.TopoDS import TopoDS
        size = self.diagonal(shape)
        if not np.isfinite(size) or not 0 < size < 1e12:
            return None, None
        BRepMesh_IncrementalMesh(shape, size * 1e-3, False, 0.3, True)
        vs, fs, count, missing, colors = [], [], 0, 0, {}
        for current in self.explore(shape, TopAbs_ShapeEnum.TopAbs_FACE):
            face = TopoDS.Face(current)
            location = TopLoc_Location()
            t = BRep_Tool.Triangulation_s(face, location)
            if t is None or not t.NbTriangles():
                missing += 1
                continue
            points = (t.Node(i) for i in range(1, t.NbNodes() + 1))
            v = np.array([(p.X(), p.Y(), p.Z()) for p in points])
            f = np.array([_triangle(t.Triangle(i)) for i in range(1, t.NbTriangles() + 1)]) - 1
            if not location.IsIdentity():
                m = self.matrix_of(location)
                v = v @ m[:3, :3].T + m[:3, 3]
                if np.linalg.det(m[:3, :3]) < 0:
                    f = f[:, ::-1]
            if face.Orientation() == TopAbs_Orientation.TopAbs_REVERSED:
                f = f[:, ::-1]
            color = self.color_of(face)
            if color:
                a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
                area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
                colors[tuple(color)] = colors.get(tuple(color), 0) + area
            vs.append(v)
            fs.append(f + count)
            count += len(v)
        if missing:
            self.warnings.append(f"{missing} CAD face(s) could not be meshed and were left out.")
        if not vs:
            return None, None
        return (np.concatenate(vs), np.concatenate(fs)), list(max(colors, key=colors.get)) if colors else None


def _triangle(t):
    return t.Value(1), t.Value(2), t.Value(3)


def run_cad(path, kind, out):
    _brep = _load_brep()
    cad = Cad()
    say("P", 0.05, "Reading CAD file")
    cad.read(path, kind)
    if not cad.parts:
        raise Readable("The CAD file contains no solids or surfaces.")
    for i, (v, f) in enumerate(cad.meshes):
        np.savez(os.path.join(out, f"{i}.npz"), v=v, f=f)
        target = os.path.join(out, f"{i}.brep")
        try:
            _brep.write(cad.shapes[i], target)
        except Exception:       # the mesh is still usable; the importer reports the missing shape
            if os.path.exists(target):
                os.unlink(target)
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump({"parts": cad.parts, "count": len(cad.meshes), "warnings": sorted(set(cad.warnings))}, fh)


def _load_brep():
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import _brep
    return _brep


def run_bake(folder):
    _load_brep().bake(folder, say)


def run_inspect(folder):
    try:
        _load_brep().inspect(folder)
    except MemoryError:
        raise
    except Exception as e:
        raise Readable(str(e)[:300] or type(e).__name__) from e


# -- Convex decomposition ------------------------------------------------------------------------
MAX_HULLS = 24              # for the approximate fallback
FIT_SECONDS = 45.0          # per mesh, before falling back


def run_hulls(folder, seconds):
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    import _fit
    start = time.monotonic()
    todo = sorted(int(n[:-4]) for n in os.listdir(folder) if re.fullmatch(r"\d+\.npz", n))
    for done, i in enumerate(todo):
        left = float(seconds) - (time.monotonic() - start)
        if left < 0:
            break
        best = 0.0

        def tick(x):
            nonlocal best
            best = max(best, x)
            say("P", (done + 0.95 * best) / len(todo), "Fitting collision shapes")
        tick(0.0)
        with np.load(os.path.join(folder, f"{i}.npz"), allow_pickle=False) as z:
            v, f = z["v"], z["f"]
        center, size = (v.min(0) + v.max(0)) / 2, float(np.ptp(v, axis=0).max())
        v = (v - center) / size
        if _fit.hull_of(v) is None:     # flat
            continue
        if len(f) > 20000:
            import fast_simplification
            v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int64), target_count=20000)[:2]
            v = v.astype(float)
        pieces, solid = _fit.fit(v, f, min(left, FIT_SECONDS), tick)
        filled = False
        if not pieces:
            pieces = _approximate(v, f)
            filled = bool(pieces) and _fit.fills_gaps(solid, pieces)
        data = {"filled": np.array(filled)}
        for k, points in enumerate(pieces):
            hv, hf = _outward(points)
            data[f"v{k}"], data[f"f{k}"] = hv * size + center, hf
        temporary = os.path.join(folder, "partial.npz")
        np.savez(temporary, **data)
        os.replace(temporary, os.path.join(folder, f"hulls_{i}.npz"))


def _approximate(v, f):
    """CoACD, for organic shapes that would need too many exact pieces. May close small holes."""
    import _fit
    import coacd
    coacd.set_log_level("off")
    raw = coacd.run_coacd(coacd.Mesh(v, f), threshold=0.05, max_convex_hull=MAX_HULLS, max_ch_vertex=64,
                          resolution=1500, mcts_iterations=100, mcts_nodes=15)
    pieces = [np.asarray(points, float) for points, _ in raw]
    return [p for p in pieces if _fit.hull_of(p) is not None][:MAX_HULLS]


def _outward(points):
    """Convex hull (vertices, faces) with counter-clockwise outward faces."""
    from scipy.spatial import ConvexHull
    h = ConvexHull(points)
    index = np.full(len(points), -1)
    index[h.vertices] = np.arange(len(h.vertices))
    v, f = points[h.vertices], index[h.simplices]
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), h.equations[:, :3]) < 0
    f[flip] = f[flip][:, ::-1]
    return v, f.astype(np.int32)


def main():
    global _channel
    # native libraries print to stdout: keep the original for our protocol and silence the rest
    _channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    try:
        {"cad": run_cad, "hulls": run_hulls, "bake": run_bake, "inspect": run_inspect}[sys.argv[1]](*sys.argv[2:])
    except Readable as e:
        say("E", e)
        code = 3
    except MemoryError:
        say("E", "Not enough memory to process this file.")
        code = 3
    except Exception as e:
        say("E", f"The file could not be processed ({type(e).__name__}: {str(e)[:300]}).")
        code = 3
    else:
        code = 0
    _channel.flush()
    os._exit(code)  # skip native destructors, which are slow and occasionally crash


if __name__ == "__main__":
    main()
