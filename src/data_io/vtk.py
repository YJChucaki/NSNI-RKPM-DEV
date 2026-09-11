"""Unified VTK exporter for the RKPM verification examples.

Select the problem with ``--case``:

* ``sin-cos``: sinusoidal manufactured-solution folders;
* ``cantilever``: near-incompressible cantilever folders;
* ``driven-cavity``: lid-driven cavity folders.
* ``incompressible-block3d``: quarter-symmetry 3-D block compression folders.

The default export writes particle displacement, displacement magnitude and
hydrostatic pressure as point fields.  Cartesian particles become a VTK
``STRUCTURED_GRID``; perturbed particles are Delaunay-triangulated into a valid
``UNSTRUCTURED_GRID``.  ``--cell-data`` instead writes piecewise-constant
pressure over the clipped Voronoi nodal integration cells.

Physical fields written
-----------------------
* displacement ``u`` (mm) and its magnitude ``|u|``;
* pressure ``p = -tr(sigma)/nDim`` (positive in compression; for the 2-D
  plane-strain solutions ``sigma`` is the in-plane stress tensor and the
  out-of-plane component is dropped);
* piecewise-constant cell pressure over the clipped Voronoi cells
  (``--cell-data``).

The exporter only re-orders/regrids already computed scalar and vector
fields; it performs no interpolation of the RKPM coefficients.
"""

from __future__ import annotations

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, Voronoi, cKDTree


METHODS = (
    "NIRKPM", "NSRKPM", "NSRKPMDEV",
    "NSRKPMDEV_PPS", "NSRKPMDEV_FBAR")
MESHES = ("uniform", "nonuniform")
CASES = ("sin-cos", "cantilever", "driven-cavity", "incompressible-block3d")


def _vtu_data_array(parent, name, values, components=None):
    values = np.asarray(values)
    vtk_type = {
        np.dtype(np.int32): "Int32",
        np.dtype(np.int64): "Int64",
        np.dtype(np.uint8): "UInt8",
        np.dtype(np.float32): "Float32",
        np.dtype(np.float64): "Float64",
    }.get(values.dtype, "Float64")
    array = ET.SubElement(parent, "DataArray", {
        "type": vtk_type, "Name": name, "format": "ascii",
    })
    if components is not None:
        array.set("NumberOfComponents", str(components))
    data = values if vtk_type.startswith(("Int", "UInt")) else values.astype(float)
    if vtk_type.startswith(("Int", "UInt")):
        text = " ".join(str(int(value)) for value in data.reshape(-1))
    else:
        text = " ".join("%.15e" % value for value in data.reshape(-1))
    array.text = "\n" + text + "\n"
    return array


def write_point_data_vtu_3d(
        output: Path, nodes: np.ndarray, displacement: np.ndarray,
        pressure: np.ndarray, stress: np.ndarray, title: str,
        cells=None):
    """Write 3-D point fields as a ParaView-compatible XML ``.vtu`` file.

    If ``cells`` is supplied, it must be an iterable of cell blocks exposing
    ``cell_type`` and ``connectivity``.  Those cells are written as the
    corresponding VTK volume/surface cells.  Without it, the historical
    point-cloud representation (one ``VTK_VERTEX`` per point) is retained.
    """
    nodes = np.asarray(nodes, dtype=float)
    displacement = np.asarray(displacement, dtype=float)
    pressure = np.asarray(pressure, dtype=float).reshape(-1)
    stress = np.asarray(stress, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError("nodes must have shape (n, 3)")
    n = nodes.shape[0]
    if displacement.shape != (n, 3) or pressure.shape != (n,) or stress.shape != (n, 6):
        raise ValueError("point fields have inconsistent shapes")
    connectivity_blocks = []
    if cells is not None:
        vtk_types = {
            "vertex": 1, "line": 3, "triangle": 5, "quad": 9,
            "tetra": 10, "hexahedron": 12, "wedge": 13, "pyramid": 14,
        }
        for block in cells:
            cell_type = getattr(block, "cell_type", None)
            connectivity = np.asarray(getattr(block, "connectivity", ()), dtype=np.int32)
            if cell_type not in vtk_types:
                raise ValueError(f"unsupported VTK cell type: {cell_type!r}")
            if connectivity.ndim != 2 or (
                    connectivity.size and connectivity.min() < 0) or (
                    connectivity.size and connectivity.max() >= n):
                raise ValueError("invalid cell connectivity")
            connectivity_blocks.append((connectivity, vtk_types[cell_type]))
    if connectivity_blocks:
        cell_count = sum(block.shape[0] for block, _ in connectivity_blocks)
    else:
        cell_count = n
    root = ET.Element("VTKFile", {
        "type": "UnstructuredGrid", "version": "0.1",
        "byte_order": "LittleEndian"})
    grid = ET.SubElement(root, "UnstructuredGrid")
    piece = ET.SubElement(grid, "Piece", {"NumberOfPoints": str(n), "NumberOfCells": str(cell_count)})
    point_data = ET.SubElement(piece, "PointData")
    _vtu_data_array(point_data, "displacement", displacement, 3)
    _vtu_data_array(point_data, "displacement_magnitude", np.linalg.norm(displacement, axis=1))
    _vtu_data_array(point_data, "hydrostatic_pressure", pressure)
    stress_tensor = np.zeros((n, 9), dtype=float)
    sxx, syy, szz, sxy, syz, szx = stress.T
    stress_tensor[:, [0, 1, 2, 3, 4, 5, 6, 7, 8]] = np.column_stack((
        sxx, sxy, szx, sxy, syy, syz, szx, syz, szz))
    _vtu_data_array(point_data, "stress", stress_tensor, 9)
    points = ET.SubElement(piece, "Points")
    _vtu_data_array(points, "Points", nodes, 3)
    cells = ET.SubElement(piece, "Cells")
    if connectivity_blocks:
        connectivity = np.concatenate([block.reshape(-1) for block, _ in connectivity_blocks])
        sizes = np.concatenate([
            np.full(block.shape[0], block.shape[1], dtype=np.int32)
            for block, _ in connectivity_blocks])
        offsets = np.cumsum(sizes, dtype=np.int32)
        types = np.concatenate([
            np.full(block.shape[0], vtk_type, dtype=np.int32)
            for block, vtk_type in connectivity_blocks])
    else:
        connectivity = np.arange(n, dtype=np.int32)
        offsets = np.arange(1, n + 1, dtype=np.int32)
        types = np.ones(n, dtype=np.int32)
    _vtu_data_array(cells, "connectivity", connectivity)
    _vtu_data_array(cells, "offsets", offsets)
    _vtu_data_array(cells, "types", types)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    # Use an explicit UTF-8 declaration; some ParaView builds reject the
    # single-quoted ASCII declaration emitted by ElementTree.
    payload = ET.tostring(root, encoding="utf-8")
    output.write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n' + payload)


def validate_vtu(path: Path):
    """Validate the common punch point-field VTU schema."""
    root = ET.parse(path).getroot()
    if root.get("type") != "UnstructuredGrid":
        raise ValueError("Invalid VTU %s; expected UnstructuredGrid" % path)
    names = {item.get("Name") for item in root.findall(".//PointData/DataArray")}
    required = {"displacement", "displacement_magnitude", "hydrostatic_pressure", "stress"}
    missing = required - names
    if missing:
        raise ValueError("Invalid VTU %s; missing %s" % (path, sorted(missing)))


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def case_pattern(case_name: str):
    method = r"(NIRKPM|NSRKPM|NSRKPMDEV_PPS|NSRKPMDEV_FBAR|NSRKPMDEV)"
    common = r"mesh_(\d+)-(linear|quadratic)_ghost_(True|False)(?:_nu(.+))?"
    if case_name == "sin-cos":
        return re.compile(r"^"+method+r"-(uniform|nonuniform)-"+common+r"$")
    if case_name == "cantilever":
        return re.compile(
            r"^"+method+r"-cantilever-(?:(uniform|nonuniform)-)?"
            + common+r"$")
    if case_name == "driven-cavity":
        return re.compile(
            r"^"+method+r"-driven-cavity-"
            r"(uniform|nonuniform)-"+common+r"$")
    if case_name == "incompressible-block3d":
        return re.compile(
            r"^(NIRKPM|NSRKPM|NSRKPMDEV)3D-incompressible-block-"
            r"level_(\d+)-nu(.+)$")
    raise ValueError("Unknown case: %s" % case_name)


def parse_folder_name(case_name: str, folder_name: str):
    match = case_pattern(case_name).match(folder_name)
    if match is None:
        return None
    groups = match.groups()
    if case_name == "incompressible-block3d":
        method, level, nu = groups
        mesh, basis, ghost = "uniform", "linear", False
    elif case_name == "cantilever":
        method, mesh, level, basis, ghost, nu = groups
        mesh = mesh or "uniform"
    else:
        method, mesh, level, basis, ghost, nu = groups
    return {
        "method": method,
        "mesh": mesh,
        "level": int(level),
        "basis": basis,
        "ghost": ghost if isinstance(ghost, bool) else parse_bool(ghost),
        "nu": nu,
    }


def find_result_folders(
        root: Path,
        case_name: str,
        methods,
        meshes,
        levels,
        basis_order: str,
        ghost_layer: bool,
        nu: str | None):
    """Find result folders matching the chosen problem and filters."""
    matches = []
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        metadata = parse_folder_name(case_name, folder.name)
        if metadata is None:
            continue
        if metadata["method"] not in methods or metadata["mesh"] not in meshes:
            continue
        if levels is not None and metadata["level"] not in levels:
            continue
        if (case_name != "incompressible-block3d"
                and (metadata["basis"] != basis_order
                     or metadata["ghost"] != ghost_layer)):
            continue
        if case_name != "incompressible-block3d":
            if nu is None:
                if metadata["nu"] is not None:
                    continue
            elif metadata["nu"] != nu:
                continue
        elif nu is not None and metadata["nu"] != nu:
            continue
        required = ("nodes.txt", "disp.txt", "pressure.txt")
        if not all((folder/name).is_file() for name in required):
            continue
        matches.append((metadata, folder))
    method_order = {method: index for index, method in enumerate(METHODS)}
    mesh_order = {mesh: index for index, mesh in enumerate(MESHES)}
    return sorted(matches, key=lambda item: (
        method_order[item[0]["method"]], mesh_order[item[0]["mesh"]],
        item[0]["level"]))


def default_bounds(case_name: str):
    if case_name == "cantilever":
        return 0.0, 48.0, -6.0, 6.0
    if case_name == "incompressible-block3d":
        return 0.0, 1.0, 0.0, 1.0
    return -1.0, 1.0, -1.0, 1.0


def physical_mask(folder: Path, nodes: np.ndarray, bounds):
    flag_path = folder/"physical_node_flag.txt"
    if flag_path.is_file():
        mask = np.atleast_1d(np.loadtxt(flag_path, dtype=int)).astype(bool)
        if mask.size != nodes.shape[0]:
            raise ValueError("Invalid physical_node_flag.txt in %s" % folder)
        return mask
    xmin, xmax, ymin, ymax = bounds
    tolerance = 1.0e-9*max(xmax-xmin, ymax-ymin, 1.0)
    return (
        (nodes[:, 0] >= xmin-tolerance)
        & (nodes[:, 0] <= xmax+tolerance)
        & (nodes[:, 1] >= ymin-tolerance)
        & (nodes[:, 1] <= ymax+tolerance))


def load_fields(folder: Path, bounds):
    nodes_all = np.atleast_2d(np.loadtxt(folder/"nodes.txt"))
    displacement_all = np.atleast_2d(np.loadtxt(folder/"disp.txt"))
    pressure_all = np.atleast_1d(np.loadtxt(folder/"pressure.txt"))
    if not (nodes_all.shape[0] == displacement_all.shape[0]
            == pressure_all.size):
        raise ValueError("Inconsistent field lengths in %s" % folder)
    mask = physical_mask(folder, nodes_all, bounds)
    return (
        nodes_all, mask, nodes_all[mask],
        displacement_all[mask], pressure_all[mask])


def structured_order(nodes: np.ndarray):
    """Return (nx, ny, reorder) for a Cartesian product, otherwise None."""
    rounded_x = np.round(nodes[:, 0], 12)
    rounded_y = np.round(nodes[:, 1], 12)
    unique_x = np.unique(rounded_x)
    unique_y = np.unique(rounded_y)
    if unique_x.size*unique_y.size != nodes.shape[0]:
        return None
    lookup = {
        (x_value, y_value): index
        for index, (x_value, y_value) in enumerate(zip(rounded_x, rounded_y))
    }
    try:
        order = np.array([
            lookup[(x_value, y_value)]
            for y_value in unique_y
            for x_value in unique_x
        ], dtype=int)
    except KeyError:
        return None
    return unique_x.size, unique_y.size, order


def point_data_lines(displacement: np.ndarray, pressure: np.ndarray):
    magnitude = np.linalg.norm(displacement, axis=1)
    lines = [
        "POINT_DATA %d" % displacement.shape[0],
        "VECTORS displacement double",
    ]
    lines.extend(
        "%.15e %.15e 0.000000000000000e+00" % (ux, uy)
        for ux, uy in displacement)
    lines.extend([
        "SCALARS displacement_magnitude double 1",
        "LOOKUP_TABLE default",
    ])
    lines.extend("%.15e" % value for value in magnitude)
    lines.extend([
        "SCALARS hydrostatic_pressure double 1",
        "LOOKUP_TABLE default",
    ])
    lines.extend("%.15e" % value for value in pressure)
    return lines


def structured_order_3d(nodes: np.ndarray):
    """Return Cartesian 3-D dimensions and VTK x-fastest ordering."""
    rounded = np.round(nodes, 12)
    unique = [np.unique(rounded[:, axis]) for axis in range(3)]
    if np.prod([values.size for values in unique]) != nodes.shape[0]:
        raise ValueError("3-D incompressible block nodes are not Cartesian")
    lookup = {tuple(point): index for index, point in enumerate(rounded)}
    order = np.array([
        lookup[(x, y, z)]
        for z in unique[2] for y in unique[1] for x in unique[0]], dtype=int)
    return tuple(values.size for values in unique), order


def write_point_data_vtk_3d(
        output: Path, nodes: np.ndarray, displacement: np.ndarray,
        pressure: np.ndarray, stress: np.ndarray, title: str):
    dimensions, order = structured_order_3d(nodes)
    nodes = nodes[order]
    displacement = displacement[order]
    pressure = pressure[order]
    stress = stress[order]
    magnitude = np.linalg.norm(displacement, axis=1)
    lines = [
        "# vtk DataFile Version 3.0", title, "ASCII",
        "DATASET STRUCTURED_GRID",
        "DIMENSIONS %d %d %d" % dimensions,
        "POINTS %d double" % nodes.shape[0],
    ]
    lines.extend("%.15e %.15e %.15e" % tuple(point) for point in nodes)
    lines.extend(["POINT_DATA %d" % nodes.shape[0], "VECTORS displacement double"])
    lines.extend("%.15e %.15e %.15e" % tuple(value) for value in displacement)
    lines.extend(["SCALARS displacement_magnitude double 1", "LOOKUP_TABLE default"])
    lines.extend("%.15e" % value for value in magnitude)
    lines.extend(["SCALARS hydrostatic_pressure double 1", "LOOKUP_TABLE default"])
    lines.extend("%.15e" % value for value in pressure)
    lines.append("TENSORS stress double")
    for sxx, syy, szz, sxy, syz, szx in stress:
        lines.extend([
            "%.15e %.15e %.15e" % (sxx, sxy, szx),
            "%.15e %.15e %.15e" % (sxy, syy, syz),
            "%.15e %.15e %.15e" % (szx, syz, szz),
        ])
    output.write_text("\n".join(lines)+"\n", encoding="ascii")


def write_point_data_vtk(
        output: Path,
        nodes: np.ndarray,
        displacement: np.ndarray,
        pressure: np.ndarray,
        title: str):
    """Write structured or Delaunay-triangulated point-field VTK."""
    topology = structured_order(nodes)
    lines = ["# vtk DataFile Version 3.0", title, "ASCII"]
    if topology is not None:
        nx, ny, order = topology
        nodes = nodes[order]
        displacement = displacement[order]
        pressure = pressure[order]
        lines.extend([
            "DATASET STRUCTURED_GRID",
            "DIMENSIONS %d %d 1" % (nx, ny),
            "POINTS %d double" % nodes.shape[0],
        ])
        lines.extend(
            "%.15e %.15e 0.000000000000000e+00" % (x, y)
            for x, y in nodes)
    else:
        triangles = Delaunay(nodes).simplices
        lines.extend([
            "DATASET UNSTRUCTURED_GRID",
            "POINTS %d double" % nodes.shape[0],
        ])
        lines.extend(
            "%.15e %.15e 0.000000000000000e+00" % (x, y)
            for x, y in nodes)
        lines.append("CELLS %d %d" % (triangles.shape[0], 4*triangles.shape[0]))
        lines.extend(
            "3 %d %d %d" % tuple(triangle)
            for triangle in triangles)
        lines.append("CELL_TYPES %d" % triangles.shape[0])
        lines.extend("5" for _ in triangles)  # VTK_TRIANGLE
    lines.extend(point_data_lines(displacement, pressure))
    output.write_text("\n".join(lines)+"\n", encoding="ascii")


def clip_polygon_to_box(polygon: np.ndarray, bounds):
    """Clip a polygon to an axis-aligned rectangle."""
    xmin, xmax, ymin, ymax = bounds

    def clip(points, inside, intersection):
        if not points:
            return []
        result = []
        previous = points[-1]
        previous_inside = inside(previous)
        for current in points:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    result.append(intersection(previous, current))
                result.append(current)
            elif previous_inside:
                result.append(intersection(previous, current))
            previous = current
            previous_inside = current_inside
        return result

    tiny = 1.0e-30
    points = [np.asarray(point, dtype=float) for point in polygon]
    points = clip(points, lambda point: point[0] >= xmin,
                  lambda a, b: a+(b-a)*(xmin-a[0])/(b[0]-a[0]+tiny))
    points = clip(points, lambda point: point[0] <= xmax,
                  lambda a, b: a+(b-a)*(xmax-a[0])/(b[0]-a[0]+tiny))
    points = clip(points, lambda point: point[1] >= ymin,
                  lambda a, b: a+(b-a)*(ymin-a[1])/(b[1]-a[1]+tiny))
    points = clip(points, lambda point: point[1] <= ymax,
                  lambda a, b: a+(b-a)*(ymax-a[1])/(b[1]-a[1]+tiny))
    return np.asarray(points)


def clipped_voronoi_cells(nodes_all: np.ndarray, mask: np.ndarray, bounds):
    """Build physical nodal integration cells clipped to the body rectangle."""
    physical_nodes = nodes_all[mask]
    nearest = cKDTree(physical_nodes).query(physical_nodes, 2)[0][:, 1]
    fallback_spacing = np.where(np.isfinite(nearest), nearest, 1.0)
    voronoi = Voronoi(nodes_all)
    polygons = []
    for local_index, node_index in enumerate(np.where(mask)[0]):
        region = voronoi.regions[voronoi.point_region[node_index]]
        if region and -1 not in region:
            polygon = voronoi.vertices[region]
        else:
            x, y = nodes_all[node_index]
            half = fallback_spacing[local_index]/2.0
            polygon = np.array([
                [x-half, y-half], [x+half, y-half],
                [x+half, y+half], [x-half, y+half]])
        polygon = clip_polygon_to_box(polygon, bounds)
        if polygon.shape[0] < 3:
            raise ValueError("Invalid Voronoi cell at node %d" % node_index)
        polygons.append(polygon)
    return polygons


def deduplicate_vertices(polygons):
    unique = {}
    vertices = []
    connectivity = []
    for polygon in polygons:
        cell = []
        for vertex in polygon:
            key = tuple(np.round(vertex, 12))
            if key not in unique:
                unique[key] = len(vertices)
                vertices.append(vertex)
            cell.append(unique[key])
        connectivity.append(cell)
    return np.asarray(vertices), connectivity


def write_cell_pressure_vtk(
        output: Path, polygons, pressure: np.ndarray, title: str):
    """Write constant nodal pressure over the clipped Voronoi cells."""
    vertices, connectivity = deduplicate_vertices(polygons)
    total_size = sum(len(cell)+1 for cell in connectivity)
    lines = [
        "# vtk DataFile Version 3.0", title, "ASCII",
        "DATASET UNSTRUCTURED_GRID",
        "POINTS %d double" % vertices.shape[0],
    ]
    lines.extend(
        "%.15e %.15e 0.000000000000000e+00" % (x, y)
        for x, y in vertices)
    lines.append("CELLS %d %d" % (len(connectivity), total_size))
    lines.extend(
        " ".join([str(len(cell))]+[str(index) for index in cell])
        for cell in connectivity)
    lines.append("CELL_TYPES %d" % len(connectivity))
    lines.extend("7" for _ in connectivity)  # VTK_POLYGON
    lines.extend([
        "CELL_DATA %d" % len(connectivity),
        "SCALARS hydrostatic_pressure double 1",
        "LOOKUP_TABLE default",
    ])
    lines.extend("%.15e" % value for value in pressure)
    output.write_text("\n".join(lines)+"\n", encoding="ascii")


def validate_vtk(path: Path, cell_data: bool):
    text = path.read_text(encoding="ascii")
    required = [
        "# vtk DataFile Version 3.0", "POINTS ",
        "SCALARS hydrostatic_pressure double 1",
    ]
    if cell_data:
        required.extend(["CELLS ", "CELL_TYPES ", "CELL_DATA "])
    else:
        required.extend([
            "POINT_DATA ", "VECTORS displacement double",
            "SCALARS displacement_magnitude double 1"])
    missing = [token for token in required if token not in text]
    if missing:
        raise ValueError("Invalid VTK %s; missing %s" % (path, missing))


def write_manifest(output_dir: Path, case_name: str, written, cell_data: bool):
    lines = [
        "# %s VTK files" % case_name,
        "",
        "导出模式：%s。" % ("Voronoi CELL_DATA 压力" if cell_data
                            else "POINT_DATA 位移和压力"),
        "",
        "ParaView 中使用 `hydrostatic_pressure` 显示压力云图。",
        "未使用 `--cell-data` 时还可选择 `displacement` 和 "
        "`displacement_magnitude`。",
        "",
        "## 文件",
        "",
    ]
    lines.extend("- `%s`" % path.name for path in written)
    (output_dir/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def build_argument_parser(default_case: str):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", "--problem", dest="case_name", choices=CASES,
                        default=default_case,
                        help="problem name (default: %s)" % default_case)
    parser.add_argument("--root", type=Path, default=None,
                        help="result root; defaults depend on --case")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="VTK destination (default: <root>/vtk)")
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=list(METHODS))
    parser.add_argument("--mesh-type", choices=("uniform", "nonuniform", "all"),
                        default="uniform")
    parser.add_argument("--levels", type=int, nargs="+", default=None)
    parser.add_argument("--basis-order", choices=("linear", "quadratic"),
                        default="linear")
    parser.add_argument("--ghost-layer", type=parse_bool, default=True)
    parser.add_argument("--nu", default=None,
                        help="exact nu suffix; omit for legacy unsuffixed folders")
    parser.add_argument("--xmin", type=float, default=None)
    parser.add_argument("--xmax", type=float, default=None)
    parser.add_argument("--ymin", type=float, default=None)
    parser.add_argument("--ymax", type=float, default=None)
    parser.add_argument("--extent", type=float, default=None,
                        help="backward-compatible square half-width override")
    parser.add_argument("--cell-data", action="store_true",
                        help="write pressure on clipped Voronoi cells")
    return parser


def main(default_case: str = "sin-cos"):
    arguments = build_argument_parser(default_case).parse_args()
    script_dir = Path(__file__).resolve().parent
    benchmark_root = script_dir.parents[1]/"benchmark"
    if arguments.root is not None:
        root = arguments.root.resolve()
    elif arguments.case_name == "sin-cos":
        root = benchmark_root/"sin-cos"
    elif arguments.case_name == "cantilever":
        root = benchmark_root/"cantilever"
    elif arguments.case_name == "driven-cavity":
        root = benchmark_root/"driven-cavity"/"driven_cavity_results"
    elif arguments.case_name == "incompressible-block3d":
        root = (
            benchmark_root/"incompressible-block-3d"/"results3d"
            /"incompressible-block")
    else:
        raise ValueError("unknown case: %s" % arguments.case_name)
    if not root.is_dir():
        raise FileNotFoundError("Result root does not exist: %s" % root)
    if arguments.case_name == "incompressible-block3d" and arguments.cell_data:
        raise ValueError("--cell-data is currently available for 2-D cases only")

    bounds = list(default_bounds(arguments.case_name))
    if arguments.extent is not None:
        bounds = [-arguments.extent, arguments.extent,
                  -arguments.extent, arguments.extent]
    overrides = (arguments.xmin, arguments.xmax, arguments.ymin, arguments.ymax)
    bounds = tuple(
        default if override is None else override
        for default, override in zip(bounds, overrides))
    if not (bounds[0] < bounds[1] and bounds[2] < bounds[3]):
        raise ValueError("Invalid physical-domain bounds: %s" % (bounds,))

    meshes = MESHES if arguments.mesh_type == "all" else (arguments.mesh_type,)
    if arguments.case_name == "cantilever" and "nonuniform" in meshes:
        raise ValueError("The current cantilever result naming supports uniform mesh only")
    folders = find_result_folders(
        root, arguments.case_name, tuple(arguments.methods), meshes,
        arguments.levels, arguments.basis_order,
        arguments.ghost_layer, arguments.nu)
    if not folders:
        raise FileNotFoundError(
            "No matching %s result folders in %s" % (arguments.case_name, root))

    output_dir = (arguments.output_dir.resolve()
                  if arguments.output_dir is not None else root/"vtk")
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for metadata, folder in folders:
        nodes_all, mask, nodes, displacement, pressure = load_fields(folder, bounds)
        suffix = "_cells.vtk" if arguments.cell_data else ".vtk"
        output = output_dir/(folder.name+suffix)
        title = "%s: %s displacement and hydrostatic pressure" % (
            arguments.case_name, folder.name)
        if arguments.case_name == "incompressible-block3d":
            stress = np.atleast_2d(np.loadtxt(folder/"stress.txt"))[mask]
            if stress.shape != (nodes.shape[0], 6):
                raise ValueError("Invalid six-component stress field in %s" % folder)
            write_point_data_vtk_3d(
                output, nodes, displacement, pressure, stress, title)
        elif arguments.cell_data:
            polygons = clipped_voronoi_cells(nodes_all, mask, bounds)
            write_cell_pressure_vtk(output, polygons, pressure, title)
        else:
            write_point_data_vtk(output, nodes, displacement, pressure, title)
        validate_vtk(output, arguments.cell_data)
        written.append(output)

    write_manifest(output_dir, arguments.case_name, written, arguments.cell_data)
    print("Case: %s" % arguments.case_name)
    print("Wrote %d VTK file(s) to %s" % (len(written), output_dir))
    for path in written:
        print("  "+path.name)


if __name__ == "__main__":
    main()
