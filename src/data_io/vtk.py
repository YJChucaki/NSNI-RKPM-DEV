"""VTK/VTU writers accepting explicit geometry and physical field arrays.

Benchmark directory discovery and CLI live in benchmark/tools/export_vtk.py.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree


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
        cells=None, *, cell_pressure=None, cell_stress=None):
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
    cell_data = ET.SubElement(piece, "CellData")
    if cell_pressure is not None:
        cell_pressure = np.asarray(cell_pressure, dtype=float).reshape(-1)
        if cell_pressure.shape != (cell_count,) or not np.all(np.isfinite(cell_pressure)):
            raise ValueError("cell_pressure must have one finite value per output cell")
        _vtu_data_array(cell_data, "cell_pressure", cell_pressure)
    if cell_stress is not None:
        cell_stress = np.asarray(cell_stress, dtype=float)
        if cell_stress.shape != (cell_count, 6) or not np.all(np.isfinite(cell_stress)):
            raise ValueError("cell_stress must have finite shape (cell, 6)")
        cell_tensor = np.zeros((cell_count, 9), dtype=float)
        sxx, syy, szz, sxy, syz, szx = cell_stress.T
        cell_tensor[:] = np.column_stack((
            sxx, sxy, szx, sxy, syy, syz, szx, syz, szz))
        _vtu_data_array(cell_data, "cell_stress", cell_tensor, 9)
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
    _vtu_data_array(cell_data, "cell_id", np.arange(cell_count, dtype=np.int32))
    _vtu_data_array(cell_data, "vtk_cell_type", types)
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
