"""Export saved square-bar twist load-step fields as a ParaView time series.

The nonlinear solver stores exact converged nodal fields in
``load_step_fields.npz``.  This module converts that compact archive to legacy
VTU files through the shared src writer and creates a PVD collection whose
time coordinate is the applied twist angle in degrees.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "src"))

from data_io.vtk import validate_vtu, write_point_data_vtu_3d  # noqa: E402


ARCHIVE_NAME = "load_step_fields.npz"
SERIES_DIRECTORY = "vtk_load_steps"
CELL_ARCHIVE_NAME = "mesh_cells.npz"


def _pack_cells(cells):
    """Pack mesh cell blocks into arrays that can be stored without pickle."""
    connectivity = []
    offsets = [0]
    types_array_list = []
    types = {"vertex": 1, "line": 3, "triangle": 5, "quad": 9,
             "tetra": 10, "hexahedron": 12, "wedge": 13, "pyramid": 14}
    for block in cells:
        cell_type = getattr(block, "cell_type", None)
        if cell_type not in types:
            raise ValueError(f"unsupported VTK cell type: {cell_type!r}")
        values = np.asarray(getattr(block, "connectivity", ()), dtype=np.int32)
        if values.ndim != 2:
            raise ValueError("cell connectivity must be rank two")
        connectivity.append(values.reshape(-1))
        offsets.extend(offsets[-1] + values.shape[1] * np.arange(1, values.shape[0] + 1))
        types_array = np.full(values.shape[0], types[cell_type], dtype=np.int32)
        types_array_list.append(types_array)
    if not connectivity:
        raise ValueError("cells must contain at least one cell block")
    return (np.concatenate(connectivity), np.asarray(offsets[1:], dtype=np.int32),
            np.concatenate(types_array_list))


def save_load_step_fields(
        case_folder: Path, load_factors: np.ndarray,
        displacement: np.ndarray, pressure: np.ndarray,
        stress: np.ndarray, cells=None) -> Path:
    """Save exact converged nodal fields, including the zero-load frame."""
    case_folder = Path(case_folder)
    case_folder.mkdir(parents=True, exist_ok=True)
    load_factors = np.asarray(load_factors, dtype=float)
    displacement = np.asarray(displacement, dtype=float)
    pressure = np.asarray(pressure, dtype=float)
    stress = np.asarray(stress, dtype=float)
    number_of_steps = load_factors.size
    if displacement.ndim != 3 or displacement.shape[0] != number_of_steps:
        raise ValueError("displacement must have shape (steps, nodes, 3)")
    if displacement.shape[2] != 3:
        raise ValueError("displacement must contain three components")
    number_of_nodes = displacement.shape[1]
    if pressure.shape != (number_of_steps, number_of_nodes):
        raise ValueError("pressure must have shape (steps, nodes)")
    if stress.shape != (number_of_steps, number_of_nodes, 6):
        raise ValueError("stress must have shape (steps, nodes, 6)")
    if number_of_steps < 1 or not np.isclose(load_factors[0], 0.0):
        raise ValueError("the first frame must be the zero-load state")
    if np.any(np.diff(load_factors) <= 0.0):
        raise ValueError("load factors must be strictly increasing")
    archive = case_folder/ARCHIVE_NAME
    np.savez_compressed(
        archive, load_factors=load_factors,
        displacement_mm=displacement, pressure_mpa=pressure,
        cauchy_stress_mpa=stress)
    if cells is not None:
        connectivity, offsets, types = _pack_cells(cells)
        np.savez_compressed(
            case_folder/CELL_ARCHIVE_NAME, connectivity=connectivity,
            offsets=offsets, types=types)
    return archive


def load_load_step_fields(case_folder: Path):
    """Load and validate the compact nodal field archive."""
    case_folder = Path(case_folder)
    nodes = np.atleast_2d(np.loadtxt(case_folder/"nodes_mm.txt"))
    with np.load(case_folder/ARCHIVE_NAME) as archive:
        factors = np.asarray(archive["load_factors"], dtype=float)
        displacement = np.asarray(archive["displacement_mm"], dtype=float)
        pressure = np.asarray(archive["pressure_mpa"], dtype=float)
        stress = np.asarray(archive["cauchy_stress_mpa"], dtype=float)
    steps = factors.size
    if nodes.ndim != 2 or nodes.shape[1] != 3:
        raise ValueError(f"invalid nodes_mm.txt in {case_folder}")
    if displacement.shape != (steps, nodes.shape[0], 3):
        raise ValueError(f"invalid displacement archive shape in {case_folder}")
    if pressure.shape != (steps, nodes.shape[0]):
        raise ValueError(f"invalid pressure archive shape in {case_folder}")
    if stress.shape != (steps, nodes.shape[0], 6):
        raise ValueError(f"invalid stress archive shape in {case_folder}")
    return nodes, factors, displacement, pressure, stress


def export_vtk_series(case_folder: Path, twist_degrees: float = 360.0) -> Path:
    """Write one VTK per saved frame and return the PVD collection path."""
    case_folder = Path(case_folder)
    if not np.isfinite(twist_degrees) or twist_degrees <= 0.0:
        raise ValueError("twist_degrees must be positive and finite")
    nodes, factors, displacement, pressure, stress = load_load_step_fields(
        case_folder)
    cell_archive = case_folder/CELL_ARCHIVE_NAME
    cells = None
    if cell_archive.is_file():
        with np.load(cell_archive) as archive:
            connectivity = np.asarray(archive["connectivity"], dtype=np.int32)
            offsets = np.asarray(archive["offsets"], dtype=np.int32)
            types = np.asarray(archive["types"], dtype=np.int32)
        type_names = {1: "vertex", 3: "line", 5: "triangle", 9: "quad",
                      10: "tetra", 12: "hexahedron", 13: "wedge", 14: "pyramid"}
        blocks = []
        start = 0
        for offset, vtk_type in zip(offsets, types):
            width = int(offset) - start
            name = type_names.get(int(vtk_type))
            if name is None:
                raise ValueError(f"unsupported VTK cell type: {vtk_type}")
            blocks.append((name, start, int(offset), width))
            start = int(offset)
        # Rebuild the lightweight CellBlock protocol expected by the writer.
        class _CellBlock:
            def __init__(self, cell_type, values):
                self.cell_type = cell_type
                self.connectivity = values
        grouped = []
        for name in dict.fromkeys(item[0] for item in blocks):
            selected = [item for item in blocks if item[0] == name]
            widths = {item[3] for item in selected}
            if len(widths) != 1:
                raise ValueError("mixed-width cells of one type are unsupported")
            width = widths.pop()
            values = np.asarray([
                connectivity[item[1]:item[2]]
                for item in selected], dtype=np.int32).reshape(-1, width)
            grouped.append(_CellBlock(name, values))
        cells = tuple(grouped)
    output = case_folder/SERIES_DIRECTORY
    output.mkdir(parents=True, exist_ok=True)
    for stale_frame in output.glob("twist_*.vtu"):
        stale_frame.unlink()
    manifest_rows = []
    pvd_rows = []
    for index, factor in enumerate(factors):
        filename = f"twist_{index:04d}.vtu"
        vtk_path = output/filename
        write_point_data_vtu_3d(
            vtk_path, nodes, displacement[index], pressure[index], stress[index],
            f"{case_folder.name}: load step {index}, lambda={factor:.12g}",
            cells=cells)
        validate_vtu(vtk_path)
        magnitude = np.linalg.norm(displacement[index], axis=1)
        angle = float(twist_degrees)*float(factor)
        manifest_rows.append({
            "frame": index,
            "load_factor": float(factor),
            "twist_angle_degrees": angle,
            "vtk_file": filename,
            "minimum_displacement_magnitude_mm": float(np.min(magnitude)),
            "maximum_displacement_magnitude_mm": float(np.max(magnitude)),
            "minimum_pressure_mpa": float(np.min(pressure[index])),
            "maximum_pressure_mpa": float(np.max(pressure[index])),
        })
        pvd_rows.append(
            f'    <DataSet timestep="{angle:.15e}" group="" part="0" '
            f'file="{filename}"/>')

    fields = list(manifest_rows[0])
    with (output/"load_step_manifest.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    pvd = output/"twist_series.pvd"
    pvd.write_text("\n".join([
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>", *pvd_rows, "  </Collection>", "</VTKFile>", "",
    ]), encoding="utf-8")
    print(f"Exported {len(factors)} frames: {pvd}", flush=True)
    return pvd


def find_case_folders(paths):
    """Resolve case folders from explicit cases or result-root directories."""
    cases = []
    for path in map(Path, paths):
        if (path/ARCHIVE_NAME).is_file() and (path/"nodes_mm.txt").is_file():
            cases.append(path)
            continue
        cases.extend(sorted(
            folder for folder in path.iterdir()
            if folder.is_dir() and (folder/ARCHIVE_NAME).is_file()
            and (folder/"nodes_mm.txt").is_file()))
    return list(dict.fromkeys(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path,
        help="case folders or result roots containing load_step_fields.npz")
    parser.add_argument(
        "--twist-degrees", type=float, default=360.0,
        help="Total twist angle represented by load factor 1 (default: 360).")
    arguments = parser.parse_args()
    cases = find_case_folders(arguments.paths)
    if not cases:
        parser.error(
            "no load_step_fields.npz archives found; legacy final-only results "
            "must be recomputed once with the updated solver")
    for case in cases:
        export_vtk_series(case, arguments.twist_degrees)


if __name__ == "__main__":
    main()
