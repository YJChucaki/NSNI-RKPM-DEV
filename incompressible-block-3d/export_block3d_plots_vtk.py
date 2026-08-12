"""Export full-block 3-D results as VTK and contour figures (no overwrite).

Reads the ``results3d/full-block/<method>3D-full-block-level_<r>-nu0.4999``
result folders and writes:

* ``vtk/full-block/``: one STRUCTURED_GRID VTK file per case with point data
  (displacement, displacement magnitude, hydrostatic pressure, stress);
* ``png/fullblock3d_*_level2_*.png``: mid-plane (y=0) displacement/pressure
  contours and top-surface pressure contours for the three methods.

Every output path is checked first; if a file with the chosen name already
exists, a numeric suffix is appended so no existing file is overwritten.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT/"results3d"/"full-block"
VTK_ROOT = ROOT/"vtk"/"full-block"
IMAGE_DIR = ROOT/"png"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
LEVELS = (0, 1, 2)
NU = 0.4999
STYLES = {"NIRKPM": "black", "NSRKPM": "tab:blue",
          "NSRKPMDEV": "tab:red"}


def unique_path(path: Path) -> Path:
    """Return a non-existing path, appending _1, _2, ... if needed."""
    if not path.exists():
        return path
    counter = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def case_folder(method: str, level: int) -> Path:
    return RESULT_ROOT/f"{method}3D-full-block-level_{level}-nu{NU:g}"


def load_case(method: str, level: int):
    folder = case_folder(method, level)
    nodes = np.loadtxt(folder/"nodes.txt")
    disp = np.loadtxt(folder/"disp.txt")
    pressure = np.loadtxt(folder/"pressure.txt")
    stress = np.loadtxt(folder/"stress.txt")
    return nodes, disp, pressure, stress


def grid_reshape(nodes: np.ndarray, values_2d: np.ndarray):
    """Reshape nodal data onto the structured (x, y, z) grid."""
    xs = np.unique(nodes[:, 0])
    ys = np.unique(nodes[:, 1])
    zs = np.unique(nodes[:, 2])
    shape = (len(xs), len(ys), len(zs))
    if nodes.shape[0] != np.prod(shape):
        raise ValueError("nodes do not form a structured grid")
    grid = nodes.reshape(shape+(3,))
    return xs, ys, zs, grid, values_2d.reshape(shape)


def write_vtk(method: str, level: int) -> Path:
    nodes, disp, pressure, stress = load_case(method, level)
    xs, ys, zs = [np.unique(np.round(nodes[:, a], 12)) for a in range(3)]
    lookup = {tuple(np.round(point, 12)): index
              for index, point in enumerate(nodes)}
    order = np.array([
        lookup[(x, y, z)]
        for z in zs for y in ys for x in xs], dtype=int)
    nodes = nodes[order]
    disp = disp[order]
    pressure = pressure[order]
    stress = stress[order]
    magnitude = np.linalg.norm(disp, axis=1)
    lines = [
        "# vtk DataFile Version 3.0",
        f"{method} 3-D RKPM full-block",
        "ASCII", "DATASET STRUCTURED_GRID",
        "DIMENSIONS %d %d %d" % tuple(len(item) for item in (xs, ys, zs)),
        "POINTS %d double" % nodes.shape[0],
    ]
    lines.extend("%.15e %.15e %.15e" % tuple(point) for point in nodes)
    lines.extend(["POINT_DATA %d" % nodes.shape[0],
                  "VECTORS displacement double"])
    lines.extend("%.15e %.15e %.15e" % tuple(value) for value in disp)
    lines.extend(["SCALARS displacement_magnitude double 1",
                  "LOOKUP_TABLE default"])
    lines.extend("%.15e" % value for value in magnitude)
    lines.extend(["SCALARS hydrostatic_pressure double 1",
                  "LOOKUP_TABLE default"])
    lines.extend("%.15e" % value for value in pressure)
    lines.extend(["TENSORS stress double"])
    for sxx, syy, szz, sxy, syz, szx in stress:
        lines.extend([
            "%.15e %.15e %.15e" % (sxx, sxy, szx),
            "%.15e %.15e %.15e" % (sxy, syy, syz),
            "%.15e %.15e %.15e" % (szx, syz, szz),
        ])
    output = unique_path(VTK_ROOT/f"{method}3D-full-block-level_{level}-nu{NU:g}.vtk")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines)+"\n", encoding="ascii")
    return output


def contour_panel(axis, x, y, values, vmin, vmax, cmap="viridis"):
    contour = axis.contourf(x, y, values, levels=np.linspace(vmin, vmax, 41),
                            cmap=cmap, extend="both")
    return contour


def plot_midplane_disp(level: int) -> Path:
    fields = (("uz", r"$u_z$", 2), ("mag", r"$|u|$", None))
    datasets = {}
    for method in METHODS:
        nodes, disp, _, _ = load_case(method, level)
        _, _, _, grid, _ = grid_reshape(nodes, np.zeros(nodes.shape[0]))
        y_coords = grid[..., 1]
        y_index = int(np.argmin(np.abs(y_coords[0, :, 0])))
        datasets[method] = (nodes, disp, grid, y_index)
    figure, axes = plt.subplots(
        len(fields), len(METHODS), figsize=(14.0, 7.0),
        constrained_layout=True)
    for row, (key, label, component) in enumerate(fields):
        values_all = []
        for method in METHODS:
            nodes, disp, grid, y_index = datasets[method]
            if component is None:
                values = np.linalg.norm(disp, axis=1).reshape(grid.shape[:-1])
            else:
                values = disp[:, component].reshape(grid.shape[:-1])
            values_all.append(values[:, y_index, :])
        vmin = min(float(v.min()) for v in values_all)
        vmax = max(float(v.max()) for v in values_all)
        for col, method in enumerate(METHODS):
            nodes, disp, grid, y_index = datasets[method]
            z = grid[0, y_index, :, 2]
            x = grid[:, y_index, 0, 0]
            if component is None:
                values = np.linalg.norm(disp, axis=1).reshape(grid.shape[:-1])
            else:
                values = disp[:, component].reshape(grid.shape[:-1])
            values = values[:, y_index, :].T
            axis = axes[row, col]
            contour = contour_panel(axis, x, z, values, vmin, vmax,
                                    cmap="viridis")
            figure.colorbar(contour, ax=axis, fraction=0.046, pad=0.02)
            if row == 0:
                axis.set_title(method, fontsize=12, color=STYLES[method])
            if col == 0:
                axis.set_ylabel(f"{label}\nz", fontsize=10)
            axis.set_xlabel("x", fontsize=10)
            axis.set_aspect("equal")
    figure.suptitle(f"Full block, level {level}: mid-plane y=0 displacement",
                    fontsize=14)
    output = unique_path(
        IMAGE_DIR/f"fullblock3d_midplane_y0_disp_contours_level{level}.png")
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def plot_midplane_pressure(level: int) -> Path:
    figure, axes = plt.subplots(1, len(METHODS), figsize=(14.0, 4.2),
                                constrained_layout=True)
    panels = []
    for method in METHODS:
        nodes, _, pressure, _ = load_case(method, level)
        _, _, _, grid, _ = grid_reshape(nodes, pressure)
        y_coords = grid[..., 1]
        y_index = int(np.argmin(np.abs(y_coords[0, :, 0])))
        x = grid[:, y_index, 0, 0]
        z = grid[0, y_index, :, 2]
        values = pressure.reshape(grid.shape[:-1])[:, y_index, :].T
        panels.append((method, x, z, values))
    vmin = min(float(v.min()) for _, _, _, v in panels)
    vmax = max(float(v.max()) for _, _, _, v in panels)
    for col, (method, x, z, values) in enumerate(panels):
        axis = axes[col]
        contour = contour_panel(axis, x, z, values, vmin, vmax, cmap="RdBu_r")
        figure.colorbar(contour, ax=axis, fraction=0.046, pad=0.02)
        axis.set_title(method, fontsize=12, color=STYLES[method])
        axis.set_xlabel("x", fontsize=10)
        axis.set_ylabel("z", fontsize=10)
        axis.set_aspect("equal")
    figure.suptitle(f"Full block, level {level}: pressure on mid-plane y=0",
                    fontsize=14)
    output = unique_path(
        IMAGE_DIR/f"fullblock3d_midplane_y0_pressure_contours_level{level}.png")
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def plot_top_pressure(level: int) -> Path:
    figure, axes = plt.subplots(1, len(METHODS), figsize=(14.0, 4.2),
                                constrained_layout=True)
    panels = []
    for method in METHODS:
        nodes, _, pressure, _ = load_case(method, level)
        _, _, _, grid, _ = grid_reshape(nodes, pressure)
        z_index = grid.shape[2]-1
        x = grid[:, 0, z_index, 0]
        y = grid[0, :, z_index, 1]
        values = pressure.reshape(grid.shape[:-1])[:, :, z_index]
        panels.append((method, x, y, values))
    vmin = min(float(v.min()) for _, _, _, v in panels)
    vmax = max(float(v.max()) for _, _, _, v in panels)
    for col, (method, x, y, values) in enumerate(panels):
        axis = axes[col]
        contour = contour_panel(axis, x, y, values, vmin, vmax, cmap="RdBu_r")
        axis.plot([-0.5, 0.5, 0.5, -0.5, -0.5],
                  [-0.5, -0.5, 0.5, 0.5, -0.5],
                  linestyle="--", color="#333333", linewidth=1.2,
                  label="loaded area")
        axis.plot([0.0], [0.0], marker="o", markersize=5,
                  color=STYLES[method], label="point A")
        figure.colorbar(contour, ax=axis, fraction=0.046, pad=0.02)
        axis.set_title(method, fontsize=12, color=STYLES[method])
        axis.set_xlabel("x", fontsize=10)
        axis.set_ylabel("y", fontsize=10)
        axis.set_aspect("equal")
        axis.legend(frameon=False, fontsize=8, loc="lower left")
    figure.suptitle(f"Full block, level {level}: pressure on loaded top "
                    "surface z=L", fontsize=14)
    output = unique_path(
        IMAGE_DIR/f"fullblock3d_top_surface_pressure_contours_level{level}.png")
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, nargs="+", default=[2],
                        help="Refinement levels for the contour figures "
                             "(default: 2).")
    parser.add_argument("--write-vtk", action="store_true",
                        help="Export VTK files for all full-block cases "
                             "(default: false).")
    arguments = parser.parse_args()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    if arguments.write_vtk:
        for method in METHODS:
            for level in LEVELS:
                output = write_vtk(method, level)
                print("Wrote", output)
    for level in arguments.level:
        print("Wrote", plot_midplane_disp(level))
        print("Wrote", plot_midplane_pressure(level))
        print("Wrote", plot_top_pressure(level))


if __name__ == "__main__":
    main()
