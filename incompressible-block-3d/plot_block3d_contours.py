"""Plot displacement and pressure contours for the 3-D incompressible block.

Reads the per-case ``nodes.txt`` / ``disp.txt`` / ``pressure.txt`` outputs under
``results3d/incompressible-block`` and writes:

* ``png/block3d_level3_displacement_pressure_slices.png`` -- y=0.5 mid-plane
  slices of uz, displacement magnitude and pressure for the three methods at
  the finest level (level 3);
* ``png/block3d_level3_top_surface_pressure.png`` -- pressure on the loaded
  top surface (z=1);
* ``png/block3d_nsrkpmdev_level_convergence.png`` -- NSRKPMDEV uz and pressure
  slices for refinement levels 0-3.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results3d" / "incompressible-block"
IMAGE_DIR = ROOT / "png"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
LEVELS = (0, 1, 2, 3)
SLICE_Y = 0.5

STYLES = {
    "NIRKPM": "black",
    "NSRKPM": "tab:blue",
    "NSRKPMDEV": "tab:red",
}


def load_case(method, level):
    """Load nodes/displacement/pressure for one (method, level) case."""
    case_dir = RESULT_ROOT / f"{method}3D-incompressible-block-level_{level}-nu0.4999"
    nodes = np.loadtxt(case_dir / "nodes.txt")
    disp = np.loadtxt(case_dir / "disp.txt")
    pressure = np.loadtxt(case_dir / "pressure.txt")
    return nodes, disp, pressure


def grid_shape(nodes, level):
    """Return (nx, ny, nz) of the structured grid and verify ordering."""
    n = 2 ** (level + 1) + 1
    if nodes.shape[0] != n ** 3:
        raise ValueError(f"expected {n**3} nodes, got {nodes.shape[0]}")
    shape = (n, n, n)
    grid = nodes.reshape(shape + (3,))
    # nodes.txt is ordered with x slowest, then y, then z fastest
    x_unique = np.unique(grid[..., 0])
    y_unique = np.unique(grid[..., 1])
    z_unique = np.unique(grid[..., 2])
    assert len(x_unique) == len(y_unique) == len(z_unique) == n
    return shape, grid


def slice_grid(grid, values, axis, index):
    """Extract a 2-D slice along a structured-grid axis."""
    slices = [slice(None)] * 3
    slices[axis] = index
    sub = grid[tuple(slices)]
    sub_values = values.reshape(grid.shape[:-1])[tuple(slices)]
    coords = [sub[..., a] for a in range(3)]
    return coords, sub_values


def contour_panel(axis, x, z, values, vmin, vmax, levels=31, cmap="viridis"):
    """Filled contour plot on an (x, z) grid."""
    contour = axis.contourf(x, z, values, levels=np.linspace(vmin, vmax, levels),
                            cmap=cmap, extend="both")
    return contour


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    data = {}
    grids = {}
    for method in METHODS:
        for level in LEVELS:
            nodes, disp, pressure = load_case(method, level)
            data[(method, level)] = {
                "uz": disp[:, 2],
                "mag": np.linalg.norm(disp, axis=1),
                "pressure": pressure,
            }
            grids[(method, level)] = grid_shape(nodes, level)

    # ---- Figure 1: level-3 comparison on the y=0.5 mid-plane ----
    level = 3
    fields = (
        ("uz", r"$u_z$ displacement", "viridis"),
        ("mag", r"displacement magnitude $|u|$", "viridis"),
        ("pressure", "pressure", "RdBu_r"),
    )
    uz_all = np.concatenate([data[(m, level)]["uz"] for m in METHODS])
    mag_all = np.concatenate([data[(m, level)]["mag"] for m in METHODS])
    shared_limits = {
        "uz": (float(uz_all.min()), float(uz_all.max())),
        "mag": (float(mag_all.min()), float(mag_all.max())),
    }

    figure, axes = plt.subplots(
        len(fields), len(METHODS), figsize=(13.5, 10.5), constrained_layout=True)
    for row, (field, label, cmap) in enumerate(fields):
        for col, method in enumerate(METHODS):
            shape, grid = grids[(method, level)]
            y_index = int(np.argmin(np.abs(np.unique(grid[..., 1]) - SLICE_Y)))
            (x, z, _), values = slice_grid(
                grid, data[(method, level)][field], axis=1, index=y_index)
            if field == "pressure":
                panel_limits = (float(values.min()), float(values.max()))
            else:
                panel_limits = shared_limits[field]
            axis = axes[row, col]
            contour = contour_panel(axis, x, z, values, *panel_limits, cmap=cmap)
            colorbar = figure.colorbar(contour, ax=axis, fraction=0.046, pad=0.02)
            colorbar.ax.tick_params(labelsize=8)
            if row == 0:
                axis.set_title(method, fontsize=12,
                               color=STYLES[method])
            if col == 0:
                axis.set_ylabel(f"{label}\nz", fontsize=10)
            axis.set_xlabel("x", fontsize=10)
            axis.set_aspect("equal")
            axis.tick_params(labelsize=8)
    figure.suptitle(
        f"3-D incompressible block, level {level}, mid-plane y={SLICE_Y} "
        "(x-z)", fontsize=14)
    path = IMAGE_DIR / "block3d_level3_displacement_pressure_slices.png"
    figure.savefig(path, dpi=220)
    plt.close(figure)
    print("Wrote", path)

    # ---- Figure 2: pressure on the loaded top surface (z=1) ----
    figure, axes = plt.subplots(1, len(METHODS), figsize=(14.0, 4.6),
                                constrained_layout=True)
    for col, method in enumerate(METHODS):
        shape, grid = grids[(method, level)]
        z_index = shape[2] - 1
        (x, y, _), values = slice_grid(
            grid, data[(method, level)]["pressure"], axis=2, index=z_index)
        axis = axes[col]
        contour = contour_panel(axis, x, y, values,
                                float(values.min()), float(values.max()),
                                cmap="RdBu_r")
        # loaded region x, y in [0, 0.5]
        axis.plot([0.0, 0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5, 0.0],
                  linestyle="--", color="#333333", linewidth=1.2,
                  label="loaded area")
        axis.plot([0.5], [0.5], marker="o", markersize=5,
                  color=STYLES[method], label="point A")
        colorbar = figure.colorbar(contour, ax=axis, fraction=0.046, pad=0.02)
        colorbar.ax.tick_params(labelsize=8)
        axis.set_title(method, fontsize=12, color=STYLES[method])
        axis.set_xlabel("x", fontsize=10)
        axis.set_ylabel("y", fontsize=10)
        axis.set_aspect("equal")
        axis.tick_params(labelsize=8)
        axis.legend(frameon=False, fontsize=8, loc="lower left")
    figure.suptitle("3-D incompressible block, pressure on loaded top surface "
                    "z=1 (x-y)", fontsize=14)
    path = IMAGE_DIR / "block3d_level3_top_surface_pressure.png"
    figure.savefig(path, dpi=220)
    plt.close(figure)
    print("Wrote", path)

    # ---- Figure 3: NSRKPMDEV level convergence on the y=0.5 mid-plane ----
    method = "NSRKPMDEV"
    fields3 = (
        ("uz", r"$u_z$ displacement", "viridis"),
        ("pressure", "pressure", "RdBu_r"),
    )
    uz_all = np.concatenate([data[(method, lvl)]["uz"] for lvl in LEVELS])
    figure, axes = plt.subplots(
        len(fields3), len(LEVELS), figsize=(16.0, 7.2), constrained_layout=True)
    for row, (field, label, cmap) in enumerate(fields3):
        for col, lvl in enumerate(LEVELS):
            shape, grid = grids[(method, lvl)]
            y_index = int(np.argmin(np.abs(np.unique(grid[..., 1]) - SLICE_Y)))
            (x, z, _), values = slice_grid(
                grid, data[(method, lvl)][field], axis=1, index=y_index)
            if field == "pressure":
                panel_limits = (float(values.min()), float(values.max()))
            else:
                panel_limits = (float(uz_all.min()), float(uz_all.max()))
            axis = axes[row, col]
            contour = contour_panel(axis, x, z, values, *panel_limits, cmap=cmap)
            colorbar = figure.colorbar(contour, ax=axis, fraction=0.046, pad=0.02)
            colorbar.ax.tick_params(labelsize=7)
            if row == 0:
                axis.set_title(f"level {lvl} ($2^{lvl+1}$ nodes/side)",
                               fontsize=11)
            if col == 0:
                axis.set_ylabel(f"{label}\nz", fontsize=10)
            axis.set_xlabel("x", fontsize=10)
            axis.set_aspect("equal")
            axis.tick_params(labelsize=8)
    figure.suptitle(f"{method}: displacement and pressure, mid-plane y={SLICE_Y}",
                    fontsize=14)
    path = IMAGE_DIR / "block3d_nsrkpmdev_level_convergence.png"
    figure.savefig(path, dpi=220)
    plt.close(figure)
    print("Wrote", path)


if __name__ == "__main__":
    main()
