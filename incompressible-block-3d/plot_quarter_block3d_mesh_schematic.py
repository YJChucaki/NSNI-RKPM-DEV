"""Schematic of the nonuniform quarter-block mesh (uniform vs perturbed).

Panel 1: 3-D view of the ideal uniform wireframe (light grey) overlaid with
the perturbed nonuniform wireframe and nodes (black) at a coarse level.
Panel 2: zoomed 2-D slice on the z=0.5 plane showing how interior nodes are
offset from the uniform reference grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from plot_quarter_block3d_3d import (
    grid_indices, load_case, wireframe_segments)


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT/"png"


def uniform_grid(level: int) -> np.ndarray:
    n = 2**(level+1)+1
    coordinates = np.linspace(0.0, 1.0, n)
    grid = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    return np.column_stack([component.ravel() for component in grid])


def plot_schematic(level_3d: int, zoom_limits, zoom_level: int) -> Path:
    figure = plt.figure(figsize=(14.5, 6.2), constrained_layout=True)

    # ---- Panel 1: 3-D uniform vs nonuniform wireframes ----
    nodes_uniform = uniform_grid(level_3d)
    nodes_perturbed, _, _ = load_case("NIRKPM", level_3d)
    axis = figure.add_subplot(1, 2, 1, projection="3d")
    uniform_segments = wireframe_segments(nodes_uniform)
    perturbed_segments = wireframe_segments(nodes_perturbed)
    axis.add_collection3d(Line3DCollection(
        uniform_segments, colors="#b9bfc6", linewidths=0.6, alpha=0.75))
    axis.add_collection3d(Line3DCollection(
        perturbed_segments, colors="#111111", linewidths=1.1, alpha=0.85))
    axis.scatter(nodes_perturbed[:, 0], nodes_perturbed[:, 1],
                 nodes_perturbed[:, 2], s=10, color="#c00000",
                 depthshade=False, label="perturbed nodes")
    axis.plot([], [], [], color="#b9bfc6", linewidth=2,
              label="uniform reference")
    axis.plot([], [], [], color="#111111", linewidth=2,
              label="nonuniform mesh")
    axis.set_box_aspect((1.0, 1.0, 1.0))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_zlim(0, 1)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.set_zlabel("z")
    axis.set_title(f"3-D view (level {level_3d}, h={0.5/2.0**level_3d:g})",
                   fontsize=12)
    axis.view_init(elev=24, azim=-58)
    axis.legend(frameon=False, fontsize=9, loc="upper left")

    # ---- Panel 2: zoomed 2-D slice on z=0.5 ----
    xmin, xmax, ymin, ymax = zoom_limits
    nodes_zoom, _, _ = load_case("NIRKPM", zoom_level)
    tolerance = 0.5*(0.5/2.0**zoom_level)
    mask = np.abs(nodes_zoom[:, 2]-0.5) <= tolerance
    slice_nodes = nodes_zoom[mask]
    h = 0.5/2.0**zoom_level
    axis2 = figure.add_subplot(1, 2, 2)
    # uniform reference grid lines within the zoom window
    x_uniform = np.arange(0.0, 1.0+1e-12, h)
    y_uniform = np.arange(0.0, 1.0+1e-12, h)
    for x in x_uniform:
        axis2.plot([x, x], [ymin, ymax], color="#c7cdd4", linewidth=0.8,
                   zorder=1)
    for y in y_uniform:
        axis2.plot([xmin, xmax], [y, y], color="#c7cdd4", linewidth=0.8,
                   zorder=1)
    axis2.scatter(slice_nodes[:, 0], slice_nodes[:, 1], s=14,
                  color="#111111", zorder=3,
                  label=f"perturbed nodes (z=0.5, level {zoom_level})")
    axis2.set_xlim(xmin, xmax)
    axis2.set_ylim(ymin, ymax)
    axis2.set_aspect("equal")
    axis2.set_xlabel("x")
    axis2.set_ylabel("y")
    axis2.set_title(f"Zoomed slice z=0.5, level {zoom_level} "
                    f"(h={h:g})", fontsize=12)
    axis2.legend(frameon=False, fontsize=9, loc="upper left")

    figure.suptitle("Quarter 3-D block: nonuniform mesh schematic "
                    "(interior nodes perturbed by 0.25 h)", fontsize=14)
    output = IMAGE_DIR/"quarter_block3d_nonuniform_mesh_schematic.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level-3d", type=int, default=2,
                        help="Level for the 3-D wireframe view (default: 2).")
    parser.add_argument("--zoom-level", type=int, default=2,
                        help="Level for the zoomed 2-D slice (default: 2).")
    parser.add_argument("--zoom-x", type=float, nargs=2, default=[0.25, 0.75],
                        help="Zoom window x-range (default: 0.25 0.75).")
    parser.add_argument("--zoom-y", type=float, nargs=2, default=[0.25, 0.75],
                        help="Zoom window y-range (default: 0.25 0.75).")
    arguments = parser.parse_args()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    output = plot_schematic(
        arguments.level_3d,
        (arguments.zoom_x[0], arguments.zoom_x[1],
         arguments.zoom_y[0], arguments.zoom_y[1]),
        arguments.zoom_level)
    print("Wrote", output)


if __name__ == "__main__":
    main()
