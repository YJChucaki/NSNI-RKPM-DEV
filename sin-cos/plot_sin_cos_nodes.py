"""Plot the node discretization of the sin-cos manufactured case (2-D).

Reads the ``NIRKPM-nonuniform-mesh_<level>-linear_ghost_False`` result
folders and draws:

* ``sin_cos_node_discretization_levels.png``: the square body node
  distribution at refinement levels 0-3;
* ``sin_cos_node_discretization_zoom.png``: a zoomed patch at the finest
  level showing the nodal Voronoi cells (the integration cells used by the
  solver).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "png"
LEVELS = (0, 1, 2, 3)
BASE_SPACING = 0.2


def load_nodes(mesh_type: str, level: int) -> np.ndarray:
    case_dir = ROOT / (
        f"NIRKPM-{mesh_type}-mesh_{level}-linear_ghost_False")
    return np.loadtxt(case_dir / "nodes.txt")


def plot_levels(mesh_type: str, output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 9.0),
                                constrained_layout=True)
    marker_sizes = {0: 55.0, 1: 22.0, 2: 8.0, 3: 3.0}
    for index, level in enumerate(LEVELS):
        nodes = load_nodes(mesh_type, level)
        spacing = BASE_SPACING/2.0**level
        nx = len(np.unique(np.round(nodes[:, 0], 9)))
        ny = len(np.unique(np.round(nodes[:, 1], 9)))
        axis = axes.flat[index]
        axis.scatter(nodes[:, 0], nodes[:, 1], s=marker_sizes[level],
                     color="black", linewidths=0)
        axis.plot([-1.0, 1.0, 1.0, -1.0, -1.0],
                  [-1.0, -1.0, 1.0, 1.0, -1.0],
                  color="#bbbbbb", linewidth=1.0)
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_title(
            f"level {level}: h={spacing:g}, {nx}x{ny} nodes "
            f"({len(nodes)} physical)", fontsize=10)
    figure.suptitle(f"sin-cos case: {mesh_type} node discretization",
                    fontsize=12)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print("Wrote", output)


def plot_zoom(mesh_type: str, level: int, output: Path,
              xmin: float, xmax: float, ymin: float, ymax: float) -> None:
    nodes = load_nodes(mesh_type, level)
    spacing = BASE_SPACING/2.0**level
    vor = Voronoi(nodes)
    figure, axis = plt.subplots(figsize=(7.5, 7.2))
    for point_index, region_index in enumerate(vor.point_region):
        region = vor.regions[region_index]
        if len(region) == 0 or -1 in region:
            continue
        if (xmin <= nodes[point_index, 0] <= xmax
                and ymin <= nodes[point_index, 1] <= ymax):
            axis.add_patch(matplotlib.patches.Polygon(
                vor.vertices[region], closed=True, facecolor="none",
                edgecolor="#9aa7b0", linewidth=0.5))
    axis.scatter(nodes[:, 0], nodes[:, 1], s=3.0, color="black",
                 linewidths=0, zorder=3)
    axis.set_xlim(xmin, xmax)
    axis.set_ylim(ymin, ymax)
    axis.set_aspect("equal")
    axis.set_title(
        f"{mesh_type} mesh, level {level} (h={spacing:g}): "
        "Voronoi integration cells", fontsize=11)
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print("Wrote", output)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot sin-cos node discretizations.")
    parser.add_argument("--mesh-type", choices=["uniform", "nonuniform"],
                        default="nonuniform",
                        help="Mesh type (default: nonuniform).")
    parser.add_argument("--zoom-level", type=int, default=3,
                        help="Finest level used for the zoomed figure "
                             "(default: 3).")
    parser.add_argument("--zoom-x", type=float, nargs=2, default=[0.0, 0.2],
                        help="Zoom patch x-range (default: 0 0.2).")
    parser.add_argument("--zoom-y", type=float, nargs=2, default=[0.0, 0.2],
                        help="Zoom patch y-range (default: 0 0.2).")
    return parser


def main() -> None:
    arguments = build_argument_parser().parse_args()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    mesh_type = arguments.mesh_type
    plot_levels(
        mesh_type,
        IMAGE_DIR/f"sin_cos_node_discretization_{mesh_type}_levels.png")
    plot_zoom(
        mesh_type, arguments.zoom_level,
        IMAGE_DIR/f"sin_cos_node_discretization_{mesh_type}_zoom.png",
        arguments.zoom_x[0], arguments.zoom_x[1],
        arguments.zoom_y[0], arguments.zoom_y[1])


if __name__ == "__main__":
    main()
