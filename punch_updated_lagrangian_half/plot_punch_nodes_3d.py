"""Plot the 3-D node discretizations of the punch half model.

Draws, for levels 4, 8, 12 and 16, the outer contour of the x>=0 half block
(x in [0,1], y in [-1,1], z in [-0.5,0.5] mm) and the coefficient nodes of
the structured grid used by the updated-Lagrangian solver
(``PunchHalfUpdatedGeometry``): level L -> (L/2+1) x (L+1) x (L/2+1)
nodes.  Writes ``png/punch_half_node_discretization_3d.png``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "png"
LEVELS = (4, 8, 12, 16)
DOMAIN_LOWER = np.array([0.0, -1.0, -0.5])
DOMAIN_UPPER = np.array([1.0, 1.0, 0.5])
MARKER_SIZES = {4: 60.0, 8: 20.0, 12: 8.0, 16: 4.0}


def grid_nodes(level: int) -> np.ndarray:
    """Structured half-model grid, identical to the solver's ``create_grid``."""
    half = level//2
    x = np.linspace(0.0, 1.0, half+1)
    y = np.linspace(-1.0, 1.0, level+1)
    z = np.linspace(-0.5, 0.5, half+1)
    grid = np.meshgrid(x, y, z, indexing="ij")
    return np.column_stack([item.ravel() for item in grid])


def box_edges(lower: np.ndarray, upper: np.ndarray):
    """12 edges of the axis-aligned box as (start, end) pairs."""
    corners = np.array([[x, y, z]
                        for z in (lower[2], upper[2])
                        for y in (lower[1], upper[1])
                        for x in (lower[0], upper[0])])
    edges = []
    for i, start in enumerate(corners):
        for end in corners[i+1:]:
            if np.sum(np.abs(start-end)) > 1.0e-12 and (
                    np.count_nonzero(np.abs(start-end) > 1.0e-12) == 1):
                edges.append((start, end))
    return edges


def draw_edges(axis, edges) -> None:
    for start, end in edges:
        axis.plot(*zip(start, end), color="#bbbbbb",
                  linewidth=1.0, alpha=0.9, zorder=1)


def verify_saved_nodes(level: int, nodes: np.ndarray) -> str:
    """Best-effort check against a saved result folder's nodes_mm.txt."""
    import glob
    candidates = sorted(ROOT.glob(
        f"results*/*-half-level{level}-*-p80MPa-penalty/nodes_mm.txt"))
    for path in candidates:
        saved = np.loadtxt(path)
        if saved.shape == nodes.shape and np.allclose(saved, nodes, atol=1.0e-12):
            return f"matches {path.parent.name}"
    return "no matching saved nodes_mm.txt found"


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    edges = box_edges(DOMAIN_LOWER, DOMAIN_UPPER)
    figure = plt.figure(figsize=(14.0, 11.0))
    for index, level in enumerate(LEVELS):
        nodes = grid_nodes(level)
        spacing = 2.0/level
        nx = level//2+1
        ny = level+1
        nz = level//2+1
        axis = figure.add_subplot(2, 2, index+1, projection="3d")
        axis.scatter(
            nodes[:, 0], nodes[:, 1], nodes[:, 2],
            color="black", s=MARKER_SIZES[level],
            depthshade=False, linewidths=0, zorder=3)
        draw_edges(axis, edges)
        axis.view_init(elev=22.0, azim=-60.0)
        axis.set_box_aspect(tuple(DOMAIN_UPPER-DOMAIN_LOWER))
        axis.set_xlim(DOMAIN_LOWER[0], DOMAIN_UPPER[0])
        axis.set_ylim(DOMAIN_LOWER[1], DOMAIN_UPPER[1])
        axis.set_zlim(DOMAIN_LOWER[2], DOMAIN_UPPER[2])
        axis.set_axis_off()
        axis.set_title(
            f"level {level}: h={spacing:g} mm, "
            f"{nx}x{ny}x{nz} = {nodes.shape[0]} nodes",
            fontsize=11)
        print(f"level {level}: {nodes.shape[0]} nodes "
              f"({verify_saved_nodes(level, nodes)})")
    figure.suptitle(
        "punch half model: 3-D node discretizations",
        fontsize=14)
    output = IMAGE_DIR/"punch_half_node_discretization_3d.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print("Wrote", output)


if __name__ == "__main__":
    main()
