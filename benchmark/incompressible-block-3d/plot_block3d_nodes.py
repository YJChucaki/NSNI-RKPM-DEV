"""Plot the node discretization of the quarter-model incompressible block."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / "results3d" / "incompressible-block"
IMAGE_DIR = ROOT / "png"
LEVELS = (0, 1, 2, 3)
REFERENCE_METHOD = "NSRKPMDEV"


def load_nodes(level):
    case_dir = RESULT_ROOT / (
        f"{REFERENCE_METHOD}3D-incompressible-block-level_{level}-nu0.4999")
    return np.loadtxt(case_dir / "nodes.txt")


def cube_edges():
    """12 edges of the unit cube as (start, end) pairs."""
    corners = np.array([[x, y, z] for z in (0.0, 1.0)
                        for y in (0.0, 1.0) for x in (0.0, 1.0)])
    edges = []
    for i, a in enumerate(corners):
        for b in corners[i+1:]:
            if np.sum(np.abs(a-b)) == 1.0:
                edges.append((a, b))
    return edges


def draw_edges(axis, edges):
    for start, end in edges:
        axis.plot(*zip(start, end), color="#bbbbbb",
                  linewidth=0.8, alpha=0.8)


def main():
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(11.0, 10.0))
    edges = cube_edges()
    marker_sizes = {0: 55, 1: 20, 2: 7, 3: 2.2}

    for index, level in enumerate(LEVELS):
        nodes = load_nodes(level)
        spacing = 0.5 / 2 ** level
        cells = 2 ** (level + 1)
        axis = figure.add_subplot(2, 2, index + 1, projection="3d")
        axis.scatter(
            nodes[:, 0], nodes[:, 1], nodes[:, 2],
            color="black", s=marker_sizes[level],
            depthshade=False, linewidths=0)
        draw_edges(axis, edges)
        axis.view_init(elev=25.0, azim=-60.0)
        axis.set_box_aspect((1.0, 1.0, 1.0))
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_zlim(0.0, 1.0)
        axis.set_axis_off()  # no background grid, panes, ticks or labels
        axis.set_title(
            f"level {level}: h={spacing:g}, {cells}^3={nodes.shape[0]} nodes",
            fontsize=11)
    figure.suptitle(
        "3-D incompressible block (quarter model): node discretization",
        fontsize=14)
    path = IMAGE_DIR / "block3d_node_discretization_levels.png"
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print("Wrote", path)


if __name__ == "__main__":
    main()
