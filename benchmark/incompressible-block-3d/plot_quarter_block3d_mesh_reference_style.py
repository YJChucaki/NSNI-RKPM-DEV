"""Nonuniform quarter-block mesh schematic in the reference minimal style.

Two side-by-side panels (levels 0 and 1): a transparent cube wireframe
(12 light-grey edges), black solid nodes of the perturbed mesh and very faint
uniform-reference dots, no axes or legends, centered titles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_quarter_block3d_3d import load_case


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT/"png"
EDGES = [
    ((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 1)),
    ((1, 0, 0), (1, 1, 0)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (1, 1, 0)),
    ((0, 1, 0), (0, 1, 1)), ((0, 0, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1)),
    ((1, 1, 0), (1, 1, 1)), ((1, 0, 1), (1, 1, 1)), ((0, 1, 1), (1, 1, 1)),
]


def uniform_grid(level: int) -> np.ndarray:
    n = 2**(level+1)+1
    coordinates = np.linspace(0.0, 1.0, n)
    grid = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
    return np.column_stack([component.ravel() for component in grid])


def draw_box(axis):
    for start, end in EDGES:
        axis.plot([start[0], end[0]], [start[1], end[1]], [start[2], end[2]],
                  color="#b3b9c0", linewidth=1.0, solid_capstyle="round")


def plot_schematic(levels: tuple[int, ...], output: Path,
                   mesh_type: str = "nonuniform") -> Path:
    figure = plt.figure(figsize=(2.9*len(levels)+0.5, 5.4))
    point_sizes = {0: 30.0, 1: 13.0, 2: 5.0, 3: 2.2}
    for panel, level in enumerate(levels):
        nodes_uniform = uniform_grid(level)
        nodes = (nodes_uniform if mesh_type == "uniform"
                 else load_case("NIRKPM", level)[0])
        axis = figure.add_subplot(1, len(levels), panel+1, projection="3d")
        draw_box(axis)
        if mesh_type == "nonuniform":
            # very faint uniform-reference dots
            axis.scatter(nodes_uniform[:, 0], nodes_uniform[:, 1],
                         nodes_uniform[:, 2], s=point_sizes[level]*0.35,
                         color="#d9dde2", depthshade=False, zorder=1)
        axis.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                     s=point_sizes[level],
                     color="#111111", depthshade=False, zorder=3)
        axis.set_box_aspect((1.0, 1.0, 1.0))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_zlim(0, 1)
        axis.set_axis_off()
        axis.view_init(elev=20, azim=-60)
        cells = 2**(level+1)
        nodes = (cells+1)**3
        axis.set_title(f"level {level}: h={0.5/2.0**level:g}, "
                       f"{cells}^3={nodes} nodes ({mesh_type})", fontsize=11)
    figure.suptitle(f"Quarter 3-D block: {mesh_type} mesh",
                    fontsize=13)
    figure.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1],
                        help="Refinement levels to show (default: 0 1).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output PNG (default: auto-generated name).")
    parser.add_argument("--mesh-type", choices=("uniform", "nonuniform"),
                        default="nonuniform",
                        help="Uniform or nonuniform mesh (default: nonuniform).")
    arguments = parser.parse_args()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    if arguments.out is None:
        arguments.out = IMAGE_DIR/(
            f"quarter_block3d_{arguments.mesh_type}_mesh_reference_style_"
            + "_".join(f"l{level}" for level in arguments.levels) + ".png")
    output = plot_schematic(tuple(arguments.levels), arguments.out,
                            arguments.mesh_type)
    print("Wrote", output)


if __name__ == "__main__":
    main()
