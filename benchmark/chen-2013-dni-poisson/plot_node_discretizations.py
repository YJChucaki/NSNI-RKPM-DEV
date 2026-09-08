"""Plot the four nested nodal discretizations used by the Chen benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chen_2013_dni_poisson import nested_perturbed_grid


SCRIPT_DIR = Path(__file__).resolve().parent
GRID_SIZES = (6, 11, 21, 41)


def uniform_nodes(grid_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return nodal coordinates and the physical-boundary mask."""
    coordinates = np.linspace(-1.0, 1.0, grid_size)
    x, y = np.meshgrid(coordinates, coordinates, indexing="xy")
    nodes = np.column_stack((x.ravel(), y.ravel()))
    boundary = (
        np.isclose(np.abs(nodes[:, 0]), 1.0)
        | np.isclose(np.abs(nodes[:, 1]), 1.0))
    return nodes, boundary


def nonuniform_nodes(
        grid_size: int, beta: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    grid = nested_perturbed_grid(grid_size, beta, seed)
    nodes = np.column_stack((grid[0].ravel(), grid[1].ravel()))
    boundary = (
        np.isclose(np.abs(nodes[:, 0]), 1.0)
        | np.isclose(np.abs(nodes[:, 1]), 1.0))
    return nodes, boundary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=(SCRIPT_DIR / "png_four_methods_chen2013_nonuniform"
                 / "four_nested_nonuniform_node_discretizations.png"))
    parser.add_argument("--mesh-type", choices=("uniform", "nonuniform"),
                        default="nonuniform")
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    figure, axes = plt.subplots(2, 2, figsize=(9.0, 8.6), sharex=True, sharey=True)
    for axis, grid_size in zip(axes.ravel(), GRID_SIZES):
        if args.mesh_type == "nonuniform":
            nodes, _boundary = nonuniform_nodes(
                grid_size, args.beta, args.seed)
        else:
            nodes, _boundary = uniform_nodes(grid_size)
        h = 2.0/(grid_size-1)
        node_size = max(4.0, 30.0*(6.0/grid_size)**0.75)
        axis.scatter(
            nodes[:, 0], nodes[:, 1], s=node_size,
            color="black", marker="o", linewidths=0, zorder=2)
        axis.plot(
            [-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1],
            color="black", linewidth=1.0, zorder=1)
        axis.set_title(
            rf"${grid_size}\times{grid_size}$ nodes: "
            rf"$N={grid_size**2}$, $h={h:g}$")
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(-1.08, 1.08)
        axis.set_ylim(-1.08, 1.08)
        axis.axis("off")
    figure.suptitle(
        (rf"Chen–Hillman–Rüter 2013: nested nonuniform nodes "
         rf"($\beta={args.beta:g}$, seed={args.seed})"
         if args.mesh_type == "nonuniform"
         else "Chen–Hillman–Rüter 2013: uniform nodal discretizations"),
        fontsize=15)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=240, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
