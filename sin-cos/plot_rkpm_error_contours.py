"""Plot pointwise displacement-error clouds for the three RKPM methods."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


METHODS = (
    ("NIRKPM", "NIRKPM", "black"),
    ("NSRKPM", "NSRKPM", "#2563eb"),
    ("NSRKPMDEV", "NSRKPMDEV", "#dc2626"),
)


def load_error(root: Path, method: str, level: int, nu: str):
    folder = root/f"{method}-uniform-mesh_{level}-linear_ghost_False_nu{nu}"
    nodes = np.loadtxt(folder/"nodes.txt")
    displacement = np.loadtxt(folder/"disp.txt")
    exact = np.loadtxt(folder/"exact.txt")
    error_vector = displacement-exact
    error_magnitude = np.linalg.norm(error_vector, axis=1)
    return nodes, error_vector, error_magnitude


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--nu", default="0.3")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    datasets = []
    maximum = 0.0
    for method, label, color in METHODS:
        nodes, error_vector, error_magnitude = load_error(
            args.root.resolve(), method, args.level, args.nu)
        datasets.append((method, label, color, nodes, error_vector, error_magnitude))
        maximum = max(maximum, float(np.max(error_magnitude)))

    levels = np.linspace(0.0, maximum, 41)
    figure, axes = plt.subplots(
        1, 3, figsize=(15.5, 5.1), sharex=True, sharey=True)
    contour = None
    for axis, (method, label, color, nodes, error_vector, error) in zip(axes, datasets):
        triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1])
        contour = axis.tricontourf(
            triangulation, error, levels=levels, cmap="viridis", extend="max")
        maximum_index = int(np.argmax(error))
        maximum_point = nodes[maximum_index]
        maximum_error = float(error[maximum_index])
        axis.plot(
            maximum_point[0], maximum_point[1], marker="*", markersize=14,
            markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.8)
        axis.text(
            0.5, 0.035,
            f"max={maximum_error:.3e} at "
            f"({maximum_point[0]:.3f}, {maximum_point[1]:.3f})",
            transform=axis.transAxes, ha="center", va="bottom",
            fontsize=9, color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=color, alpha=0.88,
                      edgecolor="white", linewidth=0.7))
        axis.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], "w-", linewidth=0.8)
        axis.set_title(label, color=color, fontsize=13)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("x")
        axis.grid(False)
        boundary = np.isclose(np.abs(nodes), 1.0).any(axis=1)
        print(
            f"{method}: max={maximum_error:.9e} at "
            f"({maximum_point[0]:.6f}, {maximum_point[1]:.6f}); "
            f"boundary_max={np.max(error[boundary]):.9e}; "
            f"interior_max={np.max(error[~boundary]):.9e}")
    axes[0].set_ylabel("y")
    colorbar_axis = figure.add_axes([0.925, 0.18, 0.015, 0.64])
    colorbar = figure.colorbar(contour, cax=colorbar_axis)
    colorbar.set_label(r"Pointwise displacement error $\|\mathbf{u}^h-\mathbf{u}\|_2$")
    figure.suptitle(
        rf"Sin-cos displacement-error distribution, level {args.level} "
        rf"(direct boundary, no ghost, $\nu={args.nu}$, $\delta=1.8h$)",
        fontsize=14)
    figure.subplots_adjust(
        left=0.055, right=0.90, bottom=0.11, top=0.84, wspace=0.13)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300)
    plt.close(figure)
    print(f"Saved figure: {args.output.resolve()}")


if __name__ == "__main__":
    main()
