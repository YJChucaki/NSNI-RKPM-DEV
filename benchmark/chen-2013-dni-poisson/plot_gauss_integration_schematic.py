"""Illustrate the nodal domain and actual high-order reference integration cell."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from numpy.polynomial.legendre import leggauss


SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gauss-order", type=int, default=10)
    parser.add_argument(
        "--output", type=Path,
        default=(SCRIPT_DIR / "png_stiffness_operator_accuracy_square"
                 / "high_order_gauss_integration_schematic.png"))
    args = parser.parse_args()
    if args.gauss_order < 1:
        raise ValueError("gauss order must be positive")

    figure, (overview, zoom) = plt.subplots(1, 2, figsize=(12.0, 5.6))

    # Overview: distinguish the midpoint/Voronoi nodal domain from the
    # adjacent-node background cell actually used by the reference assembly.
    coordinates = np.arange(5, dtype=float)
    x, y = np.meshgrid(coordinates, coordinates, indexing="xy")
    for coordinate in coordinates:
        overview.plot([0, 4], [coordinate, coordinate], color="0.78", lw=0.8)
        overview.plot([coordinate, coordinate], [0, 4], color="0.78", lw=0.8)
    overview.add_patch(Rectangle(
        (1.5, 1.5), 1.0, 1.0, facecolor="tab:blue", alpha=0.12,
        edgecolor="tab:blue", linewidth=2.0, linestyle="--", zorder=1))
    overview.add_patch(Rectangle(
        (2.0, 2.0), 1.0, 1.0, facecolor="tab:orange", alpha=0.18,
        edgecolor="tab:orange", linewidth=2.5, zorder=2))
    overview.scatter(x.ravel(), y.ravel(), s=36, color="black", zorder=4)
    overview.scatter([2.0], [2.0], s=120, facecolor="white",
                     edgecolor="tab:blue", linewidth=2.2, zorder=5)
    overview.text(2.0, 1.36, r"Nodal domain $\Omega_I$", color="tab:blue",
                  ha="center", va="top", fontsize=11)
    overview.text(2.5, 3.12, r"Selected background cell $\Omega_e$",
                  color="tab:orange", ha="center", va="bottom", fontsize=11)
    overview.set_title("Grid-level distinction")
    overview.set_xlim(-0.25, 4.25)
    overview.set_ylim(-0.25, 4.45)
    overview.set_aspect("equal", adjustable="box")
    overview.axis("off")

    # Zoom: tensor-product Gauss-Legendre points in the selected background
    # cell. Marker area reflects the tensor-product quadrature weight.
    abscissae, weights = leggauss(args.gauss_order)
    points = 0.5*(abscissae+1.0)
    physical_weights = 0.25*np.outer(weights, weights)
    gx, gy = np.meshgrid(points, points, indexing="xy")
    marker_size = 16.0+115.0*physical_weights.ravel()/np.max(physical_weights)
    zoom.add_patch(Rectangle(
        (0.0, 0.0), 1.0, 1.0, facecolor="none",
        edgecolor="black", linewidth=1.8, zorder=1))
    zoom.scatter(
        gx.ravel(), gy.ravel(), s=marker_size,
        facecolor="tab:red", edgecolor="white", linewidth=0.45, zorder=2)
    zoom.scatter(
        [0, 1, 1, 0], [0, 0, 1, 1], s=70,
        color="black", zorder=3)
    zoom.text(
        0.5, -0.10,
        rf"{args.gauss_order}$\times${args.gauss_order} Gauss points: "
        r"$K_e^{ref}=\sum_g w_g\,B_g^T B_g\,|J|$",
        ha="center", va="top", fontsize=11)
    zoom.set_title("Actual high-order reference integration")
    zoom.set_xlim(-0.12, 1.12)
    zoom.set_ylim(-0.19, 1.12)
    zoom.set_aspect("equal", adjustable="box")
    zoom.axis("off")

    legend_handles = (
        Line2D([], [], marker="o", linestyle="none", color="black",
               markersize=6, label="RK node"),
        Patch(facecolor="tab:blue", alpha=0.18, edgecolor="tab:blue",
              linestyle="--", label="Midpoint/Voronoi nodal domain"),
        Patch(facecolor="tab:orange", alpha=0.22, edgecolor="tab:orange",
              label="Background integration cell"),
        Line2D([], [], marker="o", linestyle="none", color="tab:red",
               markersize=6, label="Gauss point"),
    )
    figure.legend(
        handles=legend_handles, loc="lower center", ncol=4,
        bbox_to_anchor=(0.5, 0.01), frameon=False, fontsize=9)
    figure.suptitle(
        "High-order Gauss reference integration for the RKPM stiffness matrix",
        fontsize=15)
    figure.tight_layout(rect=(0.0, 0.07, 1.0, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=240, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
