"""Plot NIRKPM/NSRKPM/NSRKPMDEV displacement magnitude on one scale."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


ROOT = Path(__file__).resolve().parent/"results"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poisson-ratio", type=float, default=0.3)
    parser.add_argument("--load", type=float, default=1000.0)
    arguments = parser.parse_args()
    nu_label = f"{arguments.poisson_ratio:g}"
    load_label = f"{arguments.load:g}"
    suffix = (
        f"-NeoHookean-cantilever-uniform-h1-nu{nu_label}"
        f"-P{load_label}-bc_direct")
    datasets = []
    for method in METHODS:
        folder = ROOT/(method+suffix)
        nodes = np.loadtxt(folder/"nodes.txt")
        displacement = np.loadtxt(folder/"disp.txt")
        magnitude = np.linalg.norm(displacement, axis=1)
        datasets.append((method, nodes, displacement, magnitude))

    upper = max(float(np.max(item[3])) for item in datasets)
    levels = np.linspace(0.0, upper, 41)
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    contour = None
    for axis, (method, nodes, displacement, magnitude) in zip(axes, datasets):
        deformed = nodes+displacement
        triangulation = mtri.Triangulation(deformed[:, 0], deformed[:, 1])
        contour = axis.tricontourf(
            triangulation, magnitude, levels=levels, cmap="viridis", extend="max")
        axis.triplot(triangulation, color="0.65", linewidth=0.2, alpha=0.3)
        axis.plot(nodes[:, 0], nodes[:, 1], color="0.25", linewidth=0.35,
                  alpha=0.35, label="undeformed")
        axis.set_aspect("equal")
        axis.set_xlabel("X")
        axis.set_ylabel("Y")
        axis.set_title(
            f"{method}: displacement magnitude |u|, "
            f"max={magnitude.max():.6e} (deformation scale=1)")
    figure.colorbar(contour, ax=axes, pad=0.015, label="displacement magnitude |u|")
    output = ROOT/(
        f"displacement_magnitude_comparison_nu{nu_label}"
        f"_P{load_label}_direct.png")
    figure.savefig(output, dpi=250)
    plt.close(figure)
    print(output)
    for method, _, displacement, magnitude in datasets:
        print(
            f"{method}: max|u|={magnitude.max():.12e}, "
            f"ux=[{displacement[:, 0].min():.12e}, {displacement[:, 0].max():.12e}], "
            f"uy=[{displacement[:, 1].min():.12e}, {displacement[:, 1].max():.12e}]")


if __name__ == "__main__":
    main()
