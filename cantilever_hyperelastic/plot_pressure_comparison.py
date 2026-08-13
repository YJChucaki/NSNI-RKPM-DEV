"""Plot NIRKPM/NSRKPM/NSRKPMDEV pressure using one shared color scale."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


ROOT = Path(__file__).resolve().parent/"results"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
SUFFIX = "-NeoHookean-cantilever-uniform-h1-nu0.3-P1000-bc_direct"


def main():
    datasets = []
    for method in METHODS:
        folder = ROOT/(method+SUFFIX)
        nodes = np.loadtxt(folder/"nodes.txt")
        displacement = np.loadtxt(folder/"disp.txt")
        pressure = np.loadtxt(folder/"pressure.txt")
        datasets.append((method, nodes, displacement, pressure))
    limit = max(float(np.max(np.abs(item[3]))) for item in datasets)
    levels = np.linspace(-limit, limit, 41)
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    contour = None
    for axis, (method, nodes, displacement, pressure) in zip(axes, datasets):
        deformed = nodes+displacement
        triangulation = mtri.Triangulation(deformed[:, 0], deformed[:, 1])
        contour = axis.tricontourf(
            triangulation, pressure, levels=levels, cmap="coolwarm", extend="both")
        axis.triplot(triangulation, color="0.65", linewidth=0.2, alpha=0.3)
        axis.set_aspect("equal")
        axis.set_xlabel("X")
        axis.set_ylabel("Y")
        axis.set_title(
            f"{method}: Cauchy pressure p=-tr(sigma)/3, "
            f"min={pressure.min():.3e}, max={pressure.max():.3e}")
    figure.colorbar(contour, ax=axes, pad=0.015, label="pressure")
    output = ROOT/"pressure_comparison_nu0.3_P1000_direct.png"
    figure.savefig(output, dpi=250)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
