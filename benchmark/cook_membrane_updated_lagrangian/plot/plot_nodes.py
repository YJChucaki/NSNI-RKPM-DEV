"""Plot mapped Cook membrane node discretizations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
CONTOUR = np.array(((0.0, 0.0), (48.0, 44.0), (48.0, 60.0),
                    (0.0, 44.0), (0.0, 0.0)))


def map_reference_coordinates(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    return np.column_stack((48.0*xi, 44.0*xi+44.0*eta-28.0*xi*eta))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", default="4,8,12,16")
    parser.add_argument("--output", type=Path,
                        default=CASE_ROOT/"plot"/"node_discretizations.png")
    args = parser.parse_args()
    levels = tuple(int(value) for value in args.levels.split(","))
    figure, axes = plt.subplots(2, 2, figsize=(9, 8.6), constrained_layout=True)
    for axis, level in zip(axes.flat, levels):
        xi, eta = np.meshgrid(
            np.linspace(0.0, 1.0, level+1),
            np.linspace(0.0, 1.0, level+1), indexing="ij")
        nodes = map_reference_coordinates(xi.ravel(), eta.ravel())
        axis.plot(*CONTOUR.T, color="0.7", linewidth=1.2)
        axis.scatter(*nodes.T, s=max(6.0, 180.0/level), color="black")
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(f"level {level}: {(level+1)**2} nodes")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.suptitle("Cook membrane node discretizations")
    figure.savefig(args.output, dpi=220)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
