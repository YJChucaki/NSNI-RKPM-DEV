"""Plot the four node discretizations of the updated-Lagrangian Cook membrane.

Draws only the physical outer contour of the Cook membrane
(A(0,0), B(48,44), C(48,60), D(0,44)) and the coefficient nodes of the
4x4, 8x8, 12x12 and 16x16 structured discretizations used by the
direct-method convergence runs.  Writes
``cook_membrane_updated_lagrangian/png/cook_membrane_node_discretization.png``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "png"
RESOLUTIONS = ((4, 4), (8, 8), (12, 12), (16, 16))
CONTOUR = np.array([
    [0.0, 0.0],   # A
    [48.0, 44.0],  # B
    [48.0, 60.0],  # C
    [0.0, 44.0],   # D
    [0.0, 0.0],    # close
])
MARKER_SIZES = {4: 60.0, 8: 24.0, 12: 11.0, 16: 6.0}


def map_reference_coordinates(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Map the unit square to A(0,0), B(48,44), C(48,60), D(0,44)."""
    return np.column_stack((48.0*xi, 44.0*xi+44.0*eta-28.0*xi*eta))


def nodes_for(nx: int, ny: int) -> np.ndarray:
    xi, eta = np.meshgrid(
        np.linspace(0.0, 1.0, nx+1),
        np.linspace(0.0, 1.0, ny+1), indexing="ij")
    return map_reference_coordinates(xi.ravel(), eta.ravel())


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        2, 2, figsize=(9.0, 8.6), constrained_layout=True)
    for axis, (nx, ny) in zip(axes.flat, RESOLUTIONS):
        nodes = nodes_for(nx, ny)
        axis.plot(CONTOUR[:, 0], CONTOUR[:, 1],
                  color="#bbbbbb", linewidth=1.2, zorder=1)
        axis.scatter(nodes[:, 0], nodes[:, 1],
                     s=MARKER_SIZES[nx], color="black",
                     linewidths=0, zorder=2)
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_title(
            f"{nx}x{ny} mesh, {(nx+1)*(ny+1)} nodes", fontsize=11)
    figure.suptitle(
        "Updated-Lagrangian Cook membrane node discretizations",
        fontsize=13)
    output = IMAGE_DIR/"cook_membrane_node_discretization.png"
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print("Wrote", output)


if __name__ == "__main__":
    main()
