"""Plot the outer contour of a twist benchmark Gmsh node cloud.

The figure shows only the boundary nodes of the mesh together with the
outer box edges, drawn in black without axes or a colour bar.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = CASE_ROOT.parents[1]
SRC_ROOT = REPO_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from preprocessing.readers.gmsh import read_msh


DEFAULT_MESH = (
    # CASE_ROOT / "msh" / "twist_tet4_uniform_5x5x30.msh"
     CASE_ROOT / "msh" / "twist_tet4_uniform_10x10x60.msh"
)

DEFAULT_OUTPUT = (
    # CASE_ROOT / "png" / "twist_tet4_uniform_5x5x30_nodes.png"
    CASE_ROOT / "png" / "twist_tet4_uniform_10x10x60_nodes.png"
)


def plot_mesh(
        mesh_path: Path,
        output: Path,
        *,
        elevation: float = 22.0,
        azimuth: float = -58.0,
        margin_ratio: float = 0.03,
        ) -> Path:
    """Render the mesh boundary nodes and save the resulting PNG."""

    # ------------------------------------------------------------
    # Read mesh
    # ------------------------------------------------------------
    mesh_path = mesh_path.expanduser().resolve()
    mesh = read_msh(mesh_path)

    points = np.asarray(mesh.points, dtype=float)

    if points.shape[1] != 3:
        raise ValueError(
            f"expected a 3D mesh, got shape {points.shape}"
        )

    x, y, z = points.T

    # ------------------------------------------------------------
    # Mesh bounds
    # ------------------------------------------------------------
    bounds_min = points.min(axis=0)
    bounds_max = points.max(axis=0)

    x_min, y_min, z_min = bounds_min
    x_max, y_max, z_max = bounds_max

    span = bounds_max - bounds_min

    tolerance = 1.0e-9 * max(
        float(span.max()),
        1.0,
    )

    # ------------------------------------------------------------
    # Detect boundary nodes
    # ------------------------------------------------------------
    boundary_mask = (
        np.isclose(x, x_min, atol=tolerance)
        | np.isclose(x, x_max, atol=tolerance)
        | np.isclose(y, y_min, atol=tolerance)
        | np.isclose(y, y_max, atol=tolerance)
        | np.isclose(z, z_min, atol=tolerance)
        | np.isclose(z, z_max, atol=tolerance)
    )

    boundary_points = points[boundary_mask]

    # ------------------------------------------------------------
    # Create figure
    # ------------------------------------------------------------
    figure = plt.figure(
        figsize=(7.0, 6.6)
    )

    axis = figure.add_subplot(
        111,
        projection="3d",
    )

    # ------------------------------------------------------------
    # Plot boundary nodes
    # ------------------------------------------------------------
    axis.scatter(
        boundary_points[:, 0],
        boundary_points[:, 1],
        boundary_points[:, 2],
        s=4.0,
        c="black",
        edgecolors="none",
        depthshade=False,
    )

    # ------------------------------------------------------------
    # Define outer box corners
    # ------------------------------------------------------------
    corners = np.array([
        [x_min, y_min, z_min],
        [x_max, y_min, z_min],
        [x_max, y_max, z_min],
        [x_min, y_max, z_min],

        [x_min, y_min, z_max],
        [x_max, y_min, z_max],
        [x_max, y_max, z_max],
        [x_min, y_max, z_max],
    ])

    edges = (
        # bottom
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),

        # top
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),

        # vertical
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    )

    # ------------------------------------------------------------
    # Plot outer edges
    # ------------------------------------------------------------
    for start, end in edges:
        axis.plot(
            corners[[start, end], 0],
            corners[[start, end], 1],
            corners[[start, end], 2],
            color="black",
            linewidth=1.0,
        )

    # ------------------------------------------------------------
    # Add plotting margin
    #
    # Important:
    # Do not let the geometric boundary coincide exactly with the
    # matplotlib 3D clipping boundary. Otherwise the top nodes and
    # outer edges may be cut off in the saved PNG.
    # ------------------------------------------------------------
    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min

    x_margin = margin_ratio * dx
    y_margin = margin_ratio * dy
    z_margin = margin_ratio * dz

    axis.set_xlim(
        x_min - x_margin,
        x_max + x_margin,
    )

    axis.set_ylim(
        y_min - y_margin,
        y_max + y_margin,
    )

    axis.set_zlim(
        z_min - z_margin,
        z_max + z_margin,
    )

    # ------------------------------------------------------------
    # Preserve physical aspect ratio
    # ------------------------------------------------------------
    axis.set_box_aspect((
        dx,
        dy,
        dz,
    ))

    # ------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------
    axis.view_init(
        elev=elevation,
        azim=azimuth,
    )

    # ------------------------------------------------------------
    # Remove axes/background
    # ------------------------------------------------------------
    axis.set_axis_off()
    axis.set_facecolor("none")

    # ------------------------------------------------------------
    # Save figure
    # ------------------------------------------------------------
    output = output.expanduser().resolve()
    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor="white",
    )

    plt.close(figure)

    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--mesh",
        type=Path,
        default=DEFAULT_MESH,
        help="Input Gmsh .msh file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output PNG file.",
    )

    parser.add_argument(
        "--elevation",
        type=float,
        default=22.0,
        help="3D camera elevation angle in degrees.",
    )

    parser.add_argument(
        "--azimuth",
        type=float,
        default=-58.0,
        help="3D camera azimuth angle in degrees.",
    )

    parser.add_argument(
        "--margin",
        type=float,
        default=0.03,
        help=(
            "Relative plotting margin added around the mesh. "
            "Default: 0.03."
        ),
    )

    args = parser.parse_args()

    result = plot_mesh(
        args.mesh,
        args.output,
        elevation=args.elevation,
        azimuth=args.azimuth,
        margin_ratio=args.margin,
    )

    print(result)


if __name__ == "__main__":
    main()