"""Plot displacement and hydrostatic-pressure contours for the three RKPM methods.

Reads the result folders of ``NIRKPM``, ``NSRKPM`` and ``NSRKPMDEV`` (produced
by ``nsni_pd_run.py`` or the verification runs) and draws two figures:

* ``rkpm_disp_contours.png``: u_x and u_y contours for the three methods with a
  common color scale per component;
* ``rkpm_pressure_contours.png``: hydrostatic pressure
  ``p = -(s_xx+s_yy+s_zz)/3`` (plane strain, ``s_zz = nu*(s_xx+s_yy)``, tension
  positive) for the three methods with a common color scale.

With ``--cell-constant`` an additional figure ``rkpm_pressure_cell_constant.png``
is written: the pressure of every nodal integration cell (Voronoi cell clipped
to the physical body, as used in the DNI/NSNI assembly) is drawn as a
piecewise-constant patch, matching the discrete interpretation of nodal
integration.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.colors
import matplotlib.patches
import matplotlib.path
import matplotlib.transforms
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi, cKDTree

matplotlib.use("Agg")


METHODS = [
    ("NIRKPM", "NIRKPM (no stabilization)"),
    ("NSRKPM", "NSRKPM (full stabilization)"),
    ("NSRKPMDEV", "NSRKPMDEV (deviatoric-only)"),
]


def parse_bool(value: str) -> bool:
    """Convert a command-line true/false string to bool."""
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def load_method_data(
    root: Path,
    prefix: str,
    level: int,
    mesh_type: str,
    basis_order: str,
    ghost_layer: bool,
    nu_suffix: str,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> dict[str, np.ndarray]:
    """Load nodes/displacements/pressure/stress of one method at one level."""
    folder = root / (
        f"{prefix}-{mesh_type}-mesh_{level}-{basis_order}_ghost_{ghost_layer}"
        f"{nu_suffix}")
    if not folder.is_dir():
        raise FileNotFoundError(f"Result folder not found: {folder}")
    nodes = np.loadtxt(folder / "nodes.txt")
    disp = np.loadtxt(folder / "disp.txt")
    pressure = np.loadtxt(folder / "pressure.txt")
    stress = np.loadtxt(folder / "stress.txt")
    tolerance = 1e-9
    mask = (
        (nodes[:, 0] >= xmin-tolerance) & (nodes[:, 0] <= xmax+tolerance)
        & (nodes[:, 1] >= ymin-tolerance) & (nodes[:, 1] <= ymax+tolerance))
    return {
        "nodes": nodes[mask],
        "u_x": disp[mask, 0],
        "u_y": disp[mask, 1],
        "pressure": pressure[mask],
        "stress": stress[mask],
        "nodes_all": nodes,
        "pressure_all": pressure,
    }


def clipped_voronoi_cells(
    nodes_all: np.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return physical-domain Voronoi cells clipped to the square body.

    Reproduces the integration cells used by the solver: Voronoi cells of all
    nodes (including ghost layers) are built and the cells of the physical
    nodes are clipped to ``[-extent, extent]^2``.  Unbounded cells fall back to
    a small square around the particle (as in ``compute_nodal_integration_cells``).
    """
    tolerance = 1e-9
    mask = (
        (nodes_all[:, 0] >= xmin-tolerance) & (nodes_all[:, 0] <= xmax+tolerance)
        & (nodes_all[:, 1] >= ymin-tolerance) & (nodes_all[:, 1] <= ymax+tolerance))
    physical_nodes = nodes_all[mask]
    spacing, _ = cKDTree(physical_nodes).query(physical_nodes, 2)
    local_spacing = np.where(np.isfinite(spacing[:, 1]), spacing[:, 1], extent)

    voronoi = Voronoi(nodes_all)
    bbox = matplotlib.transforms.Bbox(
        [[xmin, ymin], [xmax, ymax]])
    polygons: list[np.ndarray] = []
    for index, node in enumerate(np.where(mask)[0]):
        region = voronoi.regions[voronoi.point_region[node]]
        if len(region) > 0 and -1 not in region:
            path = matplotlib.path.Path(voronoi.vertices[region])
        else:
            half = local_spacing[index]/2.0
            xa = max(xmin, node[0]-half)
            xb = min(xmax, node[0]+half)
            ya = max(ymin, node[1]-half)
            yb = min(ymax, node[1]+half)
            path = matplotlib.path.Path(
                np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]]))
        clipped = path.clip_to_bbox(bbox)
        vertices = clipped.vertices[np.isfinite(clipped.vertices).all(axis=1)]
        if vertices.shape[0] < 3:
            raise ValueError(f"Invalid clipped integration cell at node {node}.")
        polygons.append(vertices)
    return polygons, mask


def plot_displacement_contours(
    datasets: list[dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot u_x and u_y contours for the three methods with shared scales."""
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 9.0), sharex=True, sharey=True)
    rows = [("u_x", r"Displacement $u_x$"), ("u_y", r"Displacement $u_y$")]
    for row, (key, row_label) in enumerate(rows):
        values = [dataset[key] for dataset in datasets]
        # Use the exact manufactured-solution range so that spurious
        # outliers in the numerical fields do not stretch the color scale.
        x = datasets[0]["nodes"][:, 0]
        y = datasets[0]["nodes"][:, 1]
        if key == "u_x":
            exact_values = np.sin(np.pi*x/2.0)*np.cos(np.pi*y/2.0)
        else:
            exact_values = np.cos(np.pi*x/2.0)*np.sin(np.pi*y/2.0)
        vmin = float(exact_values.min())
        vmax = float(exact_values.max())
        levels = np.linspace(vmin, vmax, 41)
        for column, (prefix, label) in enumerate(METHODS):
            ax = axes[row, column]
            dataset = datasets[column]
            contour = ax.tricontourf(
                dataset["nodes"][:, 0], dataset["nodes"][:, 1],
                dataset[key], levels=levels, cmap="jet")
            ax.set_aspect("equal", "box")
            if row == 0:
                ax.set_title(label, fontsize=13)
            if column == 0:
                ax.set_ylabel(row_label, fontsize=12)
            ax.tick_params(labelsize=9)
            colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
            colorbar.ax.tick_params(labelsize=8)
    fig.suptitle("Displacement contours (level %d)" % args.level, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pressure_contours(
    datasets: list[dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot hydrostatic pressure contours for the three methods with a shared scale."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharex=True, sharey=True)
    values = [dataset["pressure"] for dataset in datasets]
    if args.pressure_limit is not None:
        vmin, vmax = -args.pressure_limit, args.pressure_limit
    else:
        vmin = min(float(value.min()) for value in values)
        vmax = max(float(value.max()) for value in values)
    levels = np.linspace(vmin, vmax, 41)
    for column, (prefix, label) in enumerate(METHODS):
        ax = axes[column]
        dataset = datasets[column]
        contour = ax.tricontourf(
            dataset["nodes"][:, 0], dataset["nodes"][:, 1],
            dataset["pressure"], levels=levels, cmap="jet")
        ax.set_title(label, fontsize=13)
        ax.set_aspect("equal", "box")
        ax.tick_params(labelsize=9)
        colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
        colorbar.ax.tick_params(labelsize=8)
        colorbar.set_label("Hydrostatic pressure $p$", fontsize=10)
    fig.suptitle("Hydrostatic pressure contours (level %d)" % args.level, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pressure_cells(
    datasets: list[dict[str, np.ndarray]],
    output_path: Path,
) -> None:
    """Plot piecewise-constant pressure over the nodal integration cells."""
    values = [dataset["pressure"] for dataset in datasets]
    vmin = min(float(value.min()) for value in values)
    vmax = max(float(value.max()) for value in values)
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    colormap = plt.get_cmap("jet")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    for column, (prefix, label) in enumerate(METHODS):
        ax = axes[column]
        dataset = datasets[column]
        polygons, _ = clipped_voronoi_cells(
            dataset["nodes_all"], args.xmin, args.xmax, args.ymin, args.ymax)
        for polygon, value in zip(polygons, dataset["pressure"]):
            ax.add_patch(matplotlib.patches.Polygon(
                polygon, closed=True,
                facecolor=colormap(norm(float(value))), edgecolor="none"))
        ax.set_xlim(args.xmin, args.xmax)
        ax.set_ylim(args.ymin, args.ymax)
        ax.set_aspect("equal", "box")
        ax.set_title(label, fontsize=13)
        ax.tick_params(labelsize=9)
        colorbar = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap=colormap),
            ax=ax, fraction=0.046, pad=0.04)
        colorbar.ax.tick_params(labelsize=8)
        colorbar.set_label("Hydrostatic pressure $p$ (per cell)", fontsize=10)
    fig.suptitle(
        "Piecewise-constant hydrostatic pressure over integration cells "
        "(level %d)" % args.level, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot displacement and hydrostatic-pressure contours for "
                    "NIRKPM, NSRKPM and NSRKPMDEV."
    )
    parser.add_argument("--level", type=int, default=2,
                        help="Refinement level of the result folders (default: 2).")
    parser.add_argument("--mesh-type", default="uniform",
                        help="Mesh name used in result folders (default: uniform).")
    parser.add_argument("--basis-order", default="linear",
                        help="Basis name used in result folders (default: linear).")
    parser.add_argument("--ghost-layer", type=parse_bool, default=True,
                        help="Ghost-layer setting used in folder names (default: true).")
    parser.add_argument("--xmin", type=float, default=-1.0,
                        help="Left bound of the physical domain (default: -1.0).")
    parser.add_argument("--xmax", type=float, default=1.0,
                        help="Right bound of the physical domain (default: 1.0).")
    parser.add_argument("--ymin", type=float, default=-1.0,
                        help="Bottom bound of the physical domain (default: -1.0).")
    parser.add_argument("--ymax", type=float, default=1.0,
                        help="Top bound of the physical domain (default: 1.0).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory for the output PNGs (default: <script_dir>/png).")
    parser.add_argument("--prefix", default="rkpm",
                        help="Output filename prefix (default: rkpm).")
    parser.add_argument("--nu", default=None,
                        help="Optional Poisson-ratio suffix of the result "
                             "folders, e.g. 0.4999 (default: no suffix).")
    parser.add_argument("--cell-constant", action="store_true",
                        help="Also plot piecewise-constant pressure over the "
                             "nodal integration (Voronoi) cells.")
    parser.add_argument("--pressure-limit", type=float, default=None,
                        help="Symmetric pressure colorbar limit (default: data range).")
    return parser


def main() -> None:
    global args
    args = build_argument_parser().parse_args()
    script_directory = Path(__file__).resolve().parent
    output_directory = (
        args.output_dir if args.output_dir is not None else script_directory/"png")
    if not output_directory.is_absolute():
        output_directory = script_directory / output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    datasets = []
    for prefix, _ in METHODS:
        nu_suffix = "" if args.nu is None else "_nu"+str(args.nu)
        datasets.append(load_method_data(
            root=script_directory,
            prefix=prefix,
            level=args.level,
            mesh_type=args.mesh_type,
            basis_order=args.basis_order,
            ghost_layer=args.ghost_layer,
            nu_suffix=nu_suffix,
            xmin=args.xmin,
            xmax=args.xmax,
            ymin=args.ymin,
            ymax=args.ymax,
        ))

    plot_displacement_contours(
        datasets, output_directory / f"{args.prefix}_disp_contours.png")
    plot_pressure_contours(
        datasets, output_directory / f"{args.prefix}_pressure_contours.png")
    if args.cell_constant:
        plot_pressure_cells(
            datasets, output_directory / f"{args.prefix}_pressure_cell_constant.png")
    print(f"Saved figures in {output_directory}")


if __name__ == "__main__":
    main()
