"""Plot cantilever displacement and stress contours (no-ghost + LM runs).

Reads the ``<method>-cantilever-mesh_<level>-linear_ghost_False_nu<nu>``
result folders produced by ``nsni_pd_run_cantilever.py`` and draws, for one
Poisson ratio:

* ``cantilever_disp_contours_<mesh_type>_nu<nu>.png``: u_x and u_y contours
  of the four RKPM methods plus the exact Timoshenko solution, with a common
  color scale per component;
* ``cantilever_stress_contours_<mesh_type>_nu<nu>.png``: s_xx, s_yy and s_xy
  contours of the three methods plus the exact solution, with a common color
  scale per stress component;
* ``cantilever_pressure_contours_<mesh_type>_nu<nu>.png``: hydrostatic
  pressure ``p = -(s_xx+s_yy+s_zz)/3`` (plane strain,
  ``s_zz = nu*(s_xx+s_yy)``, tension positive) of the methods plus the
  exact solution.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    ("NIRKPM", "NIRKPM"),
    ("NSRKPM", "NSRKPM"),
    ("NSRKPMDEV", "NSRKPMDEV"),
    ("NSRKPMDEV_PPS", "NSRKPMDEV_PPS"),
]

L = 48.0   # beam length
c = 6.0    # half height
P = -1000.0
E = 1e5


def load_method(root: Path, prefix: str, level: int, nu: float,
                mesh_type: str):
    """Return physical-domain nodes, displacement, Voigt stress, pressure."""
    folder = root / (
        f"{prefix}-cantilever-{mesh_type}-mesh_{level}-"
        f"linear_ghost_False_nu{nu}")
    if not folder.is_dir():
        raise FileNotFoundError(f"Result folder not found: {folder}")
    nodes = np.loadtxt(folder / "nodes.txt")
    disp = np.loadtxt(folder / "disp.txt")
    stress = np.loadtxt(folder / "stress.txt")
    pressure = np.loadtxt(folder / "pressure.txt")
    mask = (
        (nodes[:, 0] >= -1e-9) & (nodes[:, 0] <= L+1e-9)
        & (nodes[:, 1] >= -c-1e-9) & (nodes[:, 1] <= c+1e-9))
    return nodes[mask], disp[mask], stress[mask], pressure[mask]


def exact_solution(nodes: np.ndarray, nu: float):
    """Plane-strain Timoshenko displacement and stress at the nodes."""
    E_ps = E/(1.0-nu**2)
    nu_ps = nu/(1.0-nu)
    I = 2.0*c**3/3.0
    x = nodes[:, 0]
    y = nodes[:, 1]
    disp_x = -(P*y/(6.0*E_ps*I))*(
        (6.0*L-3.0*x)*x + (2.0+nu_ps)*(y**2-c**2))
    disp_y = (P/(6.0*E_ps*I))*(
        3.0*nu_ps*y**2*(L-x) + (4.0+5.0*nu_ps)*c**2*x + (3.0*L-x)*x**2)
    stress = np.column_stack([
        -(P/I)*(L-x)*y,
        np.zeros_like(x),
        (P/(2.0*I))*(c**2-y**2)])
    return np.column_stack([disp_x, disp_y]), stress


def plot_field(ax, nodes: np.ndarray, values: np.ndarray, levels,
               mesh_type: str):
    """Contour a nodal field on a uniform or a perturbed (scattered) grid."""
    if mesh_type == "nonuniform":
        return ax.tricontourf(nodes[:, 0], nodes[:, 1], values,
                              levels=levels, cmap="jet")
    xs = np.unique(nodes[:, 0])
    ys = np.unique(nodes[:, 1])
    ix = np.searchsorted(xs, nodes[:, 0])
    iy = np.searchsorted(ys, nodes[:, 1])
    grid = np.empty((ys.size, xs.size))
    grid[iy, ix] = values
    return ax.contourf(xs, ys, grid, levels=levels, cmap="jet")


def plot_displacement(nu: float, level: int, mesh_type: str,
                      output: Path) -> None:
    datasets = []
    for prefix, _ in METHODS:
        nodes, disp, _, _ = load_method(
            script_directory, prefix, level, nu, mesh_type)
        datasets.append((prefix, nodes, disp))
    ex_nodes = datasets[0][1]
    ex_disp, _ = exact_solution(ex_nodes, nu)

    rows = [(0, r"Displacement $u_x$"), (1, r"Displacement $u_y$")]
    column_count = len(datasets)+1
    fig, axes = plt.subplots(2, column_count,
                             figsize=(5.7*column_count, 8.5),
                             sharex=True, sharey=True)
    for row, (column, row_label) in enumerate(rows):
        all_values = [disp[:, column] for _, _, disp in datasets]
        all_values.append(ex_disp[:, column])
        vmin = min(float(v.min()) for v in all_values)
        vmax = max(float(v.max()) for v in all_values)
        levels = np.linspace(vmin, vmax, 41)
        for col, (prefix, nodes, disp) in enumerate(datasets):
            ax = axes[row, col]
            contour = plot_field(ax, nodes, disp[:, column], levels,
                                 mesh_type)
            ax.set_aspect("equal", "box")
            if row == 0:
                ax.set_title(prefix, fontsize=13)
            ax.tick_params(labelsize=9)
            colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
            colorbar.ax.tick_params(labelsize=8)
        ax = axes[row, -1]
        contour = plot_field(ax, ex_nodes, ex_disp[:, column], levels,
                             mesh_type)
        ax.set_aspect("equal", "box")
        if row == 0:
            ax.set_title("Exact", fontsize=13)
        ax.tick_params(labelsize=9)
        colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
        colorbar.ax.tick_params(labelsize=8)
        axes[row, 0].set_ylabel(row_label, fontsize=12)
    fig.suptitle(f"Cantilever displacement contours ({mesh_type}), "
                 r"$\nu$" + f"={nu}, level {level} "
                 "(no ghost, LM boundary)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_stress(nu: float, level: int, mesh_type: str,
                output: Path) -> None:
    datasets = []
    for prefix, _ in METHODS:
        nodes, _, stress, _ = load_method(
            script_directory, prefix, level, nu, mesh_type)
        datasets.append((prefix, nodes, stress))
    ex_nodes = datasets[0][1]
    _, ex_stress = exact_solution(ex_nodes, nu)

    rows = [(0, r"Stress $\sigma_{xx}$"), (1, r"Stress $\sigma_{yy}$"),
            (2, r"Stress $\sigma_{xy}$")]
    column_count = len(datasets)+1
    fig, axes = plt.subplots(3, column_count,
                             figsize=(5.7*column_count, 12.0),
                             sharex=True, sharey=True)
    for row, (column, row_label) in enumerate(rows):
        all_values = [stress[:, column] for _, _, stress in datasets]
        all_values.append(ex_stress[:, column])
        vmin = min(float(v.min()) for v in all_values)
        vmax = max(float(v.max()) for v in all_values)
        levels = np.linspace(vmin, vmax, 41)
        for col, (prefix, nodes, stress) in enumerate(datasets):
            ax = axes[row, col]
            contour = plot_field(ax, nodes, stress[:, column], levels,
                                 mesh_type)
            ax.set_aspect("equal", "box")
            if row == 0:
                ax.set_title(prefix, fontsize=13)
            ax.tick_params(labelsize=9)
            colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
            colorbar.ax.tick_params(labelsize=8)
        ax = axes[row, -1]
        contour = plot_field(ax, ex_nodes, ex_stress[:, column], levels,
                             mesh_type)
        ax.set_aspect("equal", "box")
        if row == 0:
            ax.set_title("Exact", fontsize=13)
        ax.tick_params(labelsize=9)
        colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
        colorbar.ax.tick_params(labelsize=8)
        axes[row, 0].set_ylabel(row_label, fontsize=12)
    fig.suptitle(f"Cantilever stress contours ({mesh_type}), "
                 r"$\nu$" + f"={nu}, level {level} "
                 "(no ghost, LM boundary)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pressure(nu: float, level: int, mesh_type: str,
                  output: Path, methods=METHODS) -> None:
    datasets = []
    for prefix, _ in methods:
        nodes, _, _, pressure = load_method(
            script_directory, prefix, level, nu, mesh_type)
        datasets.append((prefix, nodes, pressure))
    ex_nodes = datasets[0][1]
    _, ex_stress = exact_solution(ex_nodes, nu)
    ex_pressure = -(1.0+nu)*(ex_stress[:, 0]+ex_stress[:, 1])/3.0

    # Use the exact solution's range so spurious pressure spikes in the
    # numerical solutions do not stretch the color scale.
    vmin = float(ex_pressure.min())
    vmax = float(ex_pressure.max())
    levels = np.linspace(vmin, vmax, 41)

    column_count = len(datasets)+1
    fig, axes = plt.subplots(1, column_count,
                             figsize=(5.7*column_count, 4.8),
                             sharex=True, sharey=True)
    for col, (prefix, nodes, pressure) in enumerate(datasets):
        ax = axes[col]
        contour = plot_field(ax, nodes, pressure, levels, mesh_type)
        ax.set_aspect("equal", "box")
        ax.set_title(prefix, fontsize=13)
        ax.tick_params(labelsize=9)
        colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
        colorbar.ax.tick_params(labelsize=8)
        colorbar.set_label("Hydrostatic pressure $p$", fontsize=10)
    ax = axes[-1]
    contour = plot_field(ax, ex_nodes, ex_pressure, levels, mesh_type)
    ax.set_aspect("equal", "box")
    ax.set_title("Exact", fontsize=13)
    ax.tick_params(labelsize=9)
    colorbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label("Hydrostatic pressure $p$", fontsize=10)
    fig.suptitle(f"Cantilever hydrostatic pressure contours ({mesh_type}), "
                 r"$\nu$" + f"={nu}, level {level} "
                 "(no ghost, LM boundary)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot cantilever displacement and stress contours.")
    parser.add_argument("--level", type=int, default=3,
                        help="Refinement level (default: 3).")
    parser.add_argument("--nu", type=float, nargs="+", default=[0.4999],
                        help="Poisson ratios (default: 0.4999).")
    parser.add_argument("--mesh-type", nargs="+",
                        choices=["uniform", "nonuniform"],
                        default=["uniform"],
                        help="Mesh type of the result folders "
                             "(default: uniform).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: <script_dir>/png).")
    return parser


if __name__ == "__main__":
    arguments = build_argument_parser().parse_args()
    script_directory = Path(__file__).resolve().parent
    output_directory = (
        arguments.output_dir if arguments.output_dir is not None
        else script_directory/"png")
    output_directory.mkdir(parents=True, exist_ok=True)
    for mesh_type in arguments.mesh_type:
        for nu in arguments.nu:
            disp_output = output_directory/(
                f"cantilever_disp_contours_{mesh_type}_nu{nu}.png")
            stress_output = output_directory/(
                f"cantilever_stress_contours_{mesh_type}_nu{nu}.png")
            pressure_output = output_directory/(
                f"cantilever_pressure_contours_{mesh_type}_nu{nu}.png")
            plot_displacement(nu, arguments.level, mesh_type, disp_output)
            plot_stress(nu, arguments.level, mesh_type, stress_output)
            plot_pressure(nu, arguments.level, mesh_type, pressure_output)
            print(f"Saved {disp_output.name}, {stress_output.name} and "
                  f"{pressure_output.name}")
