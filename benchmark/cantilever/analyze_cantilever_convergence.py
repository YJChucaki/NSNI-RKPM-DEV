"""Collect and plot cantilever convergence results (uniform vs nonuniform).

Reads the ``<method>-cantilever-<mesh_type>-mesh_<level>-linear_ghost_False
_nu<nu>`` result folders produced by ``nsni_pd_run_cantilever.py`` and
prints, for every mesh type and Poisson ratio:

* displacement L2 errors (taken from the solver's ``L2_error_disp.txt``,
  which uses the nodal integration volumes) with adjacent and fitted orders;
* hydrostatic-pressure L2 errors against the analytic Timoshenko pressure,
  weighted by the nodal Voronoi cell volumes (clipped to the beam body).

Two figures per Poisson ratio are saved: displacement and pressure
convergence for the selected meshes and four methods.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Voronoi

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from approximation.meshfree.nsrkpmdev import NSRKPMDEV  # reuse the polygon-clipping helper


METHODS = [("NIRKPM", "k", "o"), ("NSRKPM", "b", "s"),
           ("NSRKPMDEV", "r", "^"),
           ("NSRKPMDEV_PPS", "#059669", "P")]
MESH_TYPES = ["uniform", "nonuniform"]
L = 48.0
c = 6.0
P = -1000.0
I = 2.0*c**3/3.0


def exact_pressure(nodes: np.ndarray, nu: float) -> np.ndarray:
    sxx = -(P/I)*(L-nodes[:, 0])*nodes[:, 1]
    return -(1.0+nu)*sxx/3.0


def voronoi_volumes(nodes: np.ndarray) -> np.ndarray:
    """Nodal cell areas (Voronoi clipped to the beam body)."""
    xmin, xmax, ymin, ymax = 0.0, L, -c, c
    vor = Voronoi(nodes)
    volumes = np.zeros(len(nodes))
    for index, node in enumerate(nodes):
        region = vor.regions[vor.point_region[index]]
        if len(region) > 0 and -1 not in region:
            polygon = NSRKPMDEV._clip_polygon_to_box(
                vor.vertices[region], xmin, xmax, ymin, ymax)
        else:
            spacing = np.min(np.linalg.norm(nodes-nodes[index], axis=1)
                             [np.linalg.norm(nodes-nodes[index], axis=1) > 1e-12])
            half = spacing/2.0
            xa = max(xmin, node[0]-half)
            xb = min(xmax, node[0]+half)
            ya = max(ymin, node[1]-half)
            yb = min(ymax, node[1]+half)
            polygon = np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]])
        x = polygon[:, 0]
        y = polygon[:, 1]
        volumes[index] = 0.5*np.abs(
            np.dot(x, np.roll(y, -1))-np.dot(y, np.roll(x, -1)))
    return volumes


def load_displacement_errors(root: Path, method: str, mesh_type: str,
                             nu: float) -> np.ndarray:
    errors = []
    for level in range(4):
        folder = root/(
            f"{method}-cantilever-{mesh_type}-mesh_{level}-"
            f"linear_ghost_False_nu{nu}")
        errors.append(float(np.loadtxt(folder/"L2_error_disp.txt")))
    return np.asarray(errors)


def load_pressure_errors(root: Path, method: str, mesh_type: str,
                         nu: float) -> np.ndarray:
    """Return the volume-weighted absolute pressure L2 errors."""
    errors = []
    for level in range(4):
        folder = root/(
            f"{method}-cantilever-{mesh_type}-mesh_{level}-"
            f"linear_ghost_False_nu{nu}")
        nodes = np.loadtxt(folder/"nodes.txt")
        pressure = np.loadtxt(folder/"pressure.txt")
        volume = voronoi_volumes(nodes)
        error = pressure-exact_pressure(nodes, nu)
        errors.append(np.sqrt(np.sum(error**2*volume)))
    return np.asarray(errors)


def load_pressure_relative_errors(root: Path, method: str, mesh_type: str,
                                  nu: float) -> np.ndarray:
    """Return ``||p_h-p_exact||_L2 / ||p_exact||_L2`` on each mesh."""
    errors = []
    for level in range(4):
        folder = root/(
            f"{method}-cantilever-{mesh_type}-mesh_{level}-"
            f"linear_ghost_False_nu{nu}")
        nodes = np.loadtxt(folder/"nodes.txt")
        pressure = np.loadtxt(folder/"pressure.txt")
        exact = exact_pressure(nodes, nu)
        volume = voronoi_volumes(nodes)
        absolute_norm = np.sqrt(np.sum((pressure-exact)**2*volume))
        exact_norm = np.sqrt(np.sum(exact**2*volume))
        if not np.isfinite(exact_norm) or exact_norm <= 0.0:
            raise ValueError(
                f"Exact pressure L2 norm is invalid in {folder}")
        errors.append(absolute_norm/exact_norm)
    return np.asarray(errors)


def fitted_order(errors: np.ndarray) -> float:
    h = 1.0/2.0**np.arange(4)
    return float(np.polyfit(np.log(h), np.log(errors), 1)[0])


def plot_convergence(root: Path, nu: float, quantity: str,
                     mesh_types: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    loaders = {
        "displacement": load_displacement_errors,
        "pressure": load_pressure_errors,
        "pressure_relative": load_pressure_relative_errors,
    }
    loader = loaders[quantity]
    for method, color, marker in METHODS:
        for mesh_type in mesh_types:
            linestyle = "-" if mesh_type == "uniform" else "--"
            fill = mesh_type == "uniform"
            errors = loader(root, method, mesh_type, nu)
            h = 1.0/2.0**np.arange(4)
            order = fitted_order(errors)
            ax.loglog(h, errors, linestyle, color=color, marker=marker,
                      markersize=7, linewidth=2.0,
                      markerfacecolor=("white" if not fill else color),
                      markeredgewidth=1.6,
                      label=(rf"{method} {mesh_type} (p={order:.2f})"))
    h = 1.0/2.0**np.arange(4)
    errors = loader(root, "NIRKPM", "uniform", nu)
    ax.loglog(h, errors[-1]*(h/h[-1])**2, ":", color="#b45309", linewidth=1.8,
              label=r"Reference $O(h^2)$")
    quantity_title = {
        "displacement": "displacement",
        "pressure": "pressure",
        "pressure_relative": "relative pressure",
    }[quantity]
    ax.set_title(f"Cantilever {quantity_title} error, "
                 r"$\nu$" + f"={nu} (no ghost, LM boundary)")
    ax.set_xlabel(r"Particle spacing $h$")
    ylabel = {
        "displacement": "Displacement $L_2$ error",
        "pressure": "Hydrostatic-pressure $L_2$ error",
        "pressure_relative": (
            r"Relative pressure $L_2$ error "
            r"$\|p_h-p_{\mathrm{exact}}\|_{L_2}/"
            r"\|p_{\mathrm{exact}}\|_{L_2}$"),
    }[quantity]
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    output = root/"png"/f"cantilever_{quantity}_convergence_nu{nu}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {output.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect and plot cantilever convergence results.")
    parser.add_argument("--nu", type=float, nargs="+", default=[0.4999],
                        help="Poisson ratios (default: 0.4999).")
    parser.add_argument("--mesh-type", nargs="+", choices=MESH_TYPES,
                        default=["uniform"],
                        help="Meshes to compare (default: uniform).")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parent
    (root/"png").mkdir(exist_ok=True)

    for nu in arguments.nu:
        print(f"\n===== nu = {nu} =====")
        for quantity, loader in (
                ("displacement", load_displacement_errors),
                ("pressure_relative", load_pressure_relative_errors)):
            quantity_label = (
                "relative pressure" if quantity == "pressure_relative"
                else quantity)
            print(f"\n--- {quantity_label} L2 error ---")
            print(f"{'method':10s} {'mesh':10s} {'h=1.0':>10s} "
                  f"{'h=0.5':>10s} {'h=0.25':>10s} {'h=0.125':>10s} "
                  f"{'fit':>7s}")
            for method, _, _ in METHODS:
                for mesh_type in arguments.mesh_type:
                    errors = loader(root, method, mesh_type, nu)
                    order = fitted_order(errors)
                    print(f"{method:10s} {mesh_type:10s} "
                          + " ".join(f"{value:10.4e}" for value in errors)
                          + f" {order:7.3f}")
        plot_convergence(root, nu, "displacement", arguments.mesh_type)
        plot_convergence(root, nu, "pressure_relative", arguments.mesh_type)


if __name__ == "__main__":
    main()
