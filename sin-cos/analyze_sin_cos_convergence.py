"""Collect and plot sin-cos convergence results (uniform vs nonuniform).

Reads the ``<method>-<mesh_type>-mesh_<level>-linear_ghost_False[_nu<nu>]``
result folders produced by ``nsni_pd_run.py`` and prints, for every mesh type
and Poisson ratio:

* displacement L2 errors (taken from the solver's ``L2_error_disp.txt``);
* hydrostatic-pressure L2 errors against the analytic plane-strain pressure
  of the sinusoidal manufactured solution, weighted by the nodal Voronoi
  cell volumes (clipped to the square body).

One displacement and one pressure convergence figure are saved per Poisson
ratio, with uniform (solid) and nonuniform (dashed) curves.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nsrkpmdev import NSRKPMDEV  # reuse the polygon-clipping helper


METHODS = [("NIRKPM", "k", "o"), ("NSRKPM", "b", "s"),
           ("NSRKPMDEV", "r", "^")]
MESH_TYPES = ["uniform", "nonuniform"]


def exact_pressure(nodes: np.ndarray, nu: float) -> np.ndarray:
    """Plane-strain hydrostatic pressure of the sinusoidal solution."""
    E = 1e5
    mu = E/(2*(1+nu))
    lam = E*nu/((1+nu)*(1-2*nu))
    x = nodes[:, 0]
    y = nodes[:, 1]
    c = np.pi/2.0
    e11 = c*np.cos(c*x)*np.cos(c*y)
    e22 = e11
    gamma = -2.0*c*np.sin(c*x)*np.sin(c*y)
    sxx = (lam+2*mu)*e11+lam*e22
    syy = lam*e11+(lam+2*mu)*e22
    return -(1.0+nu)*(sxx+syy)/3.0


def voronoi_volumes(nodes: np.ndarray) -> np.ndarray:
    """Nodal cell areas (Voronoi clipped to the square body)."""
    xmin, xmax, ymin, ymax = -1.0, 1.0, -1.0, 1.0
    vor = Voronoi(nodes)
    volumes = np.zeros(len(nodes))
    for index, node in enumerate(nodes):
        region = vor.regions[vor.point_region[index]]
        if len(region) > 0 and -1 not in region:
            polygon = NSRKPMDEV._clip_polygon_to_box(
                vor.vertices[region], xmin, xmax, ymin, ymax)
        else:
            distances = np.linalg.norm(nodes-nodes[index], axis=1)
            spacing = np.min(distances[distances > 1e-12])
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


def folder_name(method: str, mesh_type: str, level: int, nu: float) -> str:
    suffix = "" if nu == 0.3 else f"_nu{nu}"
    return (f"{method}-{mesh_type}-mesh_{level}-linear_ghost_False{suffix}")


def load_displacement_errors(root: Path, method: str, mesh_type: str,
                             nu: float) -> np.ndarray:
    errors = []
    for level in range(4):
        folder = root/folder_name(method, mesh_type, level, nu)
        errors.append(float(np.loadtxt(folder/"L2_error_disp.txt")))
    return np.asarray(errors)


def load_pressure_errors(root: Path, method: str, mesh_type: str,
                         nu: float) -> np.ndarray:
    errors = []
    for level in range(4):
        folder = root/folder_name(method, mesh_type, level, nu)
        nodes = np.loadtxt(folder/"nodes.txt")
        pressure = np.loadtxt(folder/"pressure.txt")
        volume = voronoi_volumes(nodes)
        error = pressure-exact_pressure(nodes, nu)
        errors.append(np.sqrt(np.sum(error**2*volume)))
    return np.asarray(errors)


def fitted_order(errors: np.ndarray) -> float:
    h = 0.2/2.0**np.arange(4)
    return float(np.polyfit(np.log(h), np.log(errors), 1)[0])


def plot_convergence(root: Path, nu: float, quantity: str) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    loader = (load_displacement_errors if quantity == "displacement"
              else load_pressure_errors)
    for method, color, marker in METHODS:
        for mesh_type, linestyle, fill in (
                ("uniform", "-", True), ("nonuniform", "--", False)):
            errors = loader(root, method, mesh_type, nu)
            h = 0.2/2.0**np.arange(4)
            order = fitted_order(errors)
            ax.loglog(h, errors, linestyle, color=color, marker=marker,
                      markersize=7, linewidth=2.0,
                      markerfacecolor=("white" if not fill else color),
                      markeredgewidth=1.6,
                      label=(rf"{method} {mesh_type} (p={order:.2f})"))
    h = 0.2/2.0**np.arange(4)
    errors = loader(root, "NIRKPM", "uniform", nu)
    ax.loglog(h, errors[-1]*(h/h[-1])**2, ":", color="#b45309", linewidth=1.8,
              label=r"Reference $O(h^2)$")
    ax.set_title(f"sin-cos {quantity} error, "
                 r"$\nu$" + f"={nu} (no ghost, LM boundary)")
    ax.set_xlabel(r"Particle spacing $h$")
    ylabel = ("Relative displacement $L_2$ error" if quantity == "displacement"
              else "Hydrostatic-pressure $L_2$ error")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.4)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    output = root/"png"/f"sin_cos_{quantity}_convergence_nu{nu}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"Saved {output.name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect and plot sin-cos convergence results.")
    parser.add_argument("--nu", type=float, nargs="+", default=[0.3, 0.4999],
                        help="Poisson ratios (default: 0.3 0.4999).")
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parent
    (root/"png").mkdir(exist_ok=True)

    for nu in arguments.nu:
        print(f"\n===== nu = {nu} =====")
        for quantity, loader in (
                ("displacement", load_displacement_errors),
                ("pressure", load_pressure_errors)):
            print(f"\n--- {quantity} L2 error ---")
            print(f"{'method':10s} {'mesh':10s} {'h=0.2':>10s} "
                  f"{'h=0.1':>10s} {'h=0.05':>10s} {'h=0.025':>10s} "
                  f"{'fit':>7s}")
            for method, _, _ in METHODS:
                for mesh_type in MESH_TYPES:
                    errors = loader(root, method, mesh_type, nu)
                    order = fitted_order(errors)
                    print(f"{method:10s} {mesh_type:10s} "
                          + " ".join(f"{value:10.4e}" for value in errors)
                          + f" {order:7.3f}")
        plot_convergence(root, nu, "displacement")
        plot_convergence(root, nu, "pressure")


if __name__ == "__main__":
    main()
