"""Complete-cubic manufactured solution for the three RKPM variants.

The square domain is ``[-1, 1]^2`` and each displacement component contains
all monomials through total degree three.  Defaults match the current sin-cos
study: uniform nodes, ``nu=0.3``, ``delta=1.75h``, direct Dirichlet enforcement,
no ghost nodes, and explicit (analytical) RKPM gradients.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
PROJECT_DIRECTORY = SCRIPT_DIRECTORY.parent
sys.path.insert(0, str(PROJECT_DIRECTORY.parent / "src"))

from approximation import meshfree as ns
from postprocessing.metrics import field_error_metrics
from data_io.legacy_text import write_legacy_2d_results


DX_BASE = 0.2
DEFAULT_LEVELS = [0, 1, 2, 3, 4]
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
E = 1.0e5
DEFAULT_NU = 0.3
DEFAULT_HORIZON_FACTOR = 1.75
N_ORDER = 1
ORDER_NAME = "linear"
INFLUENCE_FUNCTION = "B-spline"
MAX_POSSIBLE_NEIGHBORS = 400

# Rows are (u_x, u_y); columns are
# [1, x, y, x^2, xy, y^2, x^3, x^2*y, x*y^2, y^3].
POLYNOMIAL_COEFFICIENTS = np.array([
    [0.20, 0.30, -0.10, 0.15, 0.08, -0.12,
     0.04, -0.03, 0.05, -0.02],
    [-0.10, 0.05, 0.25, -0.08, 0.12, 0.18,
     -0.03, 0.04, -0.02, 0.05],
])


def build_bc_polygons(num_fictitious_layers: int, h: float):
    """Return boundary-selection polygons for direct/weak enforcement."""
    if num_fictitious_layers == 0:
        tolerance = h / 3.0
        polygons = np.array([
            [(-1.0-tolerance, -1.0-tolerance),
             (-1.0+tolerance, -1.0-tolerance),
             (-1.0+tolerance, 1.0+tolerance),
             (-1.0-tolerance, 1.0+tolerance),
             (-1.0-tolerance, -1.0-tolerance)],
            [(1.0-tolerance, -1.0-tolerance),
             (1.0+tolerance, -1.0-tolerance),
             (1.0+tolerance, 1.0+tolerance),
             (1.0-tolerance, 1.0+tolerance),
             (1.0-tolerance, -1.0-tolerance)],
            [(-1.0-tolerance, -1.0-tolerance),
             (1.0+tolerance, -1.0-tolerance),
             (1.0+tolerance, -1.0+tolerance),
             (-1.0-tolerance, -1.0+tolerance),
             (-1.0-tolerance, -1.0-tolerance)],
            [(-1.0-tolerance, 1.0-tolerance),
             (1.0+tolerance, 1.0-tolerance),
             (1.0+tolerance, 1.0+tolerance),
             (-1.0-tolerance, 1.0+tolerance),
             (-1.0-tolerance, 1.0-tolerance)],
        ])
        return polygons, np.tile(np.array([0, 1]), (4, 1))

    extent = num_fictitious_layers*h
    x_negative = [(-1.0-extent, -1.0), (-1.0, -1.0),
                  (-1.0, 1.0), (-1.0-extent, 1.0),
                  (-1.0-extent, -1.0)]
    x_positive = [(1.0, -1.0), (1.0+extent, -1.0),
                  (1.0+extent, 1.0), (1.0, 1.0), (1.0, -1.0)]
    y_negative = [(-1.0, -1.0-extent), (1.0, -1.0-extent),
                  (1.0, -1.0), (-1.0, -1.0),
                  (-1.0, -1.0-extent)]
    y_positive = [(-1.0, 1.0), (1.0, 1.0),
                  (1.0, 1.0+extent), (-1.0, 1.0+extent),
                  (-1.0, 1.0)]
    corners = [
        [(-1.0-extent, -1.0-extent), (-1.0, -1.0-extent),
         (-1.0, -1.0), (-1.0-extent, -1.0),
         (-1.0-extent, -1.0-extent)],
        [(1.0, -1.0-extent), (1.0+extent, -1.0-extent),
         (1.0+extent, -1.0), (1.0, -1.0), (1.0, -1.0-extent)],
        [(-1.0-extent, 1.0), (-1.0, 1.0),
         (-1.0, 1.0+extent), (-1.0-extent, 1.0+extent),
         (-1.0-extent, 1.0)],
        [(1.0, 1.0), (1.0+extent, 1.0),
         (1.0+extent, 1.0+extent), (1.0, 1.0+extent), (1.0, 1.0)],
    ]
    polygons = np.array([x_negative, x_positive, y_negative, y_positive,
                         *corners])
    return polygons, np.tile(np.array([0, 1]), (8, 1))


def build_problem(solver_class, refinement: int, nu: float,
                  horizon_factor: float, ghost_layer: bool,
                  gradient_mode: str):
    """Construct one uniform-grid polynomial manufactured problem."""
    fictitious_layers = N_ORDER+1 if ghost_layer else 0
    h = DX_BASE/2.0**refinement
    polygons, coordinates = build_bc_polygons(fictitious_layers, h)
    arguments = dict(
        square_length_x_negative=1.0,
        square_length_x_positive=1.0,
        square_length_y_negative=1.0,
        square_length_y_positive=1.0,
        base_grid_spacing_x=DX_BASE,
        base_grid_spacing_y=DX_BASE,
        Num_refinement=refinement,
        horizon=horizon_factor*h,
        Num_fictitious_layers_in_x_negative=fictitious_layers,
        Num_fictitious_layers_in_x_positive=fictitious_layers,
        Num_fictitious_layers_in_y_negative=fictitious_layers,
        Num_fictitious_layers_in_y_positive=fictitious_layers,
        Grid_perturbation_scale=0.0,
        Young_modulus=E,
        Poisson_ratio=nu,
        Exact_problem_info=("complete-cubic", POLYNOMIAL_COEFFICIENTS),
        Influence_function=INFLUENCE_FUNCTION,
        Max_possible_neighbors=MAX_POSSIBLE_NEIGHBORS,
        List_of_vertices_for_bc=polygons,
        List_of_coordinates_for_bc=coordinates,
        Convergence_criterion=1.0e-8,
        Max_solver_iterations=1,
        order_of_accuracy=N_ORDER,
        Steps_btw_jacobian_eval=1,
        Use_linearized_model=True,
    )
    if solver_class is not ns.NIRKPM:
        arguments["Stabilization_scale"] = 1.0
        arguments["Gradient_mode"] = gradient_mode
    return solver_class(**arguments)


def default_output_root(nu: float, horizon_factor: float,
                        ghost_layer: bool, boundary: str) -> Path:
    ghost_label = "ghost" if ghost_layer else "noghost"
    return SCRIPT_DIRECTORY / (
        f"results_cubic_{boundary}_{ghost_label}_uniform_"
        f"nu{nu}_hf{horizon_factor}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete-cubic RKPM manufactured solution.")
    parser.add_argument("--levels", type=int, nargs="+", default=DEFAULT_LEVELS)
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=list(METHODS))
    parser.add_argument("--nu", type=float, default=DEFAULT_NU)
    parser.add_argument("--horizon-factor", type=float,
                        default=DEFAULT_HORIZON_FACTOR)
    parser.add_argument("--boundary-enforcement",
                        choices=("lagrange", "penalty", "direct"),
                        default="direct")
    parser.add_argument("--penalty-factor", type=float, default=1.0e4)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--ghost-layer",
                        action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stabilization-gradient",
                        choices=("implicit", "explicit"), default="explicit")
    args = parser.parse_args()

    if args.horizon_factor <= 0.0:
        raise ValueError("horizon factor must be positive")
    if args.penalty_factor <= 0.0:
        raise ValueError("penalty factor must be positive")
    output_root = (default_output_root(
        args.nu, args.horizon_factor, args.ghost_layer,
        args.boundary_enforcement) if args.output_root is None
        else args.output_root.expanduser().resolve())
    output_root.mkdir(parents=True, exist_ok=True)
    penalty_parameter = args.penalty_factor*E

    print("Complete-cubic manufactured solution")
    print("basis=[1,x,y,x^2,xy,y^2,x^3,x^2y,xy^2,y^3], "
          "E=%g, nu=%g, delta/h=%g, "
          "boundary=%s, ghost=%s" % (
              E, args.nu, args.horizon_factor, args.boundary_enforcement,
              args.ghost_layer))
    results = {}
    solver_classes = ((ns.NIRKPM, "NIRKPM"),
                      (ns.NSRKPM, "NSRKPM"),
                      (ns.NSRKPMDEV, "NSRKPMDEV"))
    for refinement in sorted(set(args.levels)):
        h = DX_BASE/2.0**refinement
        for solver_class, method in solver_classes:
            if method not in args.methods:
                continue
            start = time.time()
            problem = build_problem(
                solver_class, refinement, args.nu, args.horizon_factor,
                args.ghost_layer, args.stabilization_gradient)
            problem.setup_problem()
            if args.boundary_enforcement == "penalty":
                problem.solve_penalty(penalty_parameter)
            elif args.boundary_enforcement == "direct":
                problem.solve_direct()
            else:
                problem.solve()
            indices = np.asarray(problem.integration_node_ind, dtype=int)
            errors = field_error_metrics(
                problem.disp_eval[indices], problem.disp_ex[indices],
                problem.integration_volume[indices],
                actual_gradient=problem.disp_gradient_eval[indices],
                expected_gradient=problem.disp_gradient_ex[indices])
            relative_l2 = errors['l2']
            relative_h1 = errors['h1']
            rms = errors['rms']
            folder = output_root / (
                f"{method}-uniform-mesh_{refinement}-{ORDER_NAME}_"
                f"ghost_{args.ghost_layer}_nu{args.nu}")
            folder.mkdir(parents=True, exist_ok=True)
            write_legacy_2d_results(problem, folder)
            results.setdefault(method, []).append((h, relative_l2, relative_h1))
            print("%-10s level=%d h=%.6g relative_L2=%.7e "
                  "relative_H1=%.7e RMS=%.7e (%.1fs)" % (
                method, refinement, h, relative_l2, relative_h1, rms,
                time.time()-start), flush=True)

    print()
    for method, entries in results.items():
        spacings = np.array([entry[0] for entry in entries])
        errors = np.array([entry[1] for entry in entries])
        h1_errors = np.array([entry[2] for entry in entries])
        if len(entries) >= 2:
            fitted_order = np.polyfit(np.log(spacings), np.log(errors), 1)[0]
            fitted_h1_order = np.polyfit(
                np.log(spacings), np.log(h1_errors), 1)[0]
            print(f"{method:10s} fitted relative-L2 order: {fitted_order:.6f}")
            print(f"{method:10s} fitted relative-H1 order: {fitted_h1_order:.6f}")

    folder_pattern = re.compile(
        r"^(NIRKPM|NSRKPM|NSRKPMDEV)-uniform-mesh_(\d+)-")
    available_levels = set()
    available_methods = set()
    for folder in output_root.iterdir():
        match = folder_pattern.match(folder.name) if folder.is_dir() else None
        if match:
            available_methods.add(match.group(1))
            available_levels.add(int(match.group(2)))
    parameters = {
        "exact_solution": "complete-cubic",
        "monomial_order": [
            "1", "x", "y", "x^2", "xy", "y^2",
            "x^3", "x^2y", "xy^2", "y^3"],
        "coefficients": POLYNOMIAL_COEFFICIENTS.tolist(),
        "mesh_type": "uniform",
        "levels": sorted(available_levels),
        "methods": [method for method in METHODS if method in available_methods],
        "young_modulus": E,
        "poisson_ratio": args.nu,
        "base_spacing": DX_BASE,
        "horizon_factor": args.horizon_factor,
        "ghost_layer": args.ghost_layer,
        "boundary_enforcement": args.boundary_enforcement,
        "stabilization_gradient": args.stabilization_gradient,
    }
    with (output_root / "run_parameters.json").open(
            "w", encoding="utf-8") as stream:
        json.dump(parameters, stream, indent=2)


if __name__ == "__main__":
    main()
