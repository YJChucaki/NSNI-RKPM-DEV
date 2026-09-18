"""Run quadratic/cubic manufactured fields with a square-support RKPM kernel."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR.parent / "src"))
sys.path.insert(0, str(SCRIPT_DIR))

from approximation import meshfree as ns
from postprocessing.metrics import field_error_metrics
from data_io.legacy_text import write_legacy_2d_results
from nsrkpm_run_complete_polynomial import build_bc_polygons


DX_BASE = 0.2
DEFAULT_LEVELS = (0, 1, 2, 3, 4)
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
E = 1.0e5
DEFAULT_NU = 0.3
DEFAULT_SUPPORT_FACTOR = 1.75
ORDER_NAME = "linear"
MAX_POSSIBLE_NEIGHBORS = 400

# Columns follow [1,x,y,x^2,xy,y^2,x^3,x^2y,xy^2,y^3].
CUBIC_COEFFICIENTS = np.array([
    [0.20, 0.30, -0.10, 0.15, 0.08, -0.12,
     0.04, -0.03, 0.05, -0.02],
    [-0.10, 0.05, 0.25, -0.08, 0.12, 0.18,
     -0.03, 0.04, -0.02, 0.05],
])
COEFFICIENTS = {
    2: CUBIC_COEFFICIENTS[:, :6].copy(),
    3: CUBIC_COEFFICIENTS.copy(),
}
MONOMIALS = {
    2: ["1", "x", "y", "x^2", "xy", "y^2"],
    3: ["1", "x", "y", "x^2", "xy", "y^2",
        "x^3", "x^2y", "xy^2", "y^3"],
}


def degree_name(degree: int) -> str:
    return "quadratic" if degree == 2 else "cubic"


def default_output_root(degree: int, nu: float, support_factor: float,
                        boundary: str, ghost_layer: bool) -> Path:
    ghost = "ghost" if ghost_layer else "noghost"
    return SCRIPT_DIR / (
        f"results_{degree_name(degree)}_tensor_{boundary}_{ghost}_uniform_"
        f"nu{nu}_hf{support_factor}")


def build_problem(solver_class, degree: int, refinement: int, nu: float,
                  support_factor: float, ghost_layer: bool,
                  gradient_mode: str):
    fictitious_layers = 2 if ghost_layer else 0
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
        horizon=support_factor*h,
        Num_fictitious_layers_in_x_negative=fictitious_layers,
        Num_fictitious_layers_in_x_positive=fictitious_layers,
        Num_fictitious_layers_in_y_negative=fictitious_layers,
        Num_fictitious_layers_in_y_positive=fictitious_layers,
        Grid_perturbation_scale=0.0,
        Young_modulus=E,
        Poisson_ratio=nu,
        Exact_problem_info=(
            f"complete-{degree_name(degree)}", COEFFICIENTS[degree]),
        Influence_function="B-spline",
        Max_possible_neighbors=MAX_POSSIBLE_NEIGHBORS,
        List_of_vertices_for_bc=polygons,
        List_of_coordinates_for_bc=coordinates,
        Convergence_criterion=1.0e-8,
        Max_solver_iterations=1,
        order_of_accuracy=1,
        Steps_btw_jacobian_eval=1,
        Use_linearized_model=True,
        Kernel_geometry="tensor-product",
    )
    if solver_class is not ns.NIRKPM:
        arguments["Stabilization_scale"] = 1.0
        arguments["Gradient_mode"] = gradient_mode
    return solver_class(**arguments)


def solve_problem(problem, boundary: str, penalty_parameter: float) -> None:
    problem.setup_problem()
    if boundary == "penalty":
        problem.solve_penalty(penalty_parameter)
    elif boundary == "direct":
        problem.solve_direct()
    else:
        problem.solve()


def run_degree(degree: int, args) -> None:
    output_root = (default_output_root(
        degree, args.nu, args.support_factor, args.boundary_enforcement,
        args.ghost_layer) if args.output_base is None else
        args.output_base.expanduser().resolve()/degree_name(degree))
    output_root.mkdir(parents=True, exist_ok=True)
    penalty_parameter = args.penalty_factor*E
    solver_classes = ((ns.NIRKPM, "NIRKPM"),
                      (ns.NSRKPM, "NSRKPM"),
                      (ns.NSRKPMDEV, "NSRKPMDEV"))
    results = {}
    print(f"\nComplete-{degree_name(degree)} manufactured solution")
    print("linear RK basis, tensor-product cubic B-spline, square support, "
          f"a/h={args.support_factor:g}, nu={args.nu:g}, "
          f"boundary={args.boundary_enforcement}, ghost={args.ghost_layer}")
    for refinement in sorted(set(args.levels)):
        h = DX_BASE/2.0**refinement
        for solver_class, method in solver_classes:
            if method not in args.methods:
                continue
            started = time.time()
            problem = build_problem(
                solver_class, degree, refinement, args.nu,
                args.support_factor, args.ghost_layer,
                args.stabilization_gradient)
            solve_problem(
                problem, args.boundary_enforcement, penalty_parameter)
            indices = np.asarray(problem.integration_node_ind, dtype=int)
            errors = field_error_metrics(
                problem.disp_eval[indices], problem.disp_ex[indices],
                problem.integration_volume[indices],
                actual_gradient=problem.disp_gradient_eval[indices],
                expected_gradient=problem.disp_gradient_ex[indices])
            l2_error = errors['l2']
            h1_error = errors['h1']
            rms_error = errors['rms']
            folder = output_root / (
                f"{method}-uniform-mesh_{refinement}-{ORDER_NAME}_"
                f"ghost_{args.ghost_layer}_nu{args.nu}")
            folder.mkdir(parents=True, exist_ok=True)
            write_legacy_2d_results(problem, folder)
            results.setdefault(method, []).append((h, l2_error, h1_error))
            print(f"{method:10s} level={refinement} h={h:.6g} "
                  f"relative_L2={l2_error:.7e} relative_H1={h1_error:.7e} "
                  f"RMS={rms_error:.7e} ({time.time()-started:.1f}s)",
                  flush=True)

    fitted_rates = {}
    for method, entries in results.items():
        spacing = np.array([entry[0] for entry in entries])
        l2_error = np.array([entry[1] for entry in entries])
        h1_error = np.array([entry[2] for entry in entries])
        if len(entries) >= 2:
            fitted_rates[method] = {
                "L2": float(np.polyfit(
                    np.log(spacing), np.log(l2_error), 1)[0]),
                "H1": float(np.polyfit(
                    np.log(spacing), np.log(h1_error), 1)[0]),
            }
            print(f"{method:10s} fitted relative-L2 order: "
                  f"{fitted_rates[method]['L2']:.6f}")
            print(f"{method:10s} fitted relative-H1 order: "
                  f"{fitted_rates[method]['H1']:.6f}")
        else:
            fitted_rates[method] = {"L2": None, "H1": None}
            print(f"{method:10s} fitted orders require at least two levels")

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
        "exact_solution": f"complete-{degree_name(degree)}",
        "polynomial_degree": degree,
        "monomial_order": MONOMIALS[degree],
        "coefficients": COEFFICIENTS[degree].tolist(),
        "rk_basis": "linear",
        "kernel": "tensor-product cubic B-spline",
        "support_geometry": "axis-aligned square",
        "support_factor": args.support_factor,
        "mesh_type": "uniform",
        "levels": sorted(available_levels),
        "methods": [method for method in METHODS if method in available_methods],
        "young_modulus": E,
        "poisson_ratio": args.nu,
        "base_spacing": DX_BASE,
        "ghost_layer": args.ghost_layer,
        "boundary_enforcement": args.boundary_enforcement,
        "stabilization_gradient": args.stabilization_gradient,
        "fitted_rates": fitted_rates,
    }
    with (output_root / "run_parameters.json").open(
            "w", encoding="utf-8") as stream:
        json.dump(parameters, stream, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degrees", type=int, nargs="+", choices=(2, 3),
                        default=[2, 3])
    parser.add_argument("--levels", type=int, nargs="+",
                        default=list(DEFAULT_LEVELS))
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=list(METHODS))
    parser.add_argument("--nu", type=float, default=DEFAULT_NU)
    parser.add_argument("--support-factor", type=float,
                        default=DEFAULT_SUPPORT_FACTOR)
    parser.add_argument("--boundary-enforcement",
                        choices=("lagrange", "penalty", "direct"),
                        default="direct")
    parser.add_argument("--penalty-factor", type=float, default=1.0e4)
    parser.add_argument("--ghost-layer",
                        action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stabilization-gradient",
                        choices=("implicit", "explicit"), default="explicit")
    parser.add_argument("--output-base", type=Path, default=None)
    args = parser.parse_args()
    if args.support_factor <= 0.0:
        raise ValueError("support factor must be positive")
    if args.penalty_factor <= 0.0:
        raise ValueError("penalty factor must be positive")
    for degree in sorted(set(args.degrees)):
        run_degree(degree, args)


if __name__ == "__main__":
    main()
