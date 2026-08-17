"""Cook membrane solved by the independent updated-Lagrangian RKPM package."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import scipy.spatial
from scipy.sparse import coo_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT/"common"))
sys.path.insert(0, str(ROOT/"sin-cos"))

from nsrkpmdev import NSRKPMDEV  # noqa: E402
from updated_lagrangian import (  # noqa: E402
    ULNewtonOptions,
    ULPenaltyConstraints,
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianNewtonSolver,
    UpdatedLagrangianRKPMAssembler,
)


MU = 80.1938
KAPPA = 400942.0
TRACTION = 6.25
REFERENCE_TIP_DISPLACEMENT = 6.9253
METHOD_MODES = {
    "NIRKPM": "none",
    "NSRKPM": "full",
    "NSRKPMDEV": "isochoric",
}


def map_reference_coordinates(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Map the unit square to A(0,0), B(48,44), C(48,60), D(0,44)."""
    return np.column_stack((48.0*xi, 44.0*xi+44.0*eta-28.0*xi*eta))


class CookMembraneUpdatedGeometry(NSRKPMDEV):
    """RKPM geometry evaluated at centered nodal-integration cells.

    Coefficient particles and post-processing points remain on the structured
    Cook grid.  Quadrature and Taylor expansion points are the physical cell
    centroids, so their normalized first moments vanish as assumed by the UL
    stabilization derivation.
    """

    def __init__(self, nx: int, ny: int, horizon_factor: float = 2.5):
        if nx < 2 or ny < 2:
            raise ValueError("nx and ny must both be at least 2")
        if horizon_factor <= 0.0:
            raise ValueError("horizon_factor must be positive")
        self.nx = int(nx)
        self.ny = int(ny)
        self.nDim = 2
        self.N_order = 1
        self.influence_function = "B-spline"
        self.dx = 48.0/self.nx
        self.dy = 44.0/self.ny
        self.horizon = horizon_factor*max(self.dx, self.dy)
        xi_grid, eta_grid = np.meshgrid(
            np.linspace(0.0, 1.0, self.nx+1),
            np.linspace(0.0, 1.0, self.ny+1), indexing="ij")
        self.parametric_nodes = np.column_stack((xi_grid.ravel(), eta_grid.ravel()))
        self.nodes = map_reference_coordinates(
            self.parametric_nodes[:, 0], self.parametric_nodes[:, 1])
        self.num_nodes = self.nodes.shape[0]
        self.integration_volume = np.zeros(self.num_nodes)
        self.integration_points = np.zeros_like(self.nodes)
        self.centered_first_moment = np.zeros_like(self.nodes)
        self.centered_second_moment = np.zeros((self.num_nodes, 2, 2))
        self._build_centered_cells()
        self.vol = self.integration_volume.copy()
        self.rkpm_exponents = self._monomial_exponents(self.N_order)
        (
            self.integration_supports,
            self.integration_shapes,
            self.integration_gradients,
            self.integration_hessians,
            self.integration_moment_condition,
        ) = self._evaluate_points(self.integration_points)
        (
            self.reconstruction_supports,
            self.reconstruction_shapes,
            self.reconstruction_gradients,
            _,
            self.reconstruction_moment_condition,
        ) = self._evaluate_points(self.nodes)
        self._compute_reproduction_diagnostics()

    def _build_centered_cells(self) -> None:
        for node, (xi, eta) in enumerate(self.parametric_nodes):
            xi0 = max(0.0, xi-0.5/self.nx)
            xi1 = min(1.0, xi+0.5/self.nx)
            eta0 = max(0.0, eta-0.5/self.ny)
            eta1 = min(1.0, eta+0.5/self.ny)
            corners = np.array([
                [xi0, eta0], [xi1, eta0],
                [xi1, eta1], [xi0, eta1],
            ])
            polygon = map_reference_coordinates(corners[:, 0], corners[:, 1])
            area, first_about_node, second_about_node = self._polygon_moments(
                polygon, self.nodes[node])
            if area <= 0.0:
                raise ValueError(f"invalid Cook membrane cell at node {node}")
            centroid = self.nodes[node]+first_about_node
            _, centered_first, centered_second = self._polygon_moments(
                polygon, centroid)
            self.integration_volume[node] = area
            self.integration_points[node] = centroid
            self.centered_first_moment[node] = centered_first
            self.centered_second_moment[node] = 0.5*(
                centered_second+centered_second.T)

    def _evaluate_points(self, points):
        tree = scipy.spatial.cKDTree(self.nodes)
        supports, shapes, gradients, hessians = [], [], [], []
        conditions = np.zeros(len(points))
        for index, point in enumerate(points):
            support = np.asarray(
                tree.query_ball_point(point, self.horizon*(1.0+1.0e-12)),
                dtype=int)
            relative = self.nodes[support]-point
            kernel = self._kernel_with_derivatives(relative)[0]
            support = support[kernel > 1.0e-14]
            shape, gradient, hessian, condition = self._rkpm_shape_at(point, support)
            supports.append(support)
            shapes.append(shape)
            gradients.append(gradient)
            hessians.append(hessian)
            conditions[index] = condition
        return supports, shapes, gradients, hessians, conditions

    def _compute_reproduction_diagnostics(self) -> None:
        partition = linear = gradient = 0.0
        identity = np.eye(2)
        for point, support, shape, shape_gradient in zip(
                self.integration_points, self.integration_supports,
                self.integration_shapes, self.integration_gradients):
            partition = max(partition, abs(float(np.sum(shape))-1.0))
            linear = max(linear, float(np.max(np.abs(
                shape @ self.nodes[support]-point))))
            gradient = max(gradient, float(np.max(np.abs(
                self.nodes[support].T @ shape_gradient-identity))))
        self.rkpm_partition_error = partition
        self.rkpm_linear_reproduction_error = linear
        self.rkpm_gradient_reproduction_error = gradient

    def grid_node(self, i: int, j: int) -> int:
        return i*(self.ny+1)+j


def boundary_nodes(problem: CookMembraneUpdatedGeometry, side: str) -> np.ndarray:
    column = 0 if side == "left" else problem.nx
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    return np.array([problem.grid_node(column, j) for j in range(problem.ny+1)])


def build_direct_clamp_dofs(problem: CookMembraneUpdatedGeometry) -> np.ndarray:
    nodes = boundary_nodes(problem, "left")
    dofs = np.empty(2*nodes.size, dtype=int)
    dofs[0::2] = 2*nodes
    dofs[1::2] = 2*nodes+1
    return dofs


def build_clamp_penalty(
        problem: CookMembraneUpdatedGeometry,
        penalty_parameter: float) -> ULPenaltyConstraints:
    nodes = boundary_nodes(problem, "left")
    rows, columns, values = [], [], []
    for boundary_index, node in enumerate(nodes):
        support = problem.reconstruction_supports[node]
        shape = problem.reconstruction_shapes[node]
        for component in range(2):
            rows.extend([2*boundary_index+component]*support.size)
            columns.extend((2*support+component).tolist())
            values.extend(shape.tolist())
    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(2*nodes.size, 2*problem.num_nodes)).tocsr()
    return ULPenaltyConstraints(
        matrix, np.zeros(matrix.shape[0]), penalty_parameter)


def build_right_traction(problem: CookMembraneUpdatedGeometry, traction: float):
    loaded = boundary_nodes(problem, "right")
    coordinates = problem.nodes[loaded, 1]
    faces = np.empty(coordinates.size+1)
    faces[0], faces[-1] = 44.0, 60.0
    faces[1:-1] = 0.5*(coordinates[:-1]+coordinates[1:])
    weights = np.diff(faces)
    external = np.zeros(2*problem.num_nodes)
    for node, weight in zip(loaded, weights):
        support = problem.reconstruction_supports[node]
        shape = problem.reconstruction_shapes[node]
        external[2*support+1] += shape*traction*weight
    return external, float(traction*np.sum(weights))


def reconstruct_displacement(problem, coefficients):
    result = np.zeros_like(coefficients)
    for node, (support, shape) in enumerate(zip(
            problem.reconstruction_supports, problem.reconstruction_shapes)):
        result[node] = shape @ coefficients[support]
    return result


def recover_fields(problem, coefficients, material):
    """Recover diagnostic fields at the coefficient-particle locations."""
    jacobian = np.zeros(problem.num_nodes)
    pressure = np.zeros(problem.num_nodes)
    cauchy = np.zeros((problem.num_nodes, 3, 3))
    for node, (support, gradient) in enumerate(zip(
            problem.reconstruction_supports, problem.reconstruction_gradients)):
        F = np.eye(3)
        F[:2, :2] += coefficients[support].T @ gradient
        response = material.evaluate(F)
        jacobian[node] = response.jacobian
        cauchy[node] = response.cauchy
        pressure[node] = -np.trace(response.cauchy)/3.0
    return jacobian, pressure, cauchy


def recover_integration_fields(problem, coefficients, material):
    """Recover displacement and stress at the points used by the weak form."""
    displacement = np.zeros_like(problem.integration_points)
    jacobian = np.zeros(problem.num_nodes)
    pressure = np.zeros(problem.num_nodes)
    cauchy = np.zeros((problem.num_nodes, 3, 3))
    for point, (support, shape, gradient) in enumerate(zip(
            problem.integration_supports,
            problem.integration_shapes,
            problem.integration_gradients)):
        displacement[point] = shape @ coefficients[support]
        F = np.eye(3)
        F[:2, :2] += coefficients[support].T @ gradient
        response = material.evaluate(F)
        jacobian[point] = response.jacobian
        cauchy[point] = response.cauchy
        pressure[point] = -np.trace(response.cauchy)/3.0
    current = problem.integration_points+displacement
    return current, displacement, jacobian, pressure, cauchy


def solve_adaptively(assembler, external, fixed, penalty, arguments):
    displacement = np.zeros((assembler.num_nodes, 2))
    history = []
    factor = 0.0
    previous_factor = None
    previous_displacement = None
    # At the undeformed state the linearized solution is nearly isochoric,
    # while its finite-J error is quadratic in displacement and multiplied by
    # kappa/mu.  Start below that boundary layer, then grow aggressively once
    # a secant predictor is available.
    increment = (
        arguments.initial_load_increment
        if arguments.initial_load_increment is not None
        else min(
            1.0/arguments.load_steps,
            0.05*assembler.material.shear_modulus
            / assembler.material.bulk_modulus))
    initial_increment = increment
    accepted = rejected = 0
    while factor < 1.0-1.0e-14:
        target = min(1.0, factor+increment)
        initial = displacement
        if previous_displacement is not None and factor > previous_factor:
            ratio = (target-factor)/(factor-previous_factor)
            initial = displacement+ratio*(displacement-previous_displacement)

        def print_iteration(item):
            print(
                f"    Newton step={accepted+1:03d} "
                f"lambda={target:.8f} iter={item.iteration:02d} "
                f"|R|={item.residual_norm:.6e} "
                f"|R|/scale={item.relative_residual:.6e} "
                f"|du|/scale={item.increment_norm:.6e} "
                f"alpha={item.step_length:.3e} "
                f"min(J)={item.minimum_jacobian:.8f}",
                flush=True)

        solver = UpdatedLagrangianNewtonSolver(
            assembler, target*external, fixed_dofs=fixed,
            penalty_constraints=penalty,
            options=ULNewtonOptions(
                load_steps=1,
                maximum_iterations=arguments.max_iterations,
                residual_tolerance=arguments.residual_tolerance,
                increment_tolerance=arguments.increment_tolerance),
            iteration_callback=print_iteration)
        try:
            result = solver.solve(initial)
        except RuntimeError:
            increment *= 0.5
            rejected += 1
            if increment < arguments.minimum_load_increment:
                raise RuntimeError(
                    "UL Cook continuation reached the minimum load increment "
                    f"at factor {factor:.12g}")
            print(
                f"  rejected lambda={target:.8f}; retry increment={increment:.3e}",
                flush=True)
            continue
        accepted += 1
        previous_factor = factor
        previous_displacement = displacement.copy()
        displacement = result.displacement_coefficients
        history.extend(replace(
            item, load_step=accepted, load_factor=target)
            for item in result.iterations)
        factor = target
        print(f"  accepted UL step {accepted}: lambda={factor:.8f}", flush=True)
        increment = min(arguments.maximum_load_increment,
                        increment*arguments.load_increment_growth)
    return displacement, tuple(history), accepted, rejected, initial_increment


def triangulation_for(problem, coordinates):
    triangles = []
    for i in range(problem.nx):
        for j in range(problem.ny):
            n00 = problem.grid_node(i, j)
            n10 = problem.grid_node(i+1, j)
            n11 = problem.grid_node(i+1, j+1)
            n01 = problem.grid_node(i, j+1)
            triangles.extend(((n00, n10, n11), (n00, n11, n01)))
    return mtri.Triangulation(
        coordinates[:, 0], coordinates[:, 1], np.asarray(triangles))


def plot_results(
        problem, displacement, integration_coordinates,
        integration_pressure, folder):
    current = problem.nodes+displacement
    triangulation = triangulation_for(problem, current)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fields = (
        (displacement[:, 0], "$u_x$ [mm]"),
        (displacement[:, 1], "$u_y$ [mm]"),
        (np.linalg.norm(displacement, axis=1), "$|u|$ [mm]"),
    )
    for axis, (values, label) in zip(axes, fields):
        contour = axis.tricontourf(triangulation, values, levels=31, cmap="viridis")
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(label)
        figure.colorbar(contour, ax=axis, label=label)
    figure.suptitle("Updated-Lagrangian Cook membrane displacement")
    figure.savefig(folder/"displacement_contours.png", dpi=220)
    plt.close(figure)
    pressure_triangulation = triangulation_for(
        problem, integration_coordinates)
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    contour = axis.tricontourf(
        pressure_triangulation, integration_pressure,
        levels=31, cmap="coolwarm")
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.set_title("Updated-Lagrangian Cauchy pressure at integration points")
    figure.colorbar(contour, ax=axis, label="p = -tr(sigma)/3 [MPa]")
    figure.savefig(folder/"pressure_contour.png", dpi=220)
    plt.close(figure)


def write_history(path, iterations):
    fields = [
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in iterations:
            writer.writerow({field: getattr(item, field) for field in fields})


def solve_case(arguments, nx, ny):
    start = time.time()
    problem = CookMembraneUpdatedGeometry(nx, ny, arguments.horizon_factor)
    shear_modulus = arguments.shear_modulus
    if arguments.poisson_ratio is None:
        bulk_modulus = arguments.bulk_modulus
    else:
        bulk_modulus = (
            2.0*shear_modulus*(1.0+arguments.poisson_ratio)
            /(3.0*(1.0-2.0*arguments.poisson_ratio)))
    poisson_ratio = (
        3.0*bulk_modulus-2.0*shear_modulus
    )/(2.0*(3.0*bulk_modulus+shear_modulus))
    young_modulus = 2.0*shear_modulus*(1.0+poisson_ratio)
    material = UpdatedLagrangianNeoHookean(shear_modulus, bulk_modulus)
    assembler = UpdatedLagrangianRKPMAssembler.from_centered_2d_geometry(
        problem, material,
        stabilization_scale=(0.0 if arguments.method == "NIRKPM"
                             else arguments.stabilization_scale),
        stabilization_mode=METHOD_MODES[arguments.method],
        higher_tangent_step=arguments.higher_tangent_step)
    if arguments.boundary_enforcement == "direct":
        fixed = build_direct_clamp_dofs(problem)
        penalty = None
        penalty_parameter = 0.0
    else:
        fixed = np.empty(0, dtype=int)
        penalty_parameter = arguments.penalty_factor*bulk_modulus
        penalty = build_clamp_penalty(problem, penalty_parameter)
    print(
        f"\nStarting {arguments.method} updated-Lagrangian Cook membrane: "
        f"mesh={nx}x{ny}", flush=True)
    print(
        f"  discretization: cells={nx*ny}, "
        f"coefficient_nodes={(nx+1)*(ny+1)}, "
        f"integration_points={problem.num_nodes}, "
        f"total_dofs={2*problem.num_nodes}, "
        f"constrained_dofs={fixed.size}, "
        f"free_dofs={2*problem.num_nodes-fixed.size}", flush=True)
    print(
        f"  spacing: dx={problem.dx:.6g} mm, dy={problem.dy:.6g} mm, "
        f"horizon={problem.horizon:.6g} mm", flush=True)
    print(
        f"  material: mu={shear_modulus:.6g} MPa, "
        f"kappa={bulk_modulus:.6g} MPa, nu={poisson_ratio:.8f}; "
        f"boundary={arguments.boundary_enforcement}", flush=True)
    external, integrated_load = build_right_traction(problem, arguments.traction)
    coefficients, history, accepted, rejected, initial_increment = solve_adaptively(
        assembler, external, fixed, penalty, arguments)
    displacement = reconstruct_displacement(problem, coefficients)
    jacobian, pressure, cauchy = recover_fields(problem, coefficients, material)
    (
        integration_coordinates,
        integration_displacement,
        integration_jacobian,
        integration_pressure,
        integration_cauchy,
    ) = recover_integration_fields(problem, coefficients, material)
    state = assembler.assemble(coefficients, external_force=external, need_tangent=False)
    tip = problem.grid_node(problem.nx, problem.ny)
    tip_vertical = float(displacement[tip, 1])
    reference_tip = (
        REFERENCE_TIP_DISPLACEMENT
        if arguments.poisson_ratio is None else float("nan"))
    tip_error = (
        100.0*abs(tip_vertical-reference_tip)/reference_tip
        if np.isfinite(reference_tip) else float("nan"))
    clamp_error = float(np.max(np.abs(displacement[boundary_nodes(problem, "left")])))
    material_suffix = (
        "" if arguments.poisson_ratio is None
        else f"-nu{arguments.poisson_ratio:g}")
    folder = arguments.output_root/(
        f"{arguments.method}-UL-Cook-{nx}x{ny}-traction{arguments.traction:g}"
        f"{material_suffix}-{arguments.boundary_enforcement}")
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder/"nodes.txt", problem.nodes)
    np.savetxt(folder/"integration_points.txt", problem.integration_points)
    np.savetxt(folder/"centered_second_moment.txt",
               problem.centered_second_moment.reshape(problem.num_nodes, 4))
    np.savetxt(folder/"disp_coeff.txt", coefficients)
    np.savetxt(folder/"disp.txt", displacement)
    np.savetxt(folder/"jacobian.txt", jacobian)
    np.savetxt(folder/"pressure.txt", pressure)
    np.savetxt(folder/"cauchy_stress.txt", np.column_stack((
        cauchy[:, 0, 0], cauchy[:, 1, 1], cauchy[:, 2, 2], cauchy[:, 0, 1])))
    np.savetxt(folder/"integration_displacement.txt", integration_displacement)
    np.savetxt(folder/"integration_jacobian.txt", integration_jacobian)
    np.savetxt(folder/"integration_pressure.txt", integration_pressure)
    np.savetxt(folder/"integration_cauchy_stress.txt", np.column_stack((
        integration_cauchy[:, 0, 0], integration_cauchy[:, 1, 1],
        integration_cauchy[:, 2, 2], integration_cauchy[:, 0, 1])))
    write_history(folder/"newton_history.csv", history)
    plot_results(
        problem, displacement, integration_coordinates,
        integration_pressure, folder)
    summary = {
        "formulation": "updated_lagrangian_spatial",
        "method": arguments.method,
        "stabilization_mode": METHOD_MODES[arguments.method],
        "boundary_enforcement": arguments.boundary_enforcement,
        "penalty_parameter": penalty_parameter,
        "nx": nx,
        "ny": ny,
        "centered_cell_first_moment_max": float(np.max(
            np.abs(problem.centered_first_moment))),
        "cell_area_total_mm2": float(np.sum(problem.integration_volume)),
        "young_modulus_mpa": young_modulus,
        "poisson_ratio": poisson_ratio,
        "shear_modulus_mpa": shear_modulus,
        "bulk_modulus_mpa": bulk_modulus,
        "traction_n_per_mm": arguments.traction,
        "integrated_vertical_load_n": integrated_load,
        "tip_vertical_displacement_mm": tip_vertical,
        "reference_tip_vertical_displacement_mm": reference_tip,
        "tip_relative_error_percent": tip_error,
        "minimum_jacobian": state.minimum_jacobian,
        "maximum_jacobian": float(np.max(integration_jacobian)),
        "minimum_pressure_mpa": float(np.min(integration_pressure)),
        "maximum_pressure_mpa": float(np.max(integration_pressure)),
        "minimum_reconstructed_nodal_jacobian": float(np.min(jacobian)),
        "maximum_reconstructed_nodal_jacobian": float(np.max(jacobian)),
        "minimum_reconstructed_nodal_pressure_mpa": float(np.min(pressure)),
        "maximum_reconstructed_nodal_pressure_mpa": float(np.max(pressure)),
        "reconstructed_clamp_error_mm": clamp_error,
        "accepted_load_steps": accepted,
        "rejected_load_steps": rejected,
        "initial_load_increment": initial_increment,
        "newton_iterations_recorded": len(history),
        "rkpm_partition_error": problem.rkpm_partition_error,
        "rkpm_linear_reproduction_error": problem.rkpm_linear_reproduction_error,
        "rkpm_gradient_reproduction_error": problem.rkpm_gradient_reproduction_error,
        "maximum_rkpm_moment_condition": float(np.max(
            problem.integration_moment_condition)),
        "elapsed_seconds": time.time()-start,
    }
    with (folder/"run_summary.txt").open("w", encoding="utf-8") as stream:
        for key, value in summary.items():
            stream.write(f"{key} = {value}\n")
    error_text = (
        f"error={tip_error:.4f}%" if np.isfinite(tip_error)
        else "reference error=N/A for this material")
    print(
        f"{arguments.method} UL {nx}x{ny}: uy(C)={tip_vertical:.8f} mm, "
        f"{error_text}, min(J)={state.minimum_jacobian:.8f}")
    print(f"Results: {folder}")
    return summary


def parse_resolutions(value):
    result = []
    for item in value.split(","):
        fields = item.lower().strip().split("x")
        nx, ny = ((int(fields[0]), int(fields[0])) if len(fields) == 1
                  else tuple(map(int, fields)))
        if nx < 2 or ny < 2:
            raise argparse.ArgumentTypeError("resolutions must be at least 2x2")
        result.append((nx, ny))
    return result


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolutions", type=parse_resolutions, default=[(4, 4)])
    parser.add_argument("--method", choices=tuple(METHOD_MODES),
                        default="NSRKPMDEV")
    parser.add_argument("--traction", type=float, default=TRACTION)
    parser.add_argument("--shear-modulus", type=float, default=MU)
    parser.add_argument("--bulk-modulus", type=float, default=KAPPA)
    parser.add_argument(
        "--poisson-ratio", type=float, default=None,
        help="override bulk modulus using this nu while holding shear modulus fixed")
    parser.add_argument("--horizon-factor", type=float, default=2.5)
    parser.add_argument("--stabilization-scale", type=float, default=1.0)
    parser.add_argument("--boundary-enforcement", choices=("direct", "penalty"),
                        default="penalty")
    parser.add_argument("--penalty-factor", type=float, default=1.0e4)
    parser.add_argument("--higher-tangent-step", type=float, default=1.0e-6)
    parser.add_argument("--load-steps", type=int, default=20)
    parser.add_argument(
        "--initial-load-increment", type=float, default=None,
        help="initial continuation increment; default=min(1/load_steps, 0.05*mu/kappa)")
    parser.add_argument("--load-increment-growth", type=float, default=4.0)
    parser.add_argument("--maximum-load-increment", type=float, default=0.1)
    parser.add_argument("--minimum-load-increment", type=float, default=1.0e-8)
    parser.add_argument("--max-iterations", type=int, default=50)
    parser.add_argument("--residual-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--increment-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--output-root", type=Path,
                        default=SCRIPT_DIR/"results_updated_lagrangian")
    return parser


def main():
    arguments = argument_parser().parse_args()
    if arguments.load_steps <= 0:
        raise ValueError("load_steps must be positive")
    if arguments.penalty_factor <= 0.0:
        raise ValueError("penalty_factor must be positive")
    if arguments.shear_modulus <= 0.0 or arguments.bulk_modulus <= 0.0:
        raise ValueError("material moduli must be positive")
    if (arguments.poisson_ratio is not None
            and not -1.0 < arguments.poisson_ratio < 0.5):
        raise ValueError("poisson_ratio must lie in (-1,0.5)")
    if arguments.minimum_load_increment <= 0.0:
        raise ValueError("minimum_load_increment must be positive")
    if (arguments.initial_load_increment is not None
            and not 0.0 < arguments.initial_load_increment <= 1.0):
        raise ValueError("initial_load_increment must lie in (0,1]")
    summaries = [solve_case(arguments, nx, ny) for nx, ny in arguments.resolutions]
    if len(summaries) > 1:
        arguments.output_root.mkdir(parents=True, exist_ok=True)
        material_suffix = (
            "" if arguments.poisson_ratio is None
            else f"-nu{arguments.poisson_ratio:g}")
        boundary_suffix = (
            "" if arguments.poisson_ratio is None
            else f"-{arguments.boundary_enforcement}")
        path = arguments.output_root/(
            f"{arguments.method}-UL-Cook-convergence"
            f"{material_suffix}{boundary_suffix}.csv")
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        print(f"Convergence summary: {path}")


if __name__ == "__main__":
    main()
