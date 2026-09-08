"""Integration-consistency and polynomial patch tests for NSRKPMDEV.

Two related checks are performed:

1. Weighted integration-by-parts constraints for monomials up to degree n-1.
2. A manufactured n-th degree displacement patch solved by NSRKPMDEV.

NSRKPMDEV currently supports n=1 and n=2 RKPM bases.  Use ``--strict`` when
the script is called by an automated test runner and should return a non-zero
exit status if any tolerance is violated.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import scipy.spatial

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from approximation import meshfree as ns


@dataclass(frozen=True)
class PatchResult:
    degree: int
    spacing: float
    reproduction_error: float
    consistency_absolute: float
    consistency_relative: float
    displacement_l2: float
    displacement_relative_l2: float
    displacement_max: float
    solver_relative_residual: float
    passed: bool


def polynomial_coefficients(degree: int) -> dict[tuple[int, int], np.ndarray]:
    """Return deterministic coefficients for a complete vector polynomial."""
    coefficients = {
        (0, 0): np.array([0.11, -0.07]),
        (1, 0): np.array([0.37, 0.19]),
        (0, 1): np.array([-0.23, 0.41]),
    }
    if degree >= 2:
        coefficients.update({
            (2, 0): np.array([0.13, -0.08]),
            (1, 1): np.array([-0.17, 0.14]),
            (0, 2): np.array([0.09, 0.12]),
        })
    return coefficients


def derivative_factor(power: int, derivative: int) -> float:
    """Return power!/(power-derivative)! or zero if over-differentiated."""
    if derivative > power:
        return 0.0
    factor = 1.0
    for value in range(power-derivative+1, power+1):
        factor *= value
    return factor


def evaluate_polynomial(
    points: np.ndarray,
    coefficients: dict[tuple[int, int], np.ndarray],
    derivative_x: int = 0,
    derivative_y: int = 0,
) -> np.ndarray:
    """Evaluate a vector polynomial or one of its spatial derivatives."""
    points = np.atleast_2d(points)
    values = np.zeros((points.shape[0], 2))
    x_coordinate = points[:, 0]
    y_coordinate = points[:, 1]
    for (power_x, power_y), vector_coefficient in coefficients.items():
        factor_x = derivative_factor(power_x, derivative_x)
        factor_y = derivative_factor(power_y, derivative_y)
        if factor_x == 0.0 or factor_y == 0.0:
            continue
        monomial = (
            factor_x * factor_y
            * x_coordinate**(power_x-derivative_x)
            * y_coordinate**(power_y-derivative_y)
        )
        values += monomial[:, None] * vector_coefficient
    return values


def plane_strain_matrix(young_modulus: float, poisson_ratio: float) -> np.ndarray:
    """Return the plane-strain elasticity matrix in engineering-shear form."""
    shear = young_modulus/(2.0*(1.0+poisson_ratio))
    bulk = young_modulus/(3.0*(1.0-2.0*poisson_ratio))
    lamda = bulk-2.0*shear/3.0
    return np.array([
        [lamda+2.0*shear, lamda, 0.0],
        [lamda, lamda+2.0*shear, 0.0],
        [0.0, 0.0, shear],
    ])


def manufactured_body_force(
    points: np.ndarray,
    coefficients: dict[tuple[int, int], np.ndarray],
    elasticity: np.ndarray,
) -> np.ndarray:
    """Evaluate b=-div(sigma) for the polynomial displacement field."""
    displacement_xx = evaluate_polynomial(points, coefficients, 2, 0)
    displacement_xy = evaluate_polynomial(points, coefficients, 1, 1)
    displacement_yy = evaluate_polynomial(points, coefficients, 0, 2)

    strain_derivative_x = np.column_stack((
        displacement_xx[:, 0],
        displacement_xy[:, 1],
        displacement_xy[:, 0]+displacement_xx[:, 1],
    ))
    strain_derivative_y = np.column_stack((
        displacement_xy[:, 0],
        displacement_yy[:, 1],
        displacement_yy[:, 0]+displacement_xy[:, 1],
    ))
    stress_derivative_x = strain_derivative_x @ elasticity.T
    stress_derivative_y = strain_derivative_y @ elasticity.T
    return -np.column_stack((
        stress_derivative_x[:, 0]+stress_derivative_y[:, 2],
        stress_derivative_x[:, 2]+stress_derivative_y[:, 1],
    ))


def boundary_polygons(extent: float, spacing: float, ghost_layers: int) -> np.ndarray:
    """Construct the four boundary strips used by the manufactured example."""
    outer = extent+ghost_layers*spacing
    return np.array([
        [(-outer, -outer), (-extent, -outer), (-extent, outer),
         (-outer, outer), (-outer, -outer)],
        [(extent, -outer), (outer, -outer), (outer, outer),
         (extent, outer), (extent, -outer)],
        [(-outer, -outer), (outer, -outer), (outer, -extent),
         (-outer, -extent), (-outer, -outer)],
        [(-outer, extent), (outer, extent), (outer, outer),
         (-outer, outer), (-outer, extent)],
    ], dtype=float)


def create_problem(degree: int, spacing: float, extent: float) -> ns.NSRKPMDEV:
    """Create a uniform NSRKPMDEV patch-test problem."""
    ghost_layers = degree+1
    horizon_factor = 2.01 if degree == 1 else 2.51
    boundary_coordinates = np.tile(np.array([0, 1]), (4, 1))
    return ns.NSRKPMDEV(
        square_length_x_negative=extent,
        square_length_x_positive=extent,
        square_length_y_negative=extent,
        square_length_y_positive=extent,
        base_grid_spacing_x=spacing,
        base_grid_spacing_y=spacing,
        Num_refinement=0,
        horizon=horizon_factor*spacing,
        Num_fictitious_layers_in_x_negative=ghost_layers,
        Num_fictitious_layers_in_x_positive=ghost_layers,
        Num_fictitious_layers_in_y_negative=ghost_layers,
        Num_fictitious_layers_in_y_positive=ghost_layers,
        Grid_perturbation_scale=0.0,
        Young_modulus=1.0e5,
        Poisson_ratio=0.3,
        Exact_problem_info=('sinusoidal', np.array([1.0])),
        Influence_function='B-spline',
        Max_possible_neighbors=400,
        List_of_vertices_for_bc=boundary_polygons(extent, spacing, ghost_layers),
        List_of_coordinates_for_bc=boundary_coordinates,
        Convergence_criterion=1.0e-10,
        Max_solver_iterations=1,
        order_of_accuracy=degree,
        Steps_btw_jacobian_eval=1,
        Use_linearized_model=True,
        Stabilization_scale=1.0,
    )


def monomial_exponents(maximum_degree: int) -> list[tuple[int, int]]:
    """List all two-dimensional monomials through maximum_degree."""
    exponents = []
    for total_degree in range(maximum_degree+1):
        for power_x in range(total_degree, -1, -1):
            exponents.append((power_x, total_degree-power_x))
    return exponents


def scalar_monomial(
    points: np.ndarray,
    exponent: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate m and grad(m) for one scalar monomial."""
    points = np.atleast_2d(points)
    power_x, power_y = exponent
    x_coordinate = points[:, 0]
    y_coordinate = points[:, 1]
    value = x_coordinate**power_x*y_coordinate**power_y
    gradient = np.zeros((points.shape[0], 2))
    if power_x > 0:
        gradient[:, 0] = power_x*x_coordinate**(power_x-1)*y_coordinate**power_y
    if power_y > 0:
        gradient[:, 1] = power_y*x_coordinate**power_x*y_coordinate**(power_y-1)
    return value, gradient


def boundary_quadrature(extent: float, spacing: float, gauss_order: int):
    """Yield points, weights, and normals on a composite square boundary."""
    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(gauss_order)
    segment_count = max(1, int(np.ceil(2.0*extent/spacing)))
    segment_edges = np.linspace(-extent, extent, segment_count+1)
    edges = (
        (0, -extent, np.array([0.0, -1.0])),
        (0, extent, np.array([0.0, 1.0])),
        (1, -extent, np.array([-1.0, 0.0])),
        (1, extent, np.array([1.0, 0.0])),
    )
    for tangent_axis, fixed_coordinate, normal in edges:
        normal_axis = 1-tangent_axis
        for segment_start, segment_end in zip(segment_edges[:-1], segment_edges[1:]):
            midpoint = 0.5*(segment_start+segment_end)
            half_length = 0.5*(segment_end-segment_start)
            tangent_coordinates = midpoint+half_length*gauss_points
            points = np.empty((gauss_order, 2))
            points[:, tangent_axis] = tangent_coordinates
            points[:, normal_axis] = fixed_coordinate
            yield points, half_length*gauss_weights, normal


def integration_consistency_residual(
    problem: ns.NSRKPMDEV,
    degree: int,
    extent: float,
    spacing: float,
    gauss_order: int,
) -> tuple[float, float]:
    """Check discrete integration by parts through polynomial degree n-1.

    For every RKPM shape function N_I, monomial m, and direction a, check

        sum_L V_L [m grad(N_I) + N_I grad(m)]_a
        = integral_boundary N_I m n_a dGamma.
    """
    exponents = monomial_exponents(degree-1)
    number_of_monomials = len(exponents)
    number_of_nodes = problem.num_nodes
    domain = np.zeros((number_of_monomials, number_of_nodes, 2))
    boundary = np.zeros_like(domain)

    for integration_node in problem.integration_node_ind:
        point = problem.nodes[integration_node:integration_node+1]
        support = problem.rkpm_supports[integration_node]
        shape = problem.rkpm_shape[integration_node]
        gradient = problem.rkpm_gradient[integration_node]
        volume = problem.integration_volume[integration_node]
        for monomial_index, exponent in enumerate(exponents):
            value, monomial_gradient = scalar_monomial(point, exponent)
            contribution = volume*(
                value[0]*gradient+shape[:, None]*monomial_gradient[0]
            )
            np.add.at(domain[monomial_index], support, contribution)

    tree = scipy.spatial.cKDTree(problem.nodes)
    for points, weights, normal in boundary_quadrature(extent, spacing, gauss_order):
        for point, weight in zip(points, weights):
            support = np.asarray(
                tree.query_ball_point(point, problem.horizon*(1.0+1.0e-12)),
                dtype=int,
            )
            relative_position = problem.nodes[support]-point
            kernel = problem._kernel_with_derivatives(relative_position)[0]
            support = support[kernel > 1.0e-14]
            shape = problem._rkpm_shape_at(point, support)[0]
            for monomial_index, exponent in enumerate(exponents):
                value = scalar_monomial(point[None, :], exponent)[0][0]
                contribution = weight*value*shape[:, None]*normal[None, :]
                np.add.at(boundary[monomial_index], support, contribution)

    residual = domain-boundary
    absolute = float(np.max(np.abs(residual)))
    scale = max(np.linalg.norm(domain), np.linalg.norm(boundary), 1.0e-30)
    relative = float(np.linalg.norm(residual)/scale)
    return absolute, relative


def run_patch_test(args: argparse.Namespace) -> PatchResult:
    """Build, solve, and assess one polynomial patch."""
    problem = create_problem(args.degree, args.spacing, args.extent)
    problem.setup_problem()

    coefficients = polynomial_coefficients(args.degree)
    exact_displacement = evaluate_polynomial(problem.nodes, coefficients)
    elasticity = plane_strain_matrix(problem.young_modulus, problem.poisson_ratio)
    problem.disp_ex = exact_displacement
    problem.body_force = manufactured_body_force(problem.nodes, coefficients, elasticity)
    problem.assemble_system()

    reproduction_error = 0.0
    for node in range(problem.num_nodes):
        support = problem.rkpm_supports[node]
        reproduced = problem.rkpm_shape[node] @ exact_displacement[support]
        reproduction_error = max(
            reproduction_error,
            float(np.max(np.abs(reproduced-exact_displacement[node]))),
        )

    consistency_absolute, consistency_relative = integration_consistency_residual(
        problem,
        args.degree,
        args.extent,
        args.spacing,
        args.gauss_order,
    )

    problem.solve()
    physical_nodes = problem.integration_node_ind
    error = problem.disp_eval[physical_nodes]-exact_displacement[physical_nodes]
    volumes = problem.integration_volume[physical_nodes]
    displacement_l2 = float(np.sqrt(np.sum(np.sum(error*error, axis=1)*volumes)))
    exact_l2 = float(np.sqrt(np.sum(
        np.sum(exact_displacement[physical_nodes]**2, axis=1)*volumes
    )))
    relative_l2 = displacement_l2/max(exact_l2, 1.0e-30)
    maximum_error = float(np.max(np.abs(error)))

    passed = (
        reproduction_error <= args.reproduction_tolerance
        and consistency_relative <= args.consistency_tolerance
        and relative_l2 <= args.patch_tolerance
        and problem.relative_residual_norm <= args.solver_tolerance
    )
    return PatchResult(
        degree=args.degree,
        spacing=args.spacing,
        reproduction_error=reproduction_error,
        consistency_absolute=consistency_absolute,
        consistency_relative=consistency_relative,
        displacement_l2=displacement_l2,
        displacement_relative_l2=relative_l2,
        displacement_max=maximum_error,
        solver_relative_residual=float(problem.relative_residual_norm),
        passed=passed,
    )


def print_report(result: PatchResult) -> None:
    """Print a compact, machine-readable patch-test report."""
    print("\nNSRKPMDEV polynomial patch test")
    print(f"Polynomial/RKPM degree       : {result.degree}")
    print(f"Particle spacing h           : {result.spacing:.8e}")
    print(f"Polynomial reproduction max  : {result.reproduction_error:.8e}")
    print(f"Integration constraint max   : {result.consistency_absolute:.8e}")
    print(f"Integration constraint rel   : {result.consistency_relative:.8e}")
    print(f"Patch displacement L2        : {result.displacement_l2:.8e}")
    print(f"Patch displacement relative  : {result.displacement_relative_l2:.8e}")
    print(f"Patch displacement max       : {result.displacement_max:.8e}")
    print(f"Linear solver relative resid : {result.solver_relative_residual:.8e}")
    print(f"PATCH TEST STATUS             : {'PASS' if result.passed else 'FAIL'}")


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check NSRKPMDEV integration consistency with an n-th degree patch."
    )
    parser.add_argument("--degree", type=int, choices=(1, 2), default=1,
                        help="Polynomial and RKPM basis degree (default: 1).")
    parser.add_argument("--spacing", type=float, default=0.25,
                        help="Uniform particle spacing (default: 0.25).")
    parser.add_argument("--extent", type=float, default=1.0,
                        help="Square domain half-width (default: 1.0).")
    parser.add_argument("--gauss-order", type=int, default=8,
                        help="Gauss points per boundary segment (default: 8).")
    parser.add_argument("--reproduction-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--consistency-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--patch-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--solver-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--strict", action="store_true",
                        help="Return exit status 1 when the patch test fails.")
    return parser


def main() -> None:
    args = argument_parser().parse_args()
    if args.spacing <= 0.0 or args.extent <= 0.0:
        raise ValueError("spacing and extent must be positive")
    result = run_patch_test(args)
    print_report(result)
    if args.strict and not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
