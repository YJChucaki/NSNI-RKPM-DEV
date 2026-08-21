"""Compare NIRKPM, NSRKPM and NSRKPMDEV on the Chen et al. Poisson test.

The scalar problem is -Laplacian(u) = sin(pi*x) sin(pi*y) on [-1, 1]^2
with homogeneous essential boundary conditions.  The RK approximation uses
the existing linear RKPM basis and analytical shape-function gradients.  The
Galerkin system is integrated only at RK nodes.  NSRKPM adds the nodal-cell
Taylor terms formed from exact RKPM Hessians and cell moments.  A scalar
Poisson operator has no volumetric/deviatoric material split, so NSRKPMDEV is
mathematically identical to NSRKPM in this benchmark.  Error norms are
evaluated by independent tensor-product Gauss quadrature over background cells.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.spatial
from numpy.polynomial.legendre import leggauss
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import spsolve


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR / "sin-cos"))

from nsrkpmdev import NSRKPMDEV


GRID_SIZES = (6, 11, 21, 41)
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
SUPPORT_FACTOR = 1.75
DEFAULT_GAUSS_ORDER = 8
DEFAULT_PENALTY_FACTOR = 1.0e4
REFERENCE_L2_RATE = 2.01
REFERENCE_H1_RATE = 1.06


class PaperTensorProductRKPM(NSRKPMDEV):
    """Chen-group tensor-product cubic B-spline RK kernel."""

    @staticmethod
    def _one_dimensional_spline(z: np.ndarray):
        value = np.zeros_like(z)
        derivative = np.zeros_like(z)
        second = np.zeros_like(z)
        first_piece = (z >= 0.0) & (z <= 0.5)
        second_piece = (z > 0.5) & (z <= 1.0+1.0e-12)
        value[first_piece] = (
            2.0/3.0-4.0*z[first_piece]**2+4.0*z[first_piece]**3)
        derivative[first_piece] = (
            -8.0*z[first_piece]+12.0*z[first_piece]**2)
        second[first_piece] = -8.0+24.0*z[first_piece]
        value[second_piece] = (
            4.0/3.0-4.0*z[second_piece]+4.0*z[second_piece]**2
            -4.0/3.0*z[second_piece]**3)
        derivative[second_piece] = (
            -4.0+8.0*z[second_piece]-4.0*z[second_piece]**2)
        second[second_piece] = 8.0-8.0*z[second_piece]
        return value, derivative, second

    def _kernel_with_derivatives(self, relative_position):
        support = self.horizon
        z = np.abs(relative_position)/support
        wx, dwx_z, ddwx_z = self._one_dimensional_spline(z[:, 0])
        wy, dwy_z, ddwy_z = self._one_dimensional_spline(z[:, 1])
        sign_x = np.sign(relative_position[:, 0])
        sign_y = np.sign(relative_position[:, 1])
        dwx = -sign_x*dwx_z/support
        dwy = -sign_y*dwy_z/support
        ddwx = ddwx_z/support**2
        ddwy = ddwy_z/support**2
        weight = wx*wy
        gradient = np.column_stack((dwx*wy, wx*dwy))
        hessian = np.zeros((relative_position.shape[0], 2, 2))
        hessian[:, 0, 0] = ddwx*wy
        hessian[:, 1, 1] = wx*ddwy
        hessian[:, 0, 1] = dwx*dwy
        hessian[:, 1, 0] = hessian[:, 0, 1]
        return weight, gradient, hessian


def exact_solution(points: np.ndarray) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    return np.sin(np.pi*x)*np.sin(np.pi*y)/(2.0*np.pi**2)


def exact_gradient(points: np.ndarray) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    return np.column_stack((
        np.cos(np.pi*x)*np.sin(np.pi*y)/(2.0*np.pi),
        np.sin(np.pi*x)*np.cos(np.pi*y)/(2.0*np.pi),
    ))


def source(points: np.ndarray) -> np.ndarray:
    return np.sin(np.pi*points[:, 0])*np.sin(np.pi*points[:, 1])


def midpoint_nodal_cells(
        nodes: np.ndarray, h: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return area and normalized moments of clipped midpoint cells.

    Moments are taken about each RK node.  Boundary cells are half cells and
    corner cells are quarter cells, so their normalized first moments are not
    zero.  These are the moments used by the explicit NSNI Taylor terms.
    """
    areas = np.empty(nodes.shape[0])
    first = np.empty((nodes.shape[0], 2))
    second = np.empty((nodes.shape[0], 2, 2))
    for index, point in enumerate(nodes):
        xa = max(-1.0, point[0]-0.5*h)
        xb = min(1.0, point[0]+0.5*h)
        ya = max(-1.0, point[1]-0.5*h)
        yb = min(1.0, point[1]+0.5*h)
        width = xb-xa
        height = yb-ya
        areas[index] = width*height
        first[index] = (
            0.5*(xa+xb)-point[0],
            0.5*(ya+yb)-point[1],
        )
        second[index, 0, 0] = (
            (xb-point[0])**3-(xa-point[0])**3)/(3.0*width)
        second[index, 1, 1] = (
            (yb-point[1])**3-(ya-point[1])**3)/(3.0*height)
        second[index, 0, 1] = first[index, 0]*first[index, 1]
        second[index, 1, 0] = second[index, 0, 1]
    return areas, first, second


def midpoint_nodal_areas(nodes: np.ndarray, h: float) -> np.ndarray:
    """Backward-compatible area-only view of :func:`midpoint_nodal_cells`."""
    return midpoint_nodal_cells(nodes, h)[0]


@dataclass
class ErrorNorms:
    l2_absolute: float
    h1_absolute: float
    l2_relative: float
    h1_relative: float


class ScalarDNIRKPM:
    """Scalar Poisson discretization for DNI and NSNI-stabilized RKPM."""

    def __init__(self, grid_size: int, support_factor: float = SUPPORT_FACTOR,
                 kernel: str = "paper-tensor-product",
                 method: str = "NIRKPM"):
        if grid_size < 3:
            raise ValueError("grid_size must be at least 3")
        if support_factor <= 0.0:
            raise ValueError("support_factor must be positive")
        self.grid_size = int(grid_size)
        self.h = 2.0/(self.grid_size-1)
        self.support_factor = float(support_factor)
        self.method = method.upper()
        if self.method not in METHODS:
            raise ValueError(f"Unsupported method: {method}")
        if kernel not in ("paper-tensor-product", "existing-radial"):
            raise ValueError(f"Unsupported kernel: {kernel}")
        self.kernel = kernel
        rk_class = (PaperTensorProductRKPM
                    if kernel == "paper-tensor-product" else NSRKPMDEV)
        self.rk = rk_class(
            square_length_x_negative=1.0,
            square_length_x_positive=1.0,
            square_length_y_negative=1.0,
            square_length_y_positive=1.0,
            base_grid_spacing_x=self.h,
            base_grid_spacing_y=self.h,
            Num_refinement=0,
            horizon=self.support_factor*self.h,
            Num_fictitious_layers_in_x_negative=0,
            Num_fictitious_layers_in_x_positive=0,
            Num_fictitious_layers_in_y_negative=0,
            Num_fictitious_layers_in_y_positive=0,
            Grid_perturbation_scale=0.0,
            Young_modulus=1.0,
            Poisson_ratio=0.3,
            Exact_problem_info=("sinusoidal", np.array([1.0])),
            Influence_function="B-spline",
            Max_possible_neighbors=100,
            order_of_accuracy=1,
            Stabilization_scale=0.0,
            Gradient_mode="explicit",
        )
        self.coefficients: np.ndarray | None = None

    def setup(self) -> None:
        self.rk.create_grid()
        self.rk.initialize_nodal_data()
        if self.rk.num_nodes != self.grid_size**2:
            raise RuntimeError(
                f"Expected {self.grid_size**2} nodes, got {self.rk.num_nodes}")
        self.nodes = self.rk.nodes
        (self.areas, self.first_moments,
         self.second_moments) = midpoint_nodal_cells(self.nodes, self.h)
        # RK particle volumes remain uniform.  The half/quarter boundary areas
        # are quadrature weights only and must not alter the RK moment matrix.
        self.rk.vol[:] = self.h*self.h
        self.tree = scipy.spatial.cKDTree(self.nodes)
        self._compute_nodal_shapes()
        self.boundary_mask = (
            np.isclose(np.abs(self.nodes[:, 0]), 1.0, atol=1.0e-12)
            | np.isclose(np.abs(self.nodes[:, 1]), 1.0, atol=1.0e-12))
        self._assemble()

    def _support_at(self, point: np.ndarray) -> np.ndarray:
        query_radius = self.rk.horizon
        if self.kernel == "paper-tensor-product":
            query_radius *= np.sqrt(2.0)
        support = np.asarray(self.tree.query_ball_point(
            point, query_radius*(1.0+1.0e-12)), dtype=int)
        relative = self.nodes[support]-point
        weights = self.rk._kernel_with_derivatives(relative)[0]
        return support[weights > 1.0e-14]

    def _compute_nodal_shapes(self) -> None:
        self.rk.rkpm_exponents = self.rk._monomial_exponents(1)
        self.rk.rkpm_supports = []
        self.rk.rkpm_shape = []
        self.rk.rkpm_gradient = []
        self.rk.rkpm_hessian = []
        conditions = []
        partition_error = 0.0
        linear_error = 0.0
        gradient_error = 0.0
        for point in self.nodes:
            support = self._support_at(point)
            (shape, gradient, hessian, _implicit_gradient,
             condition) = self.rk._rkpm_shape_at(point, support)
            self.rk.rkpm_supports.append(support)
            self.rk.rkpm_shape.append(shape)
            self.rk.rkpm_gradient.append(gradient)
            self.rk.rkpm_hessian.append(hessian)
            conditions.append(condition)
            partition_error = max(partition_error, abs(np.sum(shape)-1.0))
            linear_error = max(linear_error, np.max(np.abs(
                shape @ self.nodes[support]-point)))
            gradient_error = max(gradient_error, np.max(np.abs(
                self.nodes[support].T @ gradient-np.eye(2))))
        self.rk.rkpm_moment_condition = np.asarray(conditions)
        self.rk.rkpm_partition_error = partition_error
        self.rk.rkpm_linear_reproduction_error = linear_error
        self.rk.rkpm_gradient_reproduction_error = gradient_error

    def shape_gradient_at(
            self, point: np.ndarray, support: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Evaluate the existing analytical RKPM shape and first derivative."""
        point = np.asarray(point, dtype=float)
        if support is None:
            support = self._support_at(point)
        relative = self.nodes[support]-point
        p, dp, _ = self.rk._polynomial_basis(relative)
        weight, dweight, _ = self.rk._kernel_with_derivatives(relative)
        volume = self.rk.vol[support]
        weighted_volume = weight*volume
        moment = np.einsum("i,ik,il->kl", weighted_volume, p, p)
        condition = float(np.linalg.cond(moment))
        if not np.isfinite(condition) or condition > 1.0e14:
            raise np.linalg.LinAlgError(
                f"Ill-conditioned RK moment at {point}: {condition:.3e}")
        inverse = np.linalg.inv(moment)
        basis_size = p.shape[1]
        dmoment = np.empty((2, basis_size, basis_size))
        for direction in range(2):
            dmoment[direction] = (
                np.einsum("i,ik,il->kl", volume*dweight[:, direction], p, p)
                + np.einsum(
                    "i,ik,il->kl", weighted_volume, dp[:, :, direction], p)
                + np.einsum(
                    "i,ik,il->kl", weighted_volume, p, dp[:, :, direction]))
        dinverse = np.array([
            -inverse @ dmoment[direction] @ inverse for direction in range(2)])
        selector = np.zeros(basis_size)
        selector[0] = 1.0
        row = selector @ inverse
        drow = np.array([selector @ dinverse[d] for d in range(2)])
        row_p = p @ row
        shape = volume*weight*row_p
        gradient = np.empty((support.size, 2))
        for direction in range(2):
            gradient[:, direction] = volume*(
                weight*(p @ drow[direction] + dp[:, :, direction] @ row)
                + dweight[:, direction]*row_p)
        return support, shape, gradient, condition

    def _assemble(self) -> None:
        rows: list[int] = []
        columns: list[int] = []
        base_values: list[float] = []
        stabilization_values: list[float] = []
        force = np.zeros(self.nodes.shape[0])
        source_at_nodes = source(self.nodes)
        for node, volume in enumerate(self.areas):
            support = self.rk.rkpm_supports[node]
            shape = self.rk.rkpm_shape[node]
            gradient = self.rk.rkpm_gradient[node]
            hessian = self.rk.rkpm_hessian[node]
            local_base = volume*(gradient @ gradient.T)
            stabilization = np.zeros_like(local_base)
            for a in range(2):
                gradient_derivative_a = hessian[:, :, a]
                stabilization += self.first_moments[node, a]*(
                    gradient_derivative_a @ gradient.T
                    + gradient @ gradient_derivative_a.T)
                for b in range(2):
                    gradient_derivative_b = hessian[:, :, b]
                    stabilization += self.second_moments[node, a, b]*(
                        gradient_derivative_a @ gradient_derivative_b.T)
            local_stabilization = volume*stabilization
            rows.extend(np.repeat(support, support.size))
            columns.extend(np.tile(support, support.size))
            base_values.extend(local_base.ravel())
            stabilization_values.extend(local_stabilization.ravel())
            force[support] += volume*shape*source_at_nodes[node]
        size = self.nodes.shape[0]
        self.base_stiffness = coo_matrix(
            (base_values, (rows, columns)), shape=(size, size)).tocsr()
        self.base_stiffness = 0.5*(
            self.base_stiffness+self.base_stiffness.T)
        self.stabilization_stiffness = coo_matrix(
            (stabilization_values, (rows, columns)),
            shape=(size, size)).tocsr()
        self.stabilization_stiffness = 0.5*(
            self.stabilization_stiffness+self.stabilization_stiffness.T)
        self.stiffness = self.base_stiffness.copy()
        if self.method != "NIRKPM":
            self.stiffness = self.stiffness+self.stabilization_stiffness
        self.force = force

    def _boundary_constraint(self):
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        boundary_nodes = np.flatnonzero(self.boundary_mask)
        for row, node in enumerate(boundary_nodes):
            support = self.rk.rkpm_supports[node]
            shape = self.rk.rkpm_shape[node]
            rows.extend(np.full(support.size, row, dtype=int))
            columns.extend(support)
            values.extend(shape)
        return coo_matrix(
            (values, (rows, columns)),
            shape=(boundary_nodes.size, self.nodes.shape[0])).tocsr()

    def solve_lagrange(self) -> None:
        """Enforce reconstructed boundary values with Lagrange multipliers."""
        constraint = self._boundary_constraint()
        matrix = bmat([
            [self.stiffness, constraint.T],
            [constraint, None],
        ], format="csr")
        rhs = np.concatenate((self.force, np.zeros(constraint.shape[0])))
        solution = spsolve(matrix, rhs)
        self.coefficients = solution[:self.nodes.shape[0]]
        self.multipliers = solution[self.nodes.shape[0]:]
        equilibrium = (
            self.stiffness @ self.coefficients-self.force
            + constraint.T @ self.multipliers)
        constraint_residual = constraint @ self.coefficients
        self.relative_residual = np.sqrt(
            np.dot(equilibrium, equilibrium)
            + np.dot(constraint_residual, constraint_residual)
        )/max(np.linalg.norm(rhs), 1.0)
        self.boundary_reconstruction_error = float(
            np.max(np.abs(constraint_residual)))
        self.boundary_enforcement = "lagrange"
        self.penalty_parameter = None

    def solve_penalty(self, penalty_parameter: float) -> None:
        """Enforce ``C q = 0`` through ``K + alpha C.T C``."""
        penalty_parameter = float(penalty_parameter)
        if not np.isfinite(penalty_parameter) or penalty_parameter <= 0.0:
            raise ValueError("penalty_parameter must be positive and finite")
        constraint = self._boundary_constraint()
        matrix = self.stiffness + penalty_parameter*(constraint.T @ constraint)
        self.coefficients = spsolve(matrix.tocsr(), self.force)
        constraint_residual = constraint @ self.coefficients
        equilibrium = (
            self.stiffness @ self.coefficients-self.force
            + penalty_parameter*(constraint.T @ constraint_residual))
        self.relative_residual = np.linalg.norm(equilibrium)/max(
            np.linalg.norm(self.force), 1.0)
        self.boundary_reconstruction_error = float(
            np.max(np.abs(constraint_residual)))
        self.boundary_enforcement = "penalty"
        self.penalty_parameter = penalty_parameter

    def solve(self, boundary_enforcement: str = "penalty",
              penalty_parameter: float = DEFAULT_PENALTY_FACTOR) -> None:
        """Solve using penalty enforcement by default, or exact multipliers."""
        if boundary_enforcement == "penalty":
            self.solve_penalty(penalty_parameter)
        elif boundary_enforcement == "lagrange":
            self.solve_lagrange()
        else:
            raise ValueError(
                f"Unsupported boundary enforcement: {boundary_enforcement}")

    def evaluate(self, point: np.ndarray) -> tuple[float, np.ndarray, float]:
        if self.coefficients is None:
            raise RuntimeError("Call solve() before evaluate().")
        support, shape, gradient, condition = self.shape_gradient_at(point)
        coefficients = self.coefficients[support]
        return float(shape @ coefficients), coefficients @ gradient, condition

    def error_norms(self, gauss_order: int) -> ErrorNorms:
        """Integrate absolute and relative errors independently of nodal integration."""
        if gauss_order < 1:
            raise ValueError("gauss_order must be positive")
        abscissae, weights = leggauss(gauss_order)
        coordinates = np.linspace(-1.0, 1.0, self.grid_size)
        l2_squared = 0.0
        h1_squared = 0.0
        exact_l2_squared = 0.0
        exact_h1_squared = 0.0
        max_condition = 0.0
        for xa, xb in zip(coordinates[:-1], coordinates[1:]):
            x_points = 0.5*(xa+xb)+0.5*(xb-xa)*abscissae
            x_weights = 0.5*(xb-xa)*weights
            for ya, yb in zip(coordinates[:-1], coordinates[1:]):
                y_points = 0.5*(ya+yb)+0.5*(yb-ya)*abscissae
                y_weights = 0.5*(yb-ya)*weights
                for ix, x in enumerate(x_points):
                    for iy, y in enumerate(y_points):
                        point = np.array([x, y])
                        numerical, numerical_gradient, condition = self.evaluate(point)
                        exact = exact_solution(point[None, :])[0]
                        gradient = exact_gradient(point[None, :])[0]
                        quadrature_weight = x_weights[ix]*y_weights[iy]
                        l2_squared += quadrature_weight*(exact-numerical)**2
                        gradient_error = gradient-numerical_gradient
                        h1_squared += quadrature_weight*np.dot(
                            gradient_error, gradient_error)
                        exact_l2_squared += quadrature_weight*exact**2
                        exact_h1_squared += quadrature_weight*np.dot(
                            gradient, gradient)
                        max_condition = max(max_condition, condition)
        self.postprocess_max_moment_condition = max_condition
        l2_absolute = np.sqrt(l2_squared)
        h1_absolute = np.sqrt(h1_squared)
        return ErrorNorms(
            l2_absolute=l2_absolute,
            h1_absolute=h1_absolute,
            l2_relative=l2_absolute/np.sqrt(exact_l2_squared),
            h1_relative=h1_absolute/np.sqrt(exact_h1_squared),
        )

    def diagnostics(self) -> dict[str, float]:
        return {
            "nodal_area_sum": float(np.sum(self.areas)),
            "nodal_area_sum_error": float(abs(np.sum(self.areas)-4.0)),
            "method": self.method,
            "partition_error": float(self.rk.rkpm_partition_error),
            "linear_reproduction_error": float(
                self.rk.rkpm_linear_reproduction_error),
            "gradient_reproduction_error": float(
                self.rk.rkpm_gradient_reproduction_error),
            "max_nodal_moment_condition": float(
                np.max(self.rk.rkpm_moment_condition)),
            "relative_solver_residual": float(self.relative_residual),
            "boundary_reconstruction_error": float(
                self.boundary_reconstruction_error),
            "boundary_enforcement": self.boundary_enforcement,
            "penalty_parameter": self.penalty_parameter,
        }


def adjacent_rates(errors: np.ndarray) -> np.ndarray:
    rates = np.full(errors.shape, np.nan)
    rates[1:] = np.log(errors[:-1]/errors[1:])/np.log(2.0)
    return rates


def write_results(output_dir: Path, rows: list[dict], parameters: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with (output_dir / "convergence.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "run_parameters.json").open(
            "w", encoding="utf-8") as stream:
        json.dump(parameters, stream, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chen-Hillman-Ruter 2013 uniform-node DNI Poisson test")
    parser.add_argument("--grid-sizes", type=int, nargs="+",
                        default=list(GRID_SIZES))
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=list(METHODS))
    parser.add_argument("--support-factor", type=float,
                        default=SUPPORT_FACTOR)
    parser.add_argument("--kernel",
                        choices=("paper-tensor-product", "existing-radial"),
                        default="paper-tensor-product",
                        help="RK kernel (default: tensor-product square support)")
    parser.add_argument("--gauss-order", type=int,
                        default=DEFAULT_GAUSS_ORDER)
    parser.add_argument("--verify-gauss-order", type=int, default=10,
                        help="Second error quadrature on the finest grid; 0 disables")
    parser.add_argument("--boundary-enforcement",
                        choices=("penalty", "lagrange"), default="penalty")
    parser.add_argument("--penalty-factor", type=float,
                        default=DEFAULT_PENALTY_FACTOR,
                        help="alpha for scalar diffusion coefficient k=1")
    parser.add_argument("--output-dir", type=Path,
                        default=(SCRIPT_DIR
                                 / "results_three_methods_square_support_penalty"))
    args = parser.parse_args()
    grid_sizes = sorted(set(args.grid_sizes))
    if args.support_factor <= 0.0:
        raise ValueError("support factor must be positive")
    if args.penalty_factor <= 0.0:
        raise ValueError("penalty factor must be positive")

    records: list[dict] = []
    diagnostics: dict[str, dict] = {}
    finest_verification: dict[str, dict] = {}
    print("Chen-Hillman-Ruter 2013: scalar Poisson three-method comparison")
    print(f"linear basis, support/h={args.support_factor:g}, "
          f"error quadrature={args.gauss_order}x{args.gauss_order}")
    for method in args.methods:
        diagnostics[method] = {}
        print(f"\n[{method}]", flush=True)
        for grid_size in grid_sizes:
            started = time.time()
            problem = ScalarDNIRKPM(
                grid_size, args.support_factor, args.kernel, method)
            problem.setup()
            problem.solve(args.boundary_enforcement, args.penalty_factor)
            errors = problem.error_norms(args.gauss_order)
            diagnostic = problem.diagnostics()
            diagnostic["postprocess_max_moment_condition"] = float(
                problem.postprocess_max_moment_condition)
            diagnostics[method][str(grid_size)] = diagnostic
            records.append({
                "method": method,
                "nx": grid_size,
                "ny": grid_size,
                "N": grid_size**2,
                "h": problem.h,
                "L2_relative_error": errors.l2_relative,
                "L2_absolute_error": errors.l2_absolute,
                "L2_adjacent_rate": np.nan,
                "H1_relative_error": errors.h1_relative,
                "H1_absolute_error": errors.h1_absolute,
                "H1_adjacent_rate": np.nan,
            })
            print(f"{grid_size:2d}x{grid_size:<2d} N={grid_size**2:4d} "
                  f"h={problem.h:.6g} relL2={errors.l2_relative:.8e} "
                  f"relH1={errors.h1_relative:.8e} "
                  f"area_sum={diagnostic['nodal_area_sum']:.16g} "
                  f"({time.time()-started:.1f}s)", flush=True)
            if grid_size == grid_sizes[-1] and args.verify_gauss_order > 0:
                verified = problem.error_norms(args.verify_gauss_order)
                finest_verification[method] = {
                    "grid_size": grid_size,
                    "primary_order": args.gauss_order,
                    "verification_order": args.verify_gauss_order,
                    "L2_relative_primary": errors.l2_relative,
                    "L2_relative_verification": verified.l2_relative,
                    "L2_quadrature_relative_difference": abs(
                        verified.l2_relative-errors.l2_relative)
                        / errors.l2_relative,
                    "H1_relative_primary": errors.h1_relative,
                    "H1_relative_verification": verified.h1_relative,
                    "H1_quadrature_relative_difference": abs(
                        verified.h1_relative-errors.h1_relative)
                        / errors.h1_relative,
                }

    fitted_rates: dict[str, dict[str, float]] = {}
    for method in args.methods:
        method_records = [r for r in records if r["method"] == method]
        h = np.array([record["h"] for record in method_records])
        l2 = np.array([record["L2_relative_error"] for record in method_records])
        h1 = np.array([record["H1_relative_error"] for record in method_records])
        l2_rates = adjacent_rates(l2)
        h1_rates = adjacent_rates(h1)
        for index, record in enumerate(method_records):
            record["L2_adjacent_rate"] = l2_rates[index]
            record["H1_adjacent_rate"] = h1_rates[index]
        fitted_rates[method] = {
            "L2": float(np.polyfit(np.log(h), np.log(l2), 1)[0]),
            "H1": float(np.polyfit(np.log(h), np.log(h1), 1)[0]),
        }
    parameters = {
        "problem": "Chen-Hillman-Ruter 2013 Figure 2 scalar Poisson DNI",
        "domain": [[-1.0, 1.0], [-1.0, 1.0]],
        "grid_sizes": grid_sizes,
        "methods": args.methods,
        "support_factor": args.support_factor,
        "basis": "linear [1,x,y]",
        "kernel": args.kernel,
        "integration": "DNI midpoint nodal cells; NS methods add explicit Taylor moments",
        "scalar_NSRKPMDEV_definition": (
            "identical to NSRKPM because scalar isotropic Poisson diffusion "
            "has no volumetric/deviatoric constitutive split"),
        "boundary_enforcement": (
            "RK reconstruction penalty" if args.boundary_enforcement == "penalty"
            else "RK reconstruction constraints (Lagrange multipliers)"),
        "penalty_factor": (
            args.penalty_factor if args.boundary_enforcement == "penalty" else None),
        "penalty_parameter": (
            args.penalty_factor if args.boundary_enforcement == "penalty" else None),
        "error_gauss_order": args.gauss_order,
        "error_norms": "relative L2 and relative gradient H1 seminorm",
        "fitted_rates": fitted_rates,
        "reference_L2_rate": REFERENCE_L2_RATE,
        "reference_H1_rate": REFERENCE_H1_RATE,
        "finest_gauss_verification": finest_verification,
        "diagnostics": diagnostics,
    }
    write_results(args.output_dir.resolve(), records, parameters)

    print("\n method       nx      N          h       rel L2      p_L2       rel H1      p_H1")
    for record in records:
        p_l2 = "-" if np.isnan(record["L2_adjacent_rate"]) else f"{record['L2_adjacent_rate']:.4f}"
        p_h1 = "-" if np.isnan(record["H1_adjacent_rate"]) else f"{record['H1_adjacent_rate']:.4f}"
        print(f" {record['method']:<11s} {record['nx']:2d} {record['N']:6d} "
              f"{record['h']:10.5g} {record['L2_relative_error']:12.5e} "
              f"{p_l2:>8s} {record['H1_relative_error']:12.5e} {p_h1:>8s}")
    print("\nFitted convergence rates")
    for method in args.methods:
        print(f"  {method:<10s}: L2={fitted_rates[method]['L2']:.6f}, "
              f"H1={fitted_rates[method]['H1']:.6f}")
    print(f"Reference paper: L2 = {REFERENCE_L2_RATE:.2f}, "
          f"H1 = {REFERENCE_H1_RATE:.2f}")
    for method, verification in finest_verification.items():
        print(f"{method} finest-grid {args.gauss_order}x{args.gauss_order}/"
              f"{args.verify_gauss_order}x{args.verify_gauss_order} quadrature "
              f"differences: L2={verification['L2_quadrature_relative_difference']:.3e}, "
              f"H1={verification['H1_quadrature_relative_difference']:.3e}")


if __name__ == "__main__":
    main()
