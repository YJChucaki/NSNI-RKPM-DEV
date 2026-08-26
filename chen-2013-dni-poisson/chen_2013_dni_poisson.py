"""Compare NIRKPM, NITI, NITI-SO, NSRKPM and NSRKPMDEV.

The scalar problem uses the Chen--Hillman--Ruter (2013) manufactured solution
u = sin(pi*x)*sin(pi*y)/(2*pi^2) on [-1, 1]^2, with homogeneous essential
boundary conditions and source -Laplacian(u).  The nonuniform discretization perturbs the
coarse 6x6 interior nodes by beta*h and then refines that same irregular grid
in a nested fashion, following the paper.  The RK approximation uses
the existing linear RKPM basis and analytical shape-function gradients.  The
stiffness operators are integrated at RK nodes; the formal comparison uses a
common independently integrated body-force vector.  NITI applies the complete
first-order Taylor expansion of the stiffness integrand.  NITI-SO applies its
complete second-order expansion, including the third shape derivatives in
``B_,ab``.  NSRKPM retains only the Hessian-Hessian second-moment terms. A scalar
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
METHODS = ("NIRKPM", "NITI", "NITI-SO", "NSRKPM", "NSRKPMDEV")
COMPARISON_METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV", "NITI-SO")
SUPPORT_FACTOR = 1.75
DEFAULT_GAUSS_ORDER = 8
DEFAULT_PENALTY_FACTOR = 1.0e4
THIRD_DERIVATIVE_STEP_RATIO = 1.0e-6
REFERENCE_L2_RATE = 2.01
REFERENCE_H1_RATE = 1.06
DEFAULT_PERTURBATION_BETA = 0.2
DEFAULT_RANDOM_SEED = 0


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


def source_gradient(points: np.ndarray) -> np.ndarray:
    """Gradient of the manufactured Poisson source."""
    x, y = points[:, 0], points[:, 1]
    return np.pi*np.column_stack((
        np.cos(np.pi*x)*np.sin(np.pi*y),
        np.sin(np.pi*x)*np.cos(np.pi*y),
    ))


def source_hessian(points: np.ndarray) -> np.ndarray:
    """Hessian of the manufactured Poisson source."""
    x, y = points[:, 0], points[:, 1]
    values = source(points)
    hessian = np.empty((points.shape[0], 2, 2))
    hessian[:, 0, 0] = -np.pi**2*values
    hessian[:, 1, 1] = -np.pi**2*values
    hessian[:, 0, 1] = (
        np.pi**2*np.cos(np.pi*x)*np.cos(np.pi*y))
    hessian[:, 1, 0] = hessian[:, 0, 1]
    return hessian


def nested_perturbed_grid(
        grid_size: int, beta: float = DEFAULT_PERTURBATION_BETA,
        seed: int = DEFAULT_RANDOM_SEED) -> np.ndarray:
    """Return the paper-style nested perturbation of a coarse 6x6 grid.

    Interior coarse nodes are displaced independently in x and y by a value
    uniformly distributed in ``[-beta*h0, beta*h0]``.  Subsequent levels are
    obtained by structured midpoint refinement of the same coarse geometry.
    """
    intervals = grid_size-1
    if intervals < 5 or intervals % 5 != 0:
        raise ValueError(
            "nonuniform grid size must be 5*2^level+1 (6, 11, 21, 41, ...)")
    ratio = intervals//5
    if ratio & (ratio-1):
        raise ValueError(
            "nonuniform grid size must be 5*2^level+1 (6, 11, 21, 41, ...)")
    refinement = ratio.bit_length()-1
    coordinates = np.linspace(-1.0, 1.0, 6)
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    rng = np.random.default_rng(seed)
    x[1:-1, 1:-1] += rng.uniform(-beta, beta, (4, 4))*0.4
    y[1:-1, 1:-1] += rng.uniform(-beta, beta, (4, 4))*0.4
    grid = np.stack((x, y))
    for _ in range(refinement):
        refined = np.empty((2, 2*grid.shape[1]-1, 2*grid.shape[2]-1))
        refined[:, ::2, ::2] = grid
        refined[:, 1::2, ::2] = 0.5*(grid[:, :-1, :]+grid[:, 1:, :])
        refined[:, ::2, 1::2] = 0.5*(grid[:, :, :-1]+grid[:, :, 1:])
        refined[:, 1::2, 1::2] = 0.5*(
            grid[:, :-1, :-1]+grid[:, 1:, 1:])
        grid = refined
    return grid


def clipped_voronoi_nodal_cells(
        nodes: np.ndarray, h: float, grid_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return clipped Voronoi areas and moments for a nonuniform node set."""
    edge_coordinates = np.linspace(-1.0-h, 1.0+h, grid_size+2)
    guards = []
    for coordinate in edge_coordinates:
        guards.extend((
            (coordinate, -1.0-h), (coordinate, 1.0+h),
            (-1.0-h, coordinate), (1.0+h, coordinate)))
    augmented = np.vstack((nodes, np.unique(np.asarray(guards), axis=0)))
    voronoi = scipy.spatial.Voronoi(augmented)
    areas = np.empty(nodes.shape[0])
    first = np.empty((nodes.shape[0], 2))
    second = np.empty((nodes.shape[0], 2, 2))
    for node, center in enumerate(nodes):
        region = voronoi.regions[voronoi.point_region[node]]
        if not region or -1 in region:
            raise RuntimeError(f"Unbounded guarded Voronoi cell at node {node}")
        polygon = NSRKPMDEV._clip_polygon_to_box(
            voronoi.vertices[region], -1.0, 1.0, -1.0, 1.0)
        area, first_moment, second_moment = NSRKPMDEV._polygon_moments(
            polygon, center)
        if area <= 0.0:
            raise RuntimeError(f"Invalid Voronoi cell at node {node}")
        areas[node] = area
        first[node] = first_moment
        second[node] = second_moment
    return areas, first, second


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
                 method: str = "NIRKPM", mesh_type: str = "uniform",
                 perturbation_beta: float = DEFAULT_PERTURBATION_BETA,
                 random_seed: int = DEFAULT_RANDOM_SEED,
                 load_integration: str = "nodal",
                 load_gauss_order: int = DEFAULT_GAUSS_ORDER):
        if grid_size < 3:
            raise ValueError("grid_size must be at least 3")
        if support_factor <= 0.0:
            raise ValueError("support_factor must be positive")
        self.grid_size = int(grid_size)
        self.h = 2.0/(self.grid_size-1)
        self.support_factor = float(support_factor)
        self.method = method.upper()
        if mesh_type not in ("uniform", "nonuniform"):
            raise ValueError("mesh_type must be 'uniform' or 'nonuniform'")
        if perturbation_beta < 0.0:
            raise ValueError("perturbation_beta must be non-negative")
        self.mesh_type = mesh_type
        self.perturbation_beta = float(perturbation_beta)
        self.random_seed = int(random_seed)
        if load_integration not in ("nodal", "gauss", "niti-so-taylor"):
            raise ValueError(
                "load_integration must be 'nodal', 'gauss', or "
                "'niti-so-taylor'")
        if load_gauss_order < 1:
            raise ValueError("load_gauss_order must be positive")
        self.load_integration = load_integration
        self.load_gauss_order = int(load_gauss_order)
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
        if self.mesh_type == "nonuniform":
            self.rk.grid = nested_perturbed_grid(
                self.grid_size, self.perturbation_beta, self.random_seed)
            self.rk.nodes = np.column_stack((
                self.rk.grid[0].ravel(), self.rk.grid[1].ravel()))
            self.rk.num_nodes = self.rk.nodes.shape[0]
            self.rk.dx = self.h
            self.rk.dy = self.h
        else:
            self.rk.create_grid()
        self.rk.initialize_nodal_data()
        if self.rk.num_nodes != self.grid_size**2:
            raise RuntimeError(
                f"Expected {self.grid_size**2} nodes, got {self.rk.num_nodes}")
        self.nodes = self.rk.nodes
        self.grid = self.rk.grid
        if self.mesh_type == "nonuniform":
            (self.areas, self.first_moments,
             self.second_moments) = clipped_voronoi_nodal_cells(
                 self.nodes, self.h, self.grid_size)
        else:
            (self.areas, self.first_moments,
             self.second_moments) = midpoint_nodal_cells(self.nodes, self.h)
        # RK particle volumes remain uniform.  The half/quarter boundary areas
        # are quadrature weights only and must not alter the RK moment matrix.
        self.rk.vol[:] = self.h*self.h
        edge_x = np.linalg.norm(
            np.diff(self.grid, axis=1), axis=0).ravel()
        edge_y = np.linalg.norm(
            np.diff(self.grid, axis=2), axis=0).ravel()
        self.characteristic_h = float(max(np.max(edge_x), np.max(edge_y)))
        self.tree = scipy.spatial.cKDTree(self.nodes)
        self._compute_nodal_shapes()
        self.boundary_mask = (
            np.isclose(np.abs(self.nodes[:, 0]), 1.0, atol=1.0e-12)
            | np.isclose(np.abs(self.nodes[:, 1]), 1.0, atol=1.0e-12))
        self._assemble()
        if self.load_integration == "gauss":
            self.force = self._assemble_gauss_load(self.load_gauss_order)
        elif self.load_integration == "niti-so-taylor" \
                and self.method == "NITI-SO":
            self.force = self._assemble_second_order_taylor_load()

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
        self.rk.rkpm_third_derivative = []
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
            self.rk.rkpm_third_derivative.append(
                self._third_derivative_at(point, support))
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

    def _third_derivative_at(
            self, point: np.ndarray, support: np.ndarray) -> np.ndarray:
        """Differentiate the analytical RKPM Hessian by centered differences.

        The existing RK implementation provides exact derivatives through the
        Hessian.  NITI-SO additionally needs ``B_,ab``, i.e. third derivatives
        of the scalar shape functions.  The support is held fixed at the
        expansion node so this differentiates one smooth local RK function.
        """
        step = THIRD_DERIVATIVE_STEP_RATIO*self.h
        third = np.empty((support.size, 2, 2, 2))
        for direction in range(2):
            offset = np.zeros(2)
            offset[direction] = step
            hessian_plus = self.rk._rkpm_shape_at(
                point+offset, support)[2]
            hessian_minus = self.rk._rkpm_shape_at(
                point-offset, support)[2]
            third[:, :, :, direction] = (
                hessian_plus-hessian_minus)/(2.0*step)
        # Mixed partials are analytically identical.  Symmetrizing all three
        # derivative axes removes only centered-difference roundoff.
        permutations = (
            (0, 1, 2), (0, 2, 1), (1, 0, 2),
            (1, 2, 0), (2, 0, 1), (2, 1, 0))
        return sum(
            np.transpose(third, (0, *(axis+1 for axis in permutation)))
            for permutation in permutations)/6.0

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
        first_order_values: list[float] = []
        second_order_values: list[float] = []
        complete_second_order_values: list[float] = []
        force = np.zeros(self.nodes.shape[0])
        source_at_nodes = source(self.nodes)
        for node, volume in enumerate(self.areas):
            support = self.rk.rkpm_supports[node]
            shape = self.rk.rkpm_shape[node]
            gradient = self.rk.rkpm_gradient[node]
            hessian = self.rk.rkpm_hessian[node]
            third = self.rk.rkpm_third_derivative[node]
            local_base = volume*(gradient @ gradient.T)
            first_order = np.zeros_like(local_base)
            second_order = np.zeros_like(local_base)
            complete_second_order = np.zeros_like(local_base)
            for a in range(2):
                gradient_derivative_a = hessian[:, :, a]
                # Complete first-order Taylor expansion of
                # K_ij = integral(B_i.T D B_j) for scalar D = I:
                # A_I B_i.T B_j + M_a^I (B_i,a.T B_j+B_i.T B_j,a).
                # ``first_moments`` are normalized by A_I, hence the outer
                # multiplication by ``volume`` supplies the raw M_a^I.
                first_order += self.first_moments[node, a]*(
                    gradient_derivative_a @ gradient.T
                    + gradient @ gradient_derivative_a.T)
                for b in range(2):
                    gradient_derivative_b = hessian[:, :, b]
                    second_order += self.second_moments[node, a, b]*(
                        gradient_derivative_a @ gradient_derivative_b.T)
                    gradient_second_derivative_ab = third[:, :, a, b]
                    complete_second_order += 0.5*self.second_moments[
                        node, a, b]*(
                            gradient_second_derivative_ab @ gradient.T
                            + gradient_derivative_a
                            @ gradient_derivative_b.T
                            + gradient_derivative_b
                            @ gradient_derivative_a.T
                            + gradient
                            @ gradient_second_derivative_ab.T)
            local_first_order = volume*first_order
            local_second_order = volume*second_order
            local_complete_second_order = volume*complete_second_order
            rows.extend(np.repeat(support, support.size))
            columns.extend(np.tile(support, support.size))
            base_values.extend(local_base.ravel())
            first_order_values.extend(local_first_order.ravel())
            second_order_values.extend(local_second_order.ravel())
            complete_second_order_values.extend(
                local_complete_second_order.ravel())
            force[support] += volume*shape*source_at_nodes[node]
        size = self.nodes.shape[0]
        self.base_stiffness = coo_matrix(
            (base_values, (rows, columns)), shape=(size, size)).tocsr()
        self.base_stiffness = 0.5*(
            self.base_stiffness+self.base_stiffness.T)
        self.first_order_taylor_stiffness = coo_matrix(
            (first_order_values, (rows, columns)),
            shape=(size, size)).tocsr()
        self.first_order_taylor_stiffness = 0.5*(
            self.first_order_taylor_stiffness
            + self.first_order_taylor_stiffness.T)
        self.second_order_taylor_stiffness = coo_matrix(
            (second_order_values, (rows, columns)),
            shape=(size, size)).tocsr()
        self.second_order_taylor_stiffness = 0.5*(
            self.second_order_taylor_stiffness
            + self.second_order_taylor_stiffness.T)
        self.complete_second_order_taylor_stiffness = coo_matrix(
            (complete_second_order_values, (rows, columns)),
            shape=(size, size)).tocsr()
        self.complete_second_order_taylor_stiffness = 0.5*(
            self.complete_second_order_taylor_stiffness
            + self.complete_second_order_taylor_stiffness.T)
        self.stabilization_stiffness = (
            self.first_order_taylor_stiffness
            + self.second_order_taylor_stiffness)
        self.stiffness = self.base_stiffness.copy()
        if self.method == "NITI":
            self.stiffness = (
                self.stiffness+self.first_order_taylor_stiffness)
        elif self.method == "NITI-SO":
            self.stiffness = (
                self.stiffness+self.first_order_taylor_stiffness
                + self.complete_second_order_taylor_stiffness)
        elif self.method in ("NSRKPM", "NSRKPMDEV"):
            self.stiffness = self.stiffness+self.stabilization_stiffness
        self.force = force
        self.nodal_force = force.copy()

    def _assemble_gauss_load(self, gauss_order: int) -> np.ndarray:
        """Integrate the common body-force vector independently of nodal K.

        Using the same sufficiently accurate right-hand side for every method
        isolates stiffness-integration accuracy and prevents cancellation
        between unrelated stiffness and load quadrature errors.
        """
        abscissae, weights = leggauss(gauss_order)
        coordinates = np.linspace(-1.0, 1.0, self.grid_size)
        force = np.zeros(self.nodes.shape[0])
        for xa, xb in zip(coordinates[:-1], coordinates[1:]):
            x_points = 0.5*(xa+xb)+0.5*(xb-xa)*abscissae
            x_weights = 0.5*(xb-xa)*weights
            for ya, yb in zip(coordinates[:-1], coordinates[1:]):
                y_points = 0.5*(ya+yb)+0.5*(yb-ya)*abscissae
                y_weights = 0.5*(yb-ya)*weights
                for ix, x in enumerate(x_points):
                    for iy, y in enumerate(y_points):
                        point = np.array([x, y])
                        support, shape, _, _ = self.shape_gradient_at(point)
                        force[support] += (
                            x_weights[ix]*y_weights[iy]*shape
                            * source(point[None, :])[0])
        return force

    def _assemble_second_order_taylor_load(self) -> np.ndarray:
        """Integrate ``shape*source`` by its complete second-order expansion."""
        force = np.zeros(self.nodes.shape[0])
        values = source(self.nodes)
        gradients = source_gradient(self.nodes)
        hessians = source_hessian(self.nodes)
        for node, volume in enumerate(self.areas):
            support = self.rk.rkpm_supports[node]
            shape = self.rk.rkpm_shape[node]
            shape_gradient = self.rk.rkpm_gradient[node]
            shape_hessian = self.rk.rkpm_hessian[node]
            local = shape*values[node]
            for a in range(2):
                local += self.first_moments[node, a]*(
                    shape_gradient[:, a]*values[node]
                    + shape*gradients[node, a])
                for b in range(2):
                    local += 0.5*self.second_moments[node, a, b]*(
                        shape_hessian[:, a, b]*values[node]
                        + shape_gradient[:, a]*gradients[node, b]
                        + shape_gradient[:, b]*gradients[node, a]
                        + shape*hessians[node, a, b])
            force[support] += volume*local
        return force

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

    def _boundary_values(self) -> np.ndarray:
        """Exact Dirichlet data at the boundary constraint points."""
        return exact_solution(self.nodes[self.boundary_mask])

    def solve_lagrange(self) -> None:
        """Enforce reconstructed boundary values with Lagrange multipliers."""
        constraint = self._boundary_constraint()
        matrix = bmat([
            [self.stiffness, constraint.T],
            [constraint, None],
        ], format="csr")
        prescribed = self._boundary_values()
        rhs = np.concatenate((self.force, prescribed))
        solution = spsolve(matrix, rhs)
        self.coefficients = solution[:self.nodes.shape[0]]
        self.multipliers = solution[self.nodes.shape[0]:]
        equilibrium = (
            self.stiffness @ self.coefficients-self.force
            + constraint.T @ self.multipliers)
        constraint_residual = constraint @ self.coefficients-prescribed
        self.relative_residual = np.sqrt(
            np.dot(equilibrium, equilibrium)
            + np.dot(constraint_residual, constraint_residual)
        )/max(np.linalg.norm(rhs), 1.0)
        self.boundary_reconstruction_error = float(
            np.max(np.abs(constraint_residual)))
        self.boundary_enforcement = "lagrange"
        self.penalty_parameter = None

    def solve_penalty(self, penalty_parameter: float) -> None:
        """Enforce ``C q = g`` through ``K + alpha C.T C``."""
        penalty_parameter = float(penalty_parameter)
        if not np.isfinite(penalty_parameter) or penalty_parameter <= 0.0:
            raise ValueError("penalty_parameter must be positive and finite")
        constraint = self._boundary_constraint()
        prescribed = self._boundary_values()
        matrix = self.stiffness + penalty_parameter*(constraint.T @ constraint)
        rhs = self.force+penalty_parameter*(constraint.T @ prescribed)
        self.coefficients = spsolve(matrix.tocsr(), rhs)
        constraint_residual = constraint @ self.coefficients-prescribed
        equilibrium = (
            self.stiffness @ self.coefficients-self.force
            + penalty_parameter*(constraint.T @ constraint_residual))
        self.relative_residual = np.linalg.norm(equilibrium)/max(
            np.linalg.norm(rhs), 1.0)
        self.boundary_reconstruction_error = float(
            np.max(np.abs(constraint_residual)))
        self.boundary_enforcement = "penalty"
        self.penalty_parameter = penalty_parameter

    def solve_direct(self) -> None:
        """Directly prescribe boundary coefficients and eliminate their rows.

        RKPM is non-interpolatory, so fixing boundary coefficients is not the
        same as constraining the reconstructed boundary values.  The latter
        discrepancy is retained as a diagnostic.
        """
        fixed = np.flatnonzero(self.boundary_mask)
        free = np.flatnonzero(~self.boundary_mask)
        prescribed = exact_solution(self.nodes[fixed])
        reduced_rhs = (
            self.force[free]-self.stiffness[free][:, fixed] @ prescribed)
        coefficients = np.empty(self.nodes.shape[0])
        coefficients[fixed] = prescribed
        coefficients[free] = spsolve(
            self.stiffness[free][:, free], reduced_rhs)
        self.coefficients = coefficients
        free_residual = (
            self.stiffness[free] @ coefficients-self.force[free])
        self.relative_residual = np.linalg.norm(free_residual)/max(
            np.linalg.norm(reduced_rhs), 1.0)
        constraint = self._boundary_constraint()
        constraint_residual = constraint @ coefficients-self._boundary_values()
        self.boundary_reconstruction_error = float(
            np.max(np.abs(constraint_residual)))
        self.boundary_enforcement = "direct"
        self.penalty_parameter = None

    def solve(self, boundary_enforcement: str = "direct",
              penalty_parameter: float = DEFAULT_PENALTY_FACTOR) -> None:
        """Solve with direct coefficients, penalty, or exact multipliers."""
        if boundary_enforcement == "penalty":
            self.solve_penalty(penalty_parameter)
        elif boundary_enforcement == "lagrange":
            self.solve_lagrange()
        elif boundary_enforcement == "direct":
            self.solve_direct()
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
            "mesh_type": self.mesh_type,
            "perturbation_beta": self.perturbation_beta,
            "random_seed": self.random_seed,
            "load_integration": self.load_integration,
            "effective_load_integration": (
                "second-order-taylor"
                if self.load_integration == "niti-so-taylor"
                and self.method == "NITI-SO"
                else ("nodal" if self.load_integration == "niti-so-taylor"
                      else self.load_integration)),
            "load_gauss_order": (
                self.load_gauss_order
                if self.load_integration == "gauss" else None),
            "gauss_vs_nodal_load_relative_difference": float(
                np.linalg.norm(self.force-self.nodal_force)
                / max(np.linalg.norm(self.force), np.finfo(float).eps)),
            "nominal_h": self.h,
            "characteristic_h": self.characteristic_h,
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


def adjacent_rates(errors: np.ndarray, spacings: np.ndarray) -> np.ndarray:
    """Return segment rates for arbitrary, monotonically decreasing h."""
    rates = np.full(errors.shape, np.nan)
    rates[1:] = (
        np.log(errors[:-1]/errors[1:])
        / np.log(spacings[:-1]/spacings[1:]))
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
        description="Chen-Hillman-Ruter 2013 DNI/NSNI Poisson test")
    parser.add_argument("--grid-sizes", type=int, nargs="+",
                        default=list(GRID_SIZES))
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=list(COMPARISON_METHODS))
    parser.add_argument("--support-factor", type=float,
                        default=SUPPORT_FACTOR)
    parser.add_argument("--kernel",
                        choices=("paper-tensor-product", "existing-radial"),
                        default="paper-tensor-product",
                        help="RK kernel (default: tensor-product square support)")
    parser.add_argument("--mesh-type", choices=("uniform", "nonuniform"),
                        default="nonuniform")
    parser.add_argument("--perturbation-beta", type=float,
                        default=DEFAULT_PERTURBATION_BETA)
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--gauss-order", type=int,
                        default=DEFAULT_GAUSS_ORDER)
    parser.add_argument(
        "--load-integration",
        choices=("gauss", "nodal", "niti-so-taylor"), default="gauss",
        help=("body-force integration; gauss is the default so all methods "
              "share an accurate RHS and only stiffness integration differs; "
              "niti-so-taylor applies a complete second-order Taylor load "
              "only to NITI-SO and keeps nodal loads for all other methods"))
    parser.add_argument("--load-gauss-order", type=int,
                        default=DEFAULT_GAUSS_ORDER)
    parser.add_argument("--verify-gauss-order", type=int, default=10,
                        help="Second error quadrature on the finest grid; 0 disables")
    parser.add_argument("--boundary-enforcement",
                        choices=("direct", "penalty", "lagrange"),
                        default="lagrange")
    parser.add_argument("--penalty-factor", type=float,
                        default=DEFAULT_PENALTY_FACTOR,
                        help="alpha for scalar diffusion coefficient k=1")
    parser.add_argument("--output-dir", type=Path,
                        default=(SCRIPT_DIR
                                 / "results_four_methods_chen2013_nonuniform"))
    args = parser.parse_args()
    grid_sizes = sorted(set(args.grid_sizes))
    if args.support_factor <= 0.0:
        raise ValueError("support factor must be positive")
    if args.penalty_factor <= 0.0:
        raise ValueError("penalty factor must be positive")
    if args.perturbation_beta < 0.0:
        raise ValueError("perturbation beta must be non-negative")
    if args.load_gauss_order < 1:
        raise ValueError("load Gauss order must be positive")

    records: list[dict] = []
    diagnostics: dict[str, dict] = {}
    finest_verification: dict[str, dict] = {}
    print("Chen-Hillman-Ruter 2013: scalar Poisson comparison")
    print(f"linear basis, support/h={args.support_factor:g}, "
          f"error quadrature={args.gauss_order}x{args.gauss_order}, "
          f"mesh={args.mesh_type}, beta={args.perturbation_beta:g}, "
          f"seed={args.random_seed}, load={args.load_integration}")
    for method in args.methods:
        diagnostics[method] = {}
        print(f"\n[{method}]", flush=True)
        for grid_size in grid_sizes:
            started = time.time()
            problem = ScalarDNIRKPM(
                grid_size, args.support_factor, args.kernel, method,
                args.mesh_type, args.perturbation_beta, args.random_seed,
                args.load_integration, args.load_gauss_order)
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
                "h": problem.characteristic_h,
                "h_nominal": problem.h,
                "L2_relative_error": errors.l2_relative,
                "L2_absolute_error": errors.l2_absolute,
                "L2_adjacent_rate": np.nan,
                "H1_relative_error": errors.h1_relative,
                "H1_absolute_error": errors.h1_absolute,
                "H1_adjacent_rate": np.nan,
            })
            print(f"{grid_size:2d}x{grid_size:<2d} N={grid_size**2:4d} "
                  f"h_nom={problem.h:.6g} h_char={problem.characteristic_h:.6g} "
                  f"relL2={errors.l2_relative:.8e} "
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
        l2_rates = adjacent_rates(l2, h)
        h1_rates = adjacent_rates(h1, h)
        for index, record in enumerate(method_records):
            record["L2_adjacent_rate"] = l2_rates[index]
            record["H1_adjacent_rate"] = h1_rates[index]
        fitted_rates[method] = {
            "L2": float(np.polyfit(np.log(h), np.log(l2), 1)[0]),
            "H1": float(np.polyfit(np.log(h), np.log(h1), 1)[0]),
        }
    parameters = {
        "problem": "Chen-Hillman-Ruter 2013 Figure 2 scalar Poisson DNI",
        "exact_solution": "sin(pi*x)*sin(pi*y)/(2*pi^2)",
        "source": "sin(pi*x)*sin(pi*y)",
        "domain": [[-1.0, 1.0], [-1.0, 1.0]],
        "grid_sizes": grid_sizes,
        "methods": args.methods,
        "mesh_type": args.mesh_type,
        "perturbation_beta": args.perturbation_beta,
        "random_seed": args.random_seed,
        "nonuniform_generation": (
            "coarse 6x6 interior nodes independently perturbed in x/y by "
            "uniform[-beta*h0,beta*h0], followed by nested midpoint refinement"
            if args.mesh_type == "nonuniform" else None),
        "convergence_characteristic_h": (
            "maximum structured-edge nodal spacing on each level"),
        "support_factor": args.support_factor,
        "basis": "linear [1,x,y]",
        "kernel": args.kernel,
        "integration": (
            "DNI midpoint nodal cells; NITI adds the complete first-order "
            "Taylor integrand terms; NITI-SO adds the complete second-order "
            "integrand terms; NS methods add only second-moment "
            "Hessian-Hessian terms"),
        "NITI_definition": (
            "K^(1)_ij = sum_I [A_I B_i^T B_j + M_x^I "
            "(B_i,x^T B_j+B_i^T B_j,x) + M_y^I "
            "(B_i,y^T B_j+B_i^T B_j,y)] for scalar D=I"),
        "NITI_SO_definition": (
            "NITI plus 0.5 sum_I M_ab^I [B_i,ab^T B_j + "
            "B_i,a^T B_j,b + B_i,b^T B_j,a + B_i^T B_j,ab] "
            "for scalar D=I"),
        "third_derivative_evaluation": (
            "centered difference of the analytical RKPM Hessian with fixed "
            f"support and step/h={THIRD_DERIVATIVE_STEP_RATIO:g}; mixed "
            "partials are symmetrized"),
        "scalar_NSRKPMDEV_definition": (
            "identical to NSRKPM because scalar isotropic Poisson diffusion "
            "has no volumetric/deviatoric constitutive split"),
        "boundary_enforcement": (
            "exact-data RK reconstruction penalty"
            if args.boundary_enforcement == "penalty"
            else ("exact-data RK reconstruction constraints "
                  "(Lagrange multipliers)"
                  if args.boundary_enforcement == "lagrange"
                  else "direct boundary-coefficient elimination")),
        "penalty_factor": (
            args.penalty_factor if args.boundary_enforcement == "penalty" else None),
        "penalty_parameter": (
            args.penalty_factor if args.boundary_enforcement == "penalty" else None),
        "error_gauss_order": args.gauss_order,
        "load_integration": args.load_integration,
        "load_gauss_order": (
            args.load_gauss_order if args.load_integration == "gauss" else None),
        "load_comparison_policy": (
            ("NITI-SO uses the complete second-order Taylor expansion of "
             "shape*source; all other methods use zeroth-order nodal loads"
             if args.load_integration == "niti-so-taylor"
             else ("all stiffness methods use the same independently integrated "
                   "body-force vector to avoid stiffness/load quadrature-error cancellation"
                   if args.load_integration == "gauss"
                   else "all stiffness methods use zeroth-order nodal loads"))),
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
    print(f"Nominal reference slopes: L2 = {REFERENCE_L2_RATE:.2f}, "
          f"H1 = {REFERENCE_H1_RATE:.2f}")
    for method, verification in finest_verification.items():
        print(f"{method} finest-grid {args.gauss_order}x{args.gauss_order}/"
              f"{args.verify_gauss_order}x{args.verify_gauss_order} quadrature "
              f"differences: L2={verification['L2_quadrature_relative_difference']:.3e}, "
              f"H1={verification['H1_quadrature_relative_difference']:.3e}")


if __name__ == "__main__":
    main()
