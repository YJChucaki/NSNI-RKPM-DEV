"""Three-dimensional linear-elastic RKPM solver shared by three formulations.

The implementation supports direct nodal integration (NIRKPM), full-material
NSNI stabilization (NSRKPM), and deviatoric-only NSNI stabilization
(NSRKPMDEV).  It uses a scalar RKPM approximation, exact first/second shape
derivatives, rectangular nodal integration cells, Lagrange-multiplier boundary
constraints, ghost-particle elimination, and sparse direct solution.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import scipy.spatial
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import spsolve


DEFAULT_AFFINE_MATRIX = np.array([
    [0.010, 0.003, -0.002],
    [-0.001, -0.006, 0.002],
    [0.002, -0.001, 0.004],
])


class RKPM3DBase:
    """Base implementation for three-dimensional RKPM linear elasticity."""

    dimension = 3

    def __init__(
            self,
            method_name: str,
            stabilization_mode: str,
            extent: float = 1.0,
            base_spacing: float = 0.5,
            refinement: int = 0,
            ghost_layers: int | None = None,
            horizon_factor: float | None = None,
            young_modulus: float = 1.0e5,
            poisson_ratio: float = 0.3,
            basis_order: int = 1,
            stabilization_scale: float = 1.0,
            problem: str = "sinusoidal",
            amplitude: float = 0.01,
            affine_matrix: np.ndarray | None = None):
        if stabilization_mode not in ("none", "full", "deviatoric"):
            raise ValueError("invalid stabilization mode")
        if extent <= 0 or base_spacing <= 0 or refinement < 0:
            raise ValueError("extent/spacing must be positive and refinement non-negative")
        if not 0.0 <= poisson_ratio < 0.5:
            raise ValueError("Poisson ratio must satisfy 0 <= nu < 0.5")
        if basis_order not in (1, 2):
            raise ValueError("basis_order must be 1 or 2")
        if problem not in ("affine", "sinusoidal", "solenoidal"):
            raise ValueError("problem must be affine, sinusoidal, or solenoidal")
        self.method_name = method_name
        self.stabilization_mode = stabilization_mode
        self.extent = float(extent)
        self.base_spacing = float(base_spacing)
        self.refinement = int(refinement)
        self.spacing = self.base_spacing/2**self.refinement
        self.basis_order = basis_order
        self.ghost_layers = basis_order+1 if ghost_layers is None else ghost_layers
        self.horizon_factor = (
            (2.01 if basis_order == 1 else 2.51)
            if horizon_factor is None else horizon_factor)
        self.horizon = self.horizon_factor*self.spacing
        self.young_modulus = float(young_modulus)
        self.poisson_ratio = float(poisson_ratio)
        self.stabilization_scale = float(stabilization_scale)
        self.problem = problem
        self.amplitude = float(amplitude)
        self.affine_matrix = np.array(
            DEFAULT_AFFINE_MATRIX if affine_matrix is None else affine_matrix,
            dtype=float)
        if self.affine_matrix.shape != (3, 3):
            raise ValueError("affine_matrix must have shape (3, 3)")

    @staticmethod
    def monomial_exponents(order: int):
        exponents = []
        for degree in range(order+1):
            for px in range(degree, -1, -1):
                for py in range(degree-px, -1, -1):
                    pz = degree-px-py
                    exponents.append((px, py, pz))
        return exponents

    def create_grid(self):
        h = self.spacing
        outer = self.extent+self.ghost_layers*h
        count = int(round(2*outer/h))+1
        coordinates = np.linspace(-outer, outer, count)
        grid = np.meshgrid(coordinates, coordinates, coordinates, indexing="ij")
        self.nodes = np.column_stack([component.ravel() for component in grid])
        self.num_nodes = self.nodes.shape[0]
        tolerance = 1.0e-10*h
        self.physical_flag = np.all(
            np.abs(self.nodes) <= self.extent+tolerance, axis=1)
        self.physical_indices = np.where(self.physical_flag)[0]
        self.ghost_indices = np.where(~self.physical_flag)[0]
        self.boundary_flag = self.physical_flag & np.any(
            np.abs(np.abs(self.nodes)-self.extent) <= tolerance, axis=1)
        self.boundary_indices = np.where(self.boundary_flag)[0]
        self.particle_volume = np.full(self.num_nodes, h**3)

    def exact_displacement(self, points: np.ndarray):
        if self.problem == "affine":
            return points @ self.affine_matrix.T
        k = np.pi/(2*self.extent)
        x, y, z = points.T
        amplitude = self.amplitude
        if self.problem == "solenoidal":
            # The three diagonal derivatives cancel exactly, so div(u) = 0.
            return amplitude*np.column_stack([
                np.sin(k*x)*np.cos(k*y)*np.cos(k*z),
                np.cos(k*x)*np.sin(k*y)*np.cos(k*z),
                -2*np.cos(k*x)*np.cos(k*y)*np.sin(k*z),
            ])
        return amplitude*np.column_stack([
            np.sin(k*x)*np.cos(k*y)*np.cos(k*z),
            np.cos(k*x)*np.sin(k*y)*np.cos(k*z),
            np.cos(k*x)*np.cos(k*y)*np.sin(k*z),
        ])

    def exact_body_force(self, points: np.ndarray):
        if self.problem == "affine":
            return np.zeros_like(points)
        k = np.pi/(2*self.extent)
        if self.problem == "solenoidal":
            # -div(sigma) = -mu*Laplacian(u) because div(u) vanishes.
            factor = 3*k*k*self.shear_modulus
        else:
            factor = 3*k*k*(self.lame_lambda+2*self.shear_modulus)
        return factor*self.exact_displacement(points)

    def build_material_matrices(self):
        E = self.young_modulus
        nu = self.poisson_ratio
        self.shear_modulus = E/(2*(1+nu))
        self.bulk_modulus = E/(3*(1-2*nu))
        self.lame_lambda = self.bulk_modulus-2*self.shear_modulus/3
        lam = self.lame_lambda
        mu = self.shear_modulus
        material = np.zeros((6, 6))
        material[:3, :3] = lam
        material[0, 0] += 2*mu
        material[1, 1] += 2*mu
        material[2, 2] += 2*mu
        material[3, 3] = mu
        material[4, 4] = mu
        material[5, 5] = mu
        volumetric_direction = np.array([1., 1., 1., 0., 0., 0.])
        self.material_matrix = material
        self.volumetric_matrix = self.bulk_modulus*np.outer(
            volumetric_direction, volumetric_direction)
        self.deviatoric_matrix = material-self.volumetric_matrix

    def polynomial_basis(self, relative_position: np.ndarray):
        support_size = relative_position.shape[0]
        basis_size = len(self.exponents)
        p = np.ones((support_size, basis_size))
        dp = np.zeros((support_size, basis_size, 3))
        ddp = np.zeros((support_size, basis_size, 3, 3))
        for column, powers in enumerate(self.exponents):
            value = np.ones(support_size)
            for axis, power in enumerate(powers):
                value *= relative_position[:, axis]**power
            p[:, column] = value
            for a, power_a in enumerate(powers):
                if power_a:
                    term = -power_a*np.ones(support_size)
                    for axis, power in enumerate(powers):
                        exponent = power-1 if axis == a else power
                        term *= relative_position[:, axis]**exponent
                    dp[:, column, a] = term
                for b, power_b in enumerate(powers):
                    if a == b and power_a >= 2:
                        term = power_a*(power_a-1)*np.ones(support_size)
                        for axis, power in enumerate(powers):
                            exponent = power-2 if axis == a else power
                            term *= relative_position[:, axis]**exponent
                        ddp[:, column, a, b] = term
                    elif a != b and power_a and power_b:
                        term = power_a*power_b*np.ones(support_size)
                        for axis, power in enumerate(powers):
                            exponent = power-int(axis == a)-int(axis == b)
                            term *= relative_position[:, axis]**exponent
                        ddp[:, column, a, b] = term
        return p, dp, ddp

    def kernel_with_derivatives(self, relative_position: np.ndarray):
        radius = np.linalg.norm(relative_position, axis=1)
        zeta = radius/self.horizon
        weight = np.zeros_like(radius)
        derivative = np.zeros_like(radius)
        second_derivative = np.zeros_like(radius)
        first = (zeta >= 0) & (zeta <= 0.5)
        second = (zeta > 0.5) & (zeta <= 1.0+1.0e-12)
        weight[first] = 2/3-4*zeta[first]**2+4*zeta[first]**3
        derivative[first] = -8*zeta[first]+12*zeta[first]**2
        second_derivative[first] = -8+24*zeta[first]
        weight[second] = (
            4/3-4*zeta[second]+4*zeta[second]**2-4/3*zeta[second]**3)
        derivative[second] = -4+8*zeta[second]-4*zeta[second]**2
        second_derivative[second] = 8-8*zeta[second]

        gradient = np.zeros((radius.size, 3))
        hessian = np.zeros((radius.size, 3, 3))
        nonzero = radius > 1.0e-14*self.horizon
        if np.any(nonzero):
            relative = relative_position[nonzero]
            rho = radius[nonzero]
            dz = -relative/(self.horizon*rho[:, None])
            gradient[nonzero] = derivative[nonzero, None]*dz
            for a in range(3):
                for b in range(3):
                    d2z = ((1.0 if a == b else 0.0)/(self.horizon*rho)
                           - relative[:, a]*relative[:, b]
                           /(self.horizon*rho**3))
                    hessian[nonzero, a, b] = (
                        second_derivative[nonzero]*dz[:, a]*dz[:, b]
                        + derivative[nonzero]*d2z)
        for axis in range(3):
            hessian[~nonzero, axis, axis] = -8/self.horizon**2
        return weight, gradient, hessian

    def shape_at(self, evaluation_point: np.ndarray, support: np.ndarray):
        relative = self.nodes[support]-evaluation_point
        p, dp, ddp = self.polynomial_basis(relative)
        weight, dweight, ddweight = self.kernel_with_derivatives(relative)
        volumes = self.particle_volume[support]
        weighted_volume = weight*volumes
        basis_size = p.shape[1]
        moment = np.einsum("i,ik,il->kl", weighted_volume, p, p)
        condition_number = np.linalg.cond(moment)
        if not np.isfinite(condition_number) or condition_number > 1.0e13:
            raise np.linalg.LinAlgError(
                "ill-conditioned 3-D RKPM moment matrix at %s (cond %.3e)"
                % (evaluation_point, condition_number))
        inverse = np.linalg.inv(moment)
        dmoment = np.zeros((3, basis_size, basis_size))
        ddmoment = np.zeros((3, 3, basis_size, basis_size))
        for a in range(3):
            dmoment[a] = (
                np.einsum("i,ik,il->kl", volumes*dweight[:, a], p, p)
                + np.einsum("i,ik,il->kl", weighted_volume, dp[:, :, a], p)
                + np.einsum("i,ik,il->kl", weighted_volume, p, dp[:, :, a]))
            for b in range(3):
                ddmoment[a, b] = (
                    np.einsum("i,ik,il->kl", volumes*ddweight[:, a, b], p, p)
                    + np.einsum("i,ik,il->kl", volumes*dweight[:, a], dp[:, :, b], p)
                    + np.einsum("i,ik,il->kl", volumes*dweight[:, a], p, dp[:, :, b])
                    + np.einsum("i,ik,il->kl", volumes*dweight[:, b], dp[:, :, a], p)
                    + np.einsum("i,ik,il->kl", weighted_volume, ddp[:, :, a, b], p)
                    + np.einsum("i,ik,il->kl", weighted_volume, dp[:, :, a], dp[:, :, b])
                    + np.einsum("i,ik,il->kl", volumes*dweight[:, b], p, dp[:, :, a])
                    + np.einsum("i,ik,il->kl", weighted_volume, dp[:, :, b], dp[:, :, a])
                    + np.einsum("i,ik,il->kl", weighted_volume, p, ddp[:, :, a, b]))
        dinverse = np.array([-inverse @ dmoment[a] @ inverse for a in range(3)])
        ddinverse = np.empty_like(ddmoment)
        for a in range(3):
            for b in range(3):
                ddinverse[a, b] = (
                    inverse @ dmoment[b] @ inverse @ dmoment[a] @ inverse
                    + inverse @ dmoment[a] @ inverse @ dmoment[b] @ inverse
                    - inverse @ ddmoment[a, b] @ inverse)

        selector = np.zeros(basis_size)
        selector[0] = 1.0
        row = selector @ inverse
        drow = np.array([selector @ dinverse[a] for a in range(3)])
        ddrow = np.empty((3, 3, basis_size))
        for a in range(3):
            for b in range(3):
                ddrow[a, b] = selector @ ddinverse[a, b]
        row_p = p @ row
        shape = volumes*weight*row_p
        gradient = np.zeros((support.size, 3))
        hessian = np.zeros((support.size, 3, 3))
        for a in range(3):
            gradient[:, a] = volumes*(
                weight*(p @ drow[a]+dp[:, :, a] @ row)+dweight[:, a]*row_p)
            for b in range(3):
                hessian[:, a, b] = volumes*(
                    weight*(p @ ddrow[a, b]
                            + dp[:, :, b] @ drow[a]
                            + dp[:, :, a] @ drow[b]
                            + ddp[:, :, a, b] @ row)
                    + dweight[:, b]*(p @ drow[a]+dp[:, :, a] @ row)
                    + dweight[:, a]*(p @ drow[b]+dp[:, :, b] @ row)
                    + ddweight[:, a, b]*row_p)
        return shape, gradient, hessian, condition_number

    def compute_shape_functions(self):
        self.exponents = self.monomial_exponents(self.basis_order)
        tree = scipy.spatial.cKDTree(self.nodes)
        self.supports = []
        self.shapes = []
        self.gradients = []
        self.hessians = []
        self.moment_conditions = np.zeros(self.num_nodes)
        partition_error = linear_error = gradient_error = 0.0
        identity = np.eye(3)
        for node, point in enumerate(self.nodes):
            support = np.asarray(tree.query_ball_point(
                point, self.horizon*(1+1.0e-12)), dtype=int)
            relative = self.nodes[support]-point
            kernel = self.kernel_with_derivatives(relative)[0]
            support = support[kernel > 1.0e-14]
            shape, gradient, hessian, condition = self.shape_at(point, support)
            self.supports.append(support)
            self.shapes.append(shape)
            self.gradients.append(gradient)
            self.hessians.append(hessian)
            self.moment_conditions[node] = condition
            partition_error = max(partition_error, abs(np.sum(shape)-1.0))
            linear_error = max(linear_error, np.max(np.abs(shape @ self.nodes[support]-point)))
            reproduced_gradient = self.nodes[support].T @ gradient
            gradient_error = max(
                gradient_error, np.max(np.abs(reproduced_gradient-identity)))
        self.partition_error = partition_error
        self.linear_reproduction_error = linear_error
        self.gradient_reproduction_error = gradient_error

    def compute_integration_cells(self):
        count = self.num_nodes
        self.integration_volume = np.zeros(count)
        self.integration_first_moment = np.zeros((count, 3))
        self.integration_second_moment = np.zeros((count, 3, 3))
        half = self.spacing/2
        for node in self.physical_indices:
            point = self.nodes[node]
            lower = np.maximum(-half, -self.extent-point)
            upper = np.minimum(half, self.extent-point)
            widths = upper-lower
            if np.any(widths <= 0):
                raise ValueError("invalid 3-D nodal cell")
            first = (lower+upper)/2
            diagonal_second = (lower**2+lower*upper+upper**2)/3
            second = np.outer(first, first)
            np.fill_diagonal(second, diagonal_second)
            self.integration_volume[node] = np.prod(widths)
            self.integration_first_moment[node] = first
            self.integration_second_moment[node] = second

    @staticmethod
    def strain_displacement_matrices(gradient: np.ndarray, hessian: np.ndarray):
        support_size = gradient.shape[0]
        B = np.zeros((6, 3*support_size))
        B[0, 0::3] = gradient[:, 0]
        B[1, 1::3] = gradient[:, 1]
        B[2, 2::3] = gradient[:, 2]
        B[3, 0::3] = gradient[:, 1]
        B[3, 1::3] = gradient[:, 0]
        B[4, 1::3] = gradient[:, 2]
        B[4, 2::3] = gradient[:, 1]
        B[5, 0::3] = gradient[:, 2]
        B[5, 2::3] = gradient[:, 0]
        B_gradient = np.zeros((3, 6, 3*support_size))
        for direction in range(3):
            B_gradient[direction, 0, 0::3] = hessian[:, 0, direction]
            B_gradient[direction, 1, 1::3] = hessian[:, 1, direction]
            B_gradient[direction, 2, 2::3] = hessian[:, 2, direction]
            B_gradient[direction, 3, 0::3] = hessian[:, 1, direction]
            B_gradient[direction, 3, 1::3] = hessian[:, 0, direction]
            B_gradient[direction, 4, 1::3] = hessian[:, 2, direction]
            B_gradient[direction, 4, 2::3] = hessian[:, 1, direction]
            B_gradient[direction, 5, 0::3] = hessian[:, 2, direction]
            B_gradient[direction, 5, 2::3] = hessian[:, 0, direction]
        return B, B_gradient

    def stabilization_material(self):
        if self.stabilization_mode == "none":
            return None
        if self.stabilization_mode == "full":
            return self.material_matrix
        return self.deviatoric_matrix

    def assemble_system(self):
        rows, columns, values = [], [], []
        external_force = np.zeros(3*self.num_nodes)
        stabilization_material = self.stabilization_material()
        body_force = self.exact_body_force(self.nodes)
        for node in self.physical_indices:
            support = self.supports[node]
            shape = self.shapes[node]
            B, B_gradient = self.strain_displacement_matrices(
                self.gradients[node], self.hessians[node])
            volume = self.integration_volume[node]
            local = volume*(B.T @ self.material_matrix @ B)
            if stabilization_material is not None and self.stabilization_scale:
                stabilization = np.zeros_like(local)
                first = self.integration_first_moment[node]
                second = self.integration_second_moment[node]
                for a in range(3):
                    stabilization += first[a]*(
                        B_gradient[a].T @ stabilization_material @ B
                        + B.T @ stabilization_material @ B_gradient[a])
                    for b in range(3):
                        stabilization += second[a, b]*(
                            B_gradient[a].T @ stabilization_material @ B_gradient[b])
                local += self.stabilization_scale*volume*stabilization
            local_dofs = np.empty(3*support.size, dtype=int)
            for component in range(3):
                local_dofs[component::3] = 3*support+component
            rows.extend(np.repeat(local_dofs, local_dofs.size))
            columns.extend(np.tile(local_dofs, local_dofs.size))
            values.extend(local.ravel())
            for component in range(3):
                external_force[3*support+component] += (
                    shape*body_force[node, component]*volume)
        size = 3*self.num_nodes
        stiffness = coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()
        self.stiffness = 0.5*(stiffness+stiffness.T)
        self.external_force = external_force

    def setup_problem(self):
        self.create_grid()
        self.build_material_matrices()
        self.exact_nodal_displacement = self.exact_displacement(self.nodes)
        self.compute_integration_cells()
        self.compute_shape_functions()
        self.assemble_system()

    def solve(self):
        all_dofs = np.arange(3*self.num_nodes)
        fixed = np.empty(3*self.ghost_indices.size, dtype=int)
        for component in range(3):
            fixed[component::3] = 3*self.ghost_indices+component
        free = np.setdiff1d(all_dofs, fixed, assume_unique=True)
        prescribed = self.exact_nodal_displacement.ravel()[fixed]
        constraint_rows, constraint_columns, constraint_values, rhs = [], [], [], []
        row = 0
        for node in self.boundary_indices:
            support = self.supports[node]
            shape = self.shapes[node]
            for component in range(3):
                constraint_rows.extend(np.full(support.size, row, dtype=int))
                constraint_columns.extend(3*support+component)
                constraint_values.extend(shape)
                rhs.append(self.exact_nodal_displacement[node, component])
                row += 1
        constraint = coo_matrix(
            (constraint_values, (constraint_rows, constraint_columns)),
            shape=(row, 3*self.num_nodes)).tocsr()
        rhs = np.asarray(rhs)
        force_rhs = self.external_force[free]-self.stiffness[free][:, fixed] @ prescribed
        constraint_free = constraint[:, free]
        constraint_rhs = rhs-constraint[:, fixed] @ prescribed
        saddle = bmat([
            [self.stiffness[free][:, free], constraint_free.T],
            [constraint_free, None]], format="csr")
        solution = spsolve(saddle, np.concatenate([force_rhs, constraint_rhs]))
        coefficients = np.zeros(3*self.num_nodes)
        coefficients[fixed] = prescribed
        coefficients[free] = solution[:free.size]
        self.multipliers = solution[free.size:]
        self.displacement_coefficients = coefficients.reshape(self.num_nodes, 3)
        equilibrium = self.stiffness @ coefficients-self.external_force
        equilibrium += constraint.T @ self.multipliers
        constraint_residual = constraint @ coefficients-rhs
        self.residual_norm = np.sqrt(
            np.linalg.norm(equilibrium[free])**2
            + np.linalg.norm(constraint_residual)**2)
        self.relative_residual_norm = self.residual_norm/max(
            np.linalg.norm(force_rhs), 1.0)
        self.evaluate_solution()

    def evaluate_solution(self):
        self.displacement = np.zeros((self.num_nodes, 3))
        self.stress_voigt = np.zeros((self.num_nodes, 6))
        for node in range(self.num_nodes):
            support = self.supports[node]
            coefficients = self.displacement_coefficients[support]
            self.displacement[node] = self.shapes[node] @ coefficients
            displacement_gradient = coefficients.T @ self.gradients[node]
            strain = np.array([
                displacement_gradient[0, 0],
                displacement_gradient[1, 1],
                displacement_gradient[2, 2],
                displacement_gradient[0, 1]+displacement_gradient[1, 0],
                displacement_gradient[1, 2]+displacement_gradient[2, 1],
                displacement_gradient[0, 2]+displacement_gradient[2, 0],
            ])
            self.stress_voigt[node] = self.material_matrix @ strain
        self.pressure = -np.sum(self.stress_voigt[:, :3], axis=1)/3

    def error_metrics(self):
        indices = self.physical_indices
        exact = self.exact_nodal_displacement[indices]
        error = self.displacement[indices]-exact
        volume = self.integration_volume[indices]
        l2 = np.sqrt(np.sum(np.sum(error**2, axis=1)*volume))
        exact_l2 = np.sqrt(np.sum(np.sum(exact**2, axis=1)*volume))
        return {
            "l2_error": float(l2),
            "relative_l2_error": float(l2/max(exact_l2, 1.0e-30)),
            "rms_error": float(np.sqrt(np.mean(error**2))),
            "max_error": float(np.max(np.abs(error))),
        }

    def diagnostics(self):
        result = {
            "partition_error": self.partition_error,
            "linear_reproduction_error": self.linear_reproduction_error,
            "gradient_reproduction_error": self.gradient_reproduction_error,
            "max_moment_condition": np.max(self.moment_conditions),
            "relative_solver_residual": self.relative_residual_norm,
        }
        result.update(self.error_metrics())
        difference = self.stiffness-self.stiffness.T
        result["stiffness_symmetry_error"] = (
            0.0 if difference.nnz == 0 else np.max(np.abs(difference.data)))
        return result

    def quadratic_reproduction_diagnostics(self):
        if self.basis_order != 2:
            raise ValueError("quadratic basis required")
        center = np.argmin(np.sum(self.nodes**2, axis=1))
        support = self.supports[center]
        values = self.nodes[support, 0]**2
        value = self.shapes[center] @ values
        gradient = values @ self.gradients[center]
        hessian = np.einsum("i,ijk->jk", values, self.hessians[center])
        return value, gradient, hessian

    def save_results(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        indices = self.physical_indices
        np.savetxt(folder/"nodes.txt", self.nodes[indices])
        np.savetxt(folder/"disp.txt", self.displacement[indices])
        np.savetxt(folder/"disp_coeff.txt", self.displacement_coefficients[indices])
        np.savetxt(folder/"exact.txt", self.exact_nodal_displacement[indices])
        np.savetxt(folder/"stress.txt", self.stress_voigt[indices])
        np.savetxt(folder/"pressure.txt", self.pressure[indices])
        with (folder/"diagnostics.txt").open("w", encoding="utf-8") as stream:
            for key, value in self.diagnostics().items():
                stream.write("%s = %.16e\n" % (key, value))

    def write_vtk(self, path: Path):
        indices = self.physical_indices
        nodes = self.nodes[indices]
        displacement = self.displacement[indices]
        pressure = self.pressure[indices]
        stress = self.stress_voigt[indices]
        unique = [np.unique(np.round(nodes[:, axis], 12)) for axis in range(3)]
        structured = np.prod([len(item) for item in unique]) == nodes.shape[0]
        if structured:
            lookup = {
                tuple(np.round(point, 12)): index
                for index, point in enumerate(nodes)}
            order = np.array([
                lookup[(x, y, z)]
                for z in unique[2] for y in unique[1] for x in unique[0]],
                dtype=int)
            nodes = nodes[order]
            displacement = displacement[order]
            pressure = pressure[order]
            stress = stress[order]
        magnitude = np.linalg.norm(displacement, axis=1)
        if structured:
            lines = [
                "# vtk DataFile Version 3.0",
                "%s 3-D RKPM %s" % (self.method_name, self.problem),
                "ASCII", "DATASET STRUCTURED_GRID",
                "DIMENSIONS %d %d %d" % tuple(len(item) for item in unique),
                "POINTS %d double" % nodes.shape[0],
            ]
        else:
            lines = [
                "# vtk DataFile Version 3.0",
                "%s 3-D RKPM %s (nonuniform)" % (self.method_name, self.problem),
                "ASCII", "DATASET UNSTRUCTURED_GRID",
                "POINTS %d double" % nodes.shape[0],
            ]
            lines.append("CELLS 0 0")
            lines.append("CELL_TYPES 0")
        lines.extend("%.15e %.15e %.15e" % tuple(point) for point in nodes)
        lines.extend(["POINT_DATA %d" % nodes.shape[0], "VECTORS displacement double"])
        lines.extend("%.15e %.15e %.15e" % tuple(value) for value in displacement)
        lines.extend(["SCALARS displacement_magnitude double 1", "LOOKUP_TABLE default"])
        lines.extend("%.15e" % value for value in magnitude)
        lines.extend(["SCALARS hydrostatic_pressure double 1", "LOOKUP_TABLE default"])
        lines.extend("%.15e" % value for value in pressure)
        lines.extend(["TENSORS stress double"])
        for sxx, syy, szz, sxy, syz, szx in stress:
            lines.extend([
                "%.15e %.15e %.15e" % (sxx, sxy, szx),
                "%.15e %.15e %.15e" % (sxy, syy, syz),
                "%.15e %.15e %.15e" % (szx, syz, szz),
            ])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines)+"\n", encoding="ascii")


def build_cli_parser(method_name: str):
    parser = argparse.ArgumentParser(
        description="Run the %s three-dimensional RKPM solver." % method_name)
    parser.add_argument("--problem", choices=("affine", "sinusoidal", "solenoidal"),
                        default="sinusoidal")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--extent", type=float, default=1.0)
    parser.add_argument("--base-spacing", type=float, default=0.5)
    parser.add_argument("--young-modulus", type=float, default=1.0e5)
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--basis-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--amplitude", type=float, default=0.01)
    parser.add_argument("--stabilization-scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=Path, default=Path("results3d"))
    parser.add_argument("--no-vtk", action="store_true")
    return parser


def run_cli(solver_class, method_name: str):
    arguments = build_cli_parser(method_name).parse_args()
    started = time.time()
    problem = solver_class(
        extent=arguments.extent,
        base_spacing=arguments.base_spacing,
        refinement=arguments.level,
        young_modulus=arguments.young_modulus,
        poisson_ratio=arguments.nu,
        basis_order=arguments.basis_order,
        stabilization_scale=arguments.stabilization_scale,
        problem=arguments.problem,
        amplitude=arguments.amplitude)
    problem.setup_problem()
    problem.solve()
    folder = arguments.output_root/(
        "%s3D-%s-level_%d-order_%d-nu%s" % (
            method_name, arguments.problem, arguments.level,
            arguments.basis_order, format(arguments.nu, ".8g")))
    problem.save_results(folder)
    if not arguments.no_vtk:
        problem.write_vtk(folder/(folder.name+".vtk"))
    print("%s completed in %.2f s" % (method_name, time.time()-started))
    print("Result folder: %s" % folder)
    for key, value in problem.diagnostics().items():
        print("  %s = %.6e" % (key, value))
