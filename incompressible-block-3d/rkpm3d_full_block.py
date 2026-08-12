"""Shared three-dimensional RKPM model for the full incompressible block.

Unlike the quarter-symmetry benchmark, this model discretises the complete
block: ``x, y in [-L, L]``, ``z in [0, L]`` with no symmetry reduction.
Pressure ``P`` acts on the central ``L x L`` part of the top face.  The bottom
has ``u_z = 0`` and three rigid-body modes are removed by ``u_x = u_y = 0`` at
the bottom-centre point and ``u_y = 0`` at the bottom point ``(L, 0, 0)``.
Point A is the top-centre point ``(0, 0, L)``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import spsolve

from rkpm3d_common import RKPM3DBase


REFERENCE_COMPRESSION_A = 0.2165


class FullIncompressibleBlock3D(RKPM3DBase):
    """Full (non-symmetric) small-strain model of the 3-D compression block."""

    def __init__(
            self,
            method_name: str,
            stabilization_mode: str,
            length: float = 1.0,
            pressure_load: float = 80.0,
            base_spacing: float = 0.5,
            refinement: int = 0,
            young_modulus: float = 240.56839,
            poisson_ratio: float = 0.4999,
            basis_order: int = 1,
            stabilization_scale: float = 1.0):
        if length <= 0 or pressure_load <= 0:
            raise ValueError("length and pressure_load must be positive")
        super().__init__(
            method_name=method_name,
            stabilization_mode=stabilization_mode,
            extent=length,
            base_spacing=base_spacing,
            refinement=refinement,
            ghost_layers=0,
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
            basis_order=basis_order,
            stabilization_scale=stabilization_scale,
            problem="affine")
        self.problem = "full-block"
        self.length = float(length)
        self.pressure_load = float(pressure_load)

    def create_grid(self):
        cells = int(round(self.length/self.spacing))
        if cells < 2 or not np.isclose(cells*self.spacing, self.length):
            raise ValueError("length/base spacing must produce at least two cells")
        lateral = np.linspace(-self.length, self.length, 2*cells+1)
        vertical = np.linspace(0.0, self.length, cells+1)
        grid = np.meshgrid(lateral, lateral, vertical, indexing="ij")
        self.nodes = np.column_stack([component.ravel() for component in grid])
        self.num_nodes = self.nodes.shape[0]
        self.physical_flag = np.ones(self.num_nodes, dtype=bool)
        self.physical_indices = np.arange(self.num_nodes)
        self.ghost_indices = np.zeros(0, dtype=int)
        tolerance = 1.0e-10*self.spacing
        self.boundary_flag = (
            np.any(np.abs(np.abs(self.nodes[:, :2])-self.length) <= tolerance,
                   axis=1)
            | (self.nodes[:, 2] <= tolerance)
            | (self.nodes[:, 2] >= self.length-tolerance))
        self.boundary_indices = np.where(self.boundary_flag)[0]
        self.particle_volume = np.zeros(self.num_nodes)

    def compute_integration_cells(self):
        count = self.num_nodes
        self.integration_volume = np.zeros(count)
        self.integration_first_moment = np.zeros((count, 3))
        self.integration_second_moment = np.zeros((count, 3, 3))
        half = self.spacing/2
        for node, point in enumerate(self.nodes):
            lower = np.array([
                max(-half, -self.length-point[0]),
                max(-half, -self.length-point[1]),
                max(-half, -point[2]),
            ])
            upper = np.array([
                min(half, self.length-point[0]),
                min(half, self.length-point[1]),
                min(half, self.length-point[2]),
            ])
            widths = upper-lower
            first = (lower+upper)/2
            diagonal_second = (lower**2+lower*upper+upper**2)/3
            second = np.outer(first, first)
            np.fill_diagonal(second, diagonal_second)
            self.integration_volume[node] = np.prod(widths)
            self.integration_first_moment[node] = first
            self.integration_second_moment[node] = second
        # The RKPM moment matrix uses the same clipped nodal-cell measures.
        self.particle_volume = self.integration_volume.copy()

    def _surface_cell_area_in_loaded_patch(self, point):
        half = self.spacing/2
        patch_limit = self.length/2
        widths = []
        for coordinate in point[:2]:
            lower = max(-half, -patch_limit-coordinate)
            upper = min(half, patch_limit-coordinate)
            widths.append(max(upper-lower, 0.0))
        return widths[0]*widths[1]

    def assemble_system(self):
        rows, columns, values = [], [], []
        external_force = np.zeros(3*self.num_nodes)
        stabilization_material = self.stabilization_material()
        self.loaded_surface_area = 0.0
        tolerance = 1.0e-10*self.spacing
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
                            B_gradient[a].T
                            @ stabilization_material @ B_gradient[b])
                local += self.stabilization_scale*volume*stabilization
            local_dofs = np.empty(3*support.size, dtype=int)
            for component in range(3):
                local_dofs[component::3] = 3*support+component
            rows.extend(np.repeat(local_dofs, local_dofs.size))
            columns.extend(np.tile(local_dofs, local_dofs.size))
            values.extend(local.ravel())

            if abs(self.nodes[node, 2]-self.length) <= tolerance:
                area = self._surface_cell_area_in_loaded_patch(self.nodes[node])
                if area > 0.0:
                    external_force[3*support+2] -= (
                        shape*self.pressure_load*area)
                    self.loaded_surface_area += area

        size = 3*self.num_nodes
        stiffness = coo_matrix(
            (values, (rows, columns)), shape=(size, size)).tocsr()
        self.stiffness = 0.5*(stiffness+stiffness.T)
        self.external_force = external_force

    def setup_problem(self):
        self.create_grid()
        self.build_material_matrices()
        self.compute_integration_cells()
        self.compute_shape_functions()
        self.assemble_system()

    def _essential_constraint_matrix(self):
        rows, columns, values = [], [], []
        row = 0
        tolerance = 1.0e-10*self.spacing
        bottom_centre = np.array([0.0, 0.0, 0.0])
        bottom_rigid = np.array([self.length, 0.0, 0.0])
        for node, point in enumerate(self.nodes):
            fixed_components = np.zeros(3, dtype=bool)
            if point[2] <= tolerance:
                fixed_components[2] = True
            if np.max(np.abs(point-bottom_centre)) <= tolerance:
                fixed_components[:2] = True
            if np.max(np.abs(point-bottom_rigid)) <= tolerance:
                fixed_components[1] = True
            if not np.any(fixed_components):
                continue
            support = self.supports[node]
            shape = self.shapes[node]
            for component in np.where(fixed_components)[0]:
                rows.extend(np.full(support.size, row, dtype=int))
                columns.extend(3*support+component)
                values.extend(shape)
                row += 1
        return coo_matrix(
            (values, (rows, columns)),
            shape=(row, 3*self.num_nodes)).tocsr()

    def solve(self):
        constraint = self._essential_constraint_matrix()
        saddle = bmat([
            [self.stiffness, constraint.T],
            [constraint, None],
        ], format="csr")
        rhs = np.concatenate([
            self.external_force, np.zeros(constraint.shape[0])])
        solution = spsolve(saddle, rhs)
        if not np.isfinite(solution).all():
            raise RuntimeError(
                f"{self.method_name} full-block system is singular or non-finite")
        coefficients = solution[:3*self.num_nodes]
        self.multipliers = solution[3*self.num_nodes:]
        self.displacement_coefficients = coefficients.reshape(self.num_nodes, 3)
        equilibrium = (
            self.stiffness @ coefficients-self.external_force
            + constraint.T @ self.multipliers)
        constraint_residual = constraint @ coefficients
        self.residual_norm = np.sqrt(
            np.linalg.norm(equilibrium)**2
            + np.linalg.norm(constraint_residual)**2)
        self.relative_residual_norm = self.residual_norm/max(
            np.linalg.norm(self.external_force), 1.0)
        self.evaluate_solution()
        self.point_a_index = int(np.argmin(np.sum(
            (self.nodes-np.array([0.0, 0.0, self.length]))**2, axis=1)))
        self.compression_at_a = float(-self.displacement[self.point_a_index, 2])

    def diagnostics(self):
        difference = self.stiffness-self.stiffness.T
        symmetry_error = (
            0.0 if difference.nnz == 0 else np.max(np.abs(difference.data)))
        total_force = -float(np.sum(self.external_force[2::3]))
        return {
            "compression_at_a": self.compression_at_a,
            "reference_compression": REFERENCE_COMPRESSION_A,
            "relative_reference_error": abs(
                self.compression_at_a-REFERENCE_COMPRESSION_A)
                / REFERENCE_COMPRESSION_A,
            "loaded_surface_area": self.loaded_surface_area,
            "total_applied_force": total_force,
            "expected_full_force": self.pressure_load*self.length**2,
            "partition_error": self.partition_error,
            "linear_reproduction_error": self.linear_reproduction_error,
            "gradient_reproduction_error": self.gradient_reproduction_error,
            "max_moment_condition": float(np.max(self.moment_conditions)),
            "relative_solver_residual": self.relative_residual_norm,
            "stiffness_symmetry_error": symmetry_error,
        }

    def save_results(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        np.savetxt(folder/"nodes.txt", self.nodes)
        np.savetxt(folder/"disp.txt", self.displacement)
        np.savetxt(folder/"disp_coeff.txt", self.displacement_coefficients)
        np.savetxt(folder/"stress.txt", self.stress_voigt)
        np.savetxt(folder/"pressure.txt", self.pressure)
        with (folder/"diagnostics.txt").open("w", encoding="utf-8") as stream:
            for key, value in self.diagnostics().items():
                stream.write(f"{key} = {value:.16e}\n")
        with (folder/"run_parameters.txt").open("w", encoding="utf-8") as stream:
            stream.write(f"method = {self.method_name}\n")
            stream.write(f"length = {self.length:.16e}\n")
            stream.write(f"pressure_load = {self.pressure_load:.16e}\n")
            stream.write(f"young_modulus = {self.young_modulus:.16e}\n")
            stream.write(f"poisson_ratio = {self.poisson_ratio:.16e}\n")
            stream.write(f"refinement = {self.refinement}\n")
            stream.write(f"spacing = {self.spacing:.16e}\n")


def full_block_cli_parser(method_name):
    parser = argparse.ArgumentParser(
        description=f"Run the {method_name} 3-D full incompressible block")
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--length", type=float, default=1.0)
    parser.add_argument("--pressure", type=float, default=80.0)
    parser.add_argument("--base-spacing", type=float, default=0.5)
    parser.add_argument("--young-modulus", type=float, default=240.56839)
    parser.add_argument("--nu", type=float, default=0.4999)
    parser.add_argument("--stabilization-scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=Path,
                        default=Path("results3d")/"full-block")
    parser.add_argument("--no-vtk", action="store_true")
    return parser


def run_full_block_cli(solver_class, method_name):
    arguments = full_block_cli_parser(method_name).parse_args()
    started = time.time()
    solver = solver_class(
        length=arguments.length,
        pressure_load=arguments.pressure,
        base_spacing=arguments.base_spacing,
        refinement=arguments.level,
        young_modulus=arguments.young_modulus,
        poisson_ratio=arguments.nu,
        stabilization_scale=arguments.stabilization_scale)
    solver.setup_problem()
    solver.solve()
    folder = arguments.output_root/(
        f"{method_name}3D-full-block-level_{arguments.level}"
        f"-nu{arguments.nu:g}")
    solver.save_results(folder)
    if not arguments.no_vtk:
        solver.write_vtk(folder/(folder.name+".vtk"))
    print(f"{method_name} full block completed in {time.time()-started:.2f} s")
    print("Result folder:", folder)
    for key, value in solver.diagnostics().items():
        print(f"  {key} = {value:.6e}")
