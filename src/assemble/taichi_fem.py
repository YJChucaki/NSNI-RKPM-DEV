"""Element-parallel Taichi backend for finite-strain Gauss assembly.

The backend consumes the same element definition, evaluated shape gradients
and integration channels as :class:`FiniteStrainGaussAssembler`.  Taichi owns
only the point calculations and element-local arrays; the shared assembler
performs the deterministic global sparse scatter.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.sparse import coo_matrix

from materials import UpdatedLagrangianNeoHookean
from .updated_lagrangian import SpatialAssemblyResult

try:
    import taichi as ti
except ImportError:  # pragma: no cover - optional dependency
    ti = None


AVAILABLE = ti is not None


if AVAILABLE:
    @ti.data_oriented
    class TaichiFiniteStrainGaussBackend:
        """Parallel element kernels for the decoupled Neo-Hookean material."""

        def __init__(self, assembler):
            if type(assembler.material) is not UpdatedLagrangianNeoHookean:
                raise TypeError(
                    "the Taichi FEM backend currently supports "
                    "UpdatedLagrangianNeoHookean")
            if assembler.nodes_per_element not in (4, 8):
                raise ValueError(
                    "the Taichi FEM backend currently supports TET4 and HEX8")
            self._ensure_cpu_runtime(assembler.assembly_threads)
            self.assembler = assembler
            self.element_count = assembler.element_count
            self.nodes_per_element = assembler.nodes_per_element
            self.local_dof_count = assembler.local_dof_count
            offsets, gradients, weights, parts = self._flatten_channels(
                assembler)
            self.point_count = int(weights.size)

            self.u = ti.field(ti.f64, shape=(assembler.num_nodes, 3))
            self.connectivity = ti.field(
                ti.i32, shape=(self.element_count, self.nodes_per_element))
            self.point_offsets = ti.field(
                ti.i32, shape=self.element_count+1)
            self.gradients = ti.field(
                ti.f64,
                shape=(self.point_count, self.nodes_per_element, 3))
            self.weights = ti.field(ti.f64, shape=self.point_count)
            self.parts = ti.field(ti.i32, shape=self.point_count)
            self.element_force = ti.field(
                ti.f64, shape=(self.element_count, self.local_dof_count))
            self.element_stiffness = ti.field(
                ti.f64,
                shape=(self.element_count, self.local_dof_count,
                       self.local_dof_count))
            self.element_energy = ti.field(ti.f64, shape=self.element_count)
            self.element_jacobian = ti.field(ti.f64, shape=self.element_count)
            self.invalid = ti.field(ti.i32, shape=self.element_count)
            self.mu = float(assembler.material.shear_modulus)
            self.kappa = float(assembler.material.bulk_modulus)

            self.connectivity.from_numpy(np.asarray(
                assembler.connectivity, dtype=np.int32))
            self.point_offsets.from_numpy(offsets)
            self.gradients.from_numpy(gradients)
            self.weights.from_numpy(weights)
            self.parts.from_numpy(parts)

        @staticmethod
        def _ensure_cpu_runtime(thread_count: int) -> None:
            runtime = ti.lang.impl.get_runtime()
            if runtime.prog is not None:
                if runtime.prog.config().arch != ti.cpu:
                    raise RuntimeError(
                        "Taichi is already initialized for a non-CPU backend")
                return
            os.environ.setdefault(
                "TI_OFFLINE_CACHE_FILE_PATH", "/tmp/nsni_taichi_cache")
            ti.init(
                arch=ti.cpu,
                default_fp=ti.f64,
                cpu_max_num_threads=int(thread_count),
                offline_cache=True,
            )

        @staticmethod
        def _flatten_channels(assembler):
            """Pack variable quadrature rules in element-major order."""
            point_offsets = np.zeros(assembler.element_count+1, dtype=np.int32)
            gradients = []
            weights = []
            parts = []
            part_code = {"total": 0, "isochoric": 1, "volumetric": 2}
            for element in range(assembler.element_count):
                for channel in assembler.channels:
                    point_slice = channel.integration.cell_point_slice(element)
                    cell_weights = channel.integration.cells[element].weights
                    for local_point, point in enumerate(range(
                            point_slice.start, point_slice.stop)):
                        gradients.append(channel.approximation.gradients[point])
                        weights.append(cell_weights[local_point])
                        parts.append(part_code[channel.part])
                point_offsets[element+1] = len(weights)
            return (
                point_offsets,
                np.ascontiguousarray(gradients, dtype=np.float64),
                np.ascontiguousarray(weights, dtype=np.float64),
                np.ascontiguousarray(parts, dtype=np.int32),
            )

        @ti.func
        def _contract(self, left, right):
            value = 0.0
            for row, column in ti.ndrange(3, 3):
                value += left[row, column]*right[row, column]
            return value

        @ti.func
        def _deformation_gradient(self, element, point):
            deformation = ti.Matrix.identity(ti.f64, 3)
            for local_node in range(self.nodes_per_element):
                node = self.connectivity[element, local_node]
                for row, column in ti.ndrange(3, 3):
                    deformation[row, column] += (
                        self.u[node, row]
                        * self.gradients[point, local_node, column])
            return deformation

        @ti.func
        def _strain_variation(self, deformation, point, node, component):
            increment = ti.Matrix.zero(ti.f64, 3, 3)
            for column in range(3):
                increment[component, column] = self.gradients[
                    point, node, column]
            return 0.5*(
                deformation.transpose() @ increment
                + increment.transpose() @ deformation)

        @ti.func
        def _stress_and_energy(self, deformation, part):
            jacobian = deformation.determinant()
            C = deformation.transpose() @ deformation
            C_inverse = C.inverse()
            first_invariant = C.trace()
            identity = ti.Matrix.identity(ti.f64, 3)
            jacobian_m23 = jacobian**(-2.0/3.0)
            jacobian_squared = jacobian*jacobian
            stress_iso = self.mu*jacobian_m23*(
                identity-first_invariant*C_inverse/3.0)
            stress_vol = 0.5*self.kappa*(
                jacobian_squared-1.0)*C_inverse
            energy_iso = 0.5*self.mu*(
                jacobian_m23*first_invariant-3.0)
            energy_vol = 0.5*self.kappa*(
                0.5*(jacobian_squared-1.0)-ti.log(jacobian))
            stress = stress_iso+stress_vol
            energy = energy_iso+energy_vol
            if part == 1:
                stress = stress_iso
                energy = energy_iso
            elif part == 2:
                stress = stress_vol
                energy = energy_vol
            return (
                stress, energy, C_inverse, first_invariant,
                jacobian_m23, jacobian_squared)

        @ti.func
        def _tangent_action(
                self, C_inverse, first_invariant, jacobian_m23,
                jacobian_squared, strain_increment, part):
            contraction = self._contract(C_inverse, strain_increment)
            inverse_increment_inverse = (
                C_inverse @ strain_increment @ C_inverse)
            identity = ti.Matrix.identity(ti.f64, 3)
            tangent_iso = self.mu*jacobian_m23*(
                -(2.0/3.0)*contraction*(
                    identity-first_invariant*C_inverse/3.0)
                -(2.0/3.0)*strain_increment.trace()*C_inverse
                +(2.0*first_invariant/3.0)*inverse_increment_inverse)
            tangent_vol = self.kappa*(
                jacobian_squared*contraction*C_inverse
                -(jacobian_squared-1.0)*inverse_increment_inverse)
            result = tangent_iso+tangent_vol
            if part == 1:
                result = tangent_iso
            elif part == 2:
                result = tangent_vol
            return result

        @ti.kernel
        def _assemble_residual(self):
            for element in range(self.element_count):
                self.element_energy[element] = 0.0
                self.element_jacobian[element] = 1.0e300
                self.invalid[element] = 0
                for dof in range(self.local_dof_count):
                    self.element_force[element, dof] = 0.0
                start = self.point_offsets[element]
                stop = self.point_offsets[element+1]
                for point in range(start, stop):
                    deformation = self._deformation_gradient(element, point)
                    jacobian = deformation.determinant()
                    ti.atomic_min(self.element_jacobian[element], jacobian)
                    if jacobian <= 0.0:
                        self.invalid[element] = 1
                    else:
                        part = self.parts[point]
                        stress, energy, _, _, _, _ = self._stress_and_energy(
                            deformation, part)
                        weight = self.weights[point]
                        self.element_energy[element] += weight*energy
                        for local_node in range(self.nodes_per_element):
                            for component in range(3):
                                strain = self._strain_variation(
                                    deformation, point, local_node, component)
                                dof = 3*local_node+component
                                self.element_force[element, dof] += (
                                    weight*self._contract(strain, stress))

        @ti.kernel
        def _assemble_with_tangent(self):
            for element in range(self.element_count):
                self.element_energy[element] = 0.0
                self.element_jacobian[element] = 1.0e300
                self.invalid[element] = 0
                for row in range(self.local_dof_count):
                    self.element_force[element, row] = 0.0
                    for column in range(self.local_dof_count):
                        self.element_stiffness[element, row, column] = 0.0
                start = self.point_offsets[element]
                stop = self.point_offsets[element+1]
                for point in range(start, stop):
                    deformation = self._deformation_gradient(element, point)
                    jacobian = deformation.determinant()
                    ti.atomic_min(self.element_jacobian[element], jacobian)
                    if jacobian <= 0.0:
                        self.invalid[element] = 1
                    else:
                        part = self.parts[point]
                        (stress, energy, C_inverse, first_invariant,
                         jacobian_m23, jacobian_squared) = (
                            self._stress_and_energy(deformation, part))
                        weight = self.weights[point]
                        self.element_energy[element] += weight*energy
                        for row_node in range(self.nodes_per_element):
                            row_gradient = ti.Vector([
                                self.gradients[point, row_node, axis]
                                for axis in range(3)])
                            for row_component in range(3):
                                row_strain = self._strain_variation(
                                    deformation, point, row_node,
                                    row_component)
                                row = 3*row_node+row_component
                                self.element_force[element, row] += (
                                    weight*self._contract(row_strain, stress))
                                for column_node in range(
                                        self.nodes_per_element):
                                    column_gradient = ti.Vector([
                                        self.gradients[
                                            point, column_node, axis]
                                        for axis in range(3)])
                                    geometric = (
                                        row_gradient.dot(
                                            stress @ column_gradient))
                                    for column_component in range(3):
                                        column_strain = self._strain_variation(
                                            deformation, point, column_node,
                                            column_component)
                                        stress_increment = self._tangent_action(
                                            C_inverse, first_invariant,
                                            jacobian_m23, jacobian_squared,
                                            column_strain, part)
                                        value = self._contract(
                                            row_strain, stress_increment)
                                        if row_component == column_component:
                                            value += geometric
                                        column = 3*column_node+column_component
                                        self.element_stiffness[
                                            element, row, column] += weight*value

        def assemble(self, displacement, external_force, need_tangent):
            """Run the parallel kernel and scatter element-local results."""
            self.u.from_numpy(np.ascontiguousarray(displacement, dtype=np.float64))
            if need_tangent:
                self._assemble_with_tangent()
            else:
                self._assemble_residual()
            invalid = self.invalid.to_numpy()
            jacobian = self.element_jacobian.to_numpy()
            if np.any(invalid):
                minimum = float(np.min(jacobian))
                raise ValueError(
                    f"F gradient must have positive det_C; J={minimum}")

            local_force = self.element_force.to_numpy()
            internal_force = np.zeros(self.assembler.num_dofs)
            np.add.at(
                internal_force,
                self.assembler.element_dofs.reshape(-1),
                local_force.reshape(-1))
            tangent = None
            if need_tangent:
                values = self.element_stiffness.to_numpy().reshape(-1)
                tangent = coo_matrix((
                    values,
                    (self.assembler.local_rows.reshape(-1),
                     self.assembler.local_columns.reshape(-1))),
                    shape=(self.assembler.num_dofs,
                           self.assembler.num_dofs)).tocsr()
            return SpatialAssemblyResult(
                residual=internal_force-external_force,
                internal_force=internal_force,
                tangent=tangent,
                minimum_jacobian=float(np.min(jacobian)),
                strain_energy=float(np.sum(self.element_energy.to_numpy())),
            )


else:  # pragma: no cover - importable placeholder without Taichi
    class TaichiFiniteStrainGaussBackend:
        def __init__(self, assembler):
            raise ImportError(
                "the Taichi FEM backend requires the optional 'taichi' package")


__all__ = ["AVAILABLE", "TaichiFiniteStrainGaussBackend"]
