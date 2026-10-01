"""Numba-backed finite-strain RKPM assemblers.

The sparse global assembly contract stays identical to the Python assemblers;
the constitutive batch and its consistent tangent are evaluated by the Numba
material kernel.  This keeps the trial-state lifecycle in the common solver.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

try:
    from numba import njit
    AVAILABLE = True
except ImportError:  # pragma: no cover
    AVAILABLE = False

    def njit(*args, **kwargs):
        del kwargs
        if args and callable(args[0]):
            return args[0]
        return lambda function: function

from formulations.finite_strain.kinematics import deformation_gradients
from materials.finite_strain_contracts import FiniteStrainJ2State
from .finite_strain_plasticity import FiniteStrainNIRKPMAssembler
from .finite_strain_plasticity import FiniteStrainAssemblyResult
from .finite_strain_stabilized_plasticity import (
    FiniteStrainNSRKPMAssembler,
    FiniteStrainNSRKPMDEVAssembler,
)


@njit(cache=True)
def finite_strain_reference_assembly_kernel(
        support_offsets, flat_supports, flat_gradients, point_ids, volumes,
        first_piola, dP_dF, dimension, num_dofs, need_tangent):
    """Compiled sparse-operator contraction for the reference weak form."""
    force = np.zeros(num_dofs)
    tangent = np.zeros((num_dofs, num_dofs))
    for local_q in range(point_ids.size):
        point = point_ids[local_q]
        start = support_offsets[point]
        stop = support_offsets[point+1]
        weight = volumes[local_q]
        for left in range(stop-start):
            support_index = start+left
            node = flat_supports[support_index]
            for i in range(dimension):
                value = 0.0
                for A in range(dimension):
                    value += first_piola[local_q, i, A] * flat_gradients[support_index, A]
                force[dimension*node+i] += weight*value
                if need_tangent:
                    for right in range(stop-start):
                        right_index = start+right
                        right_node = flat_supports[right_index]
                        for j in range(dimension):
                            value = 0.0
                            for A in range(dimension):
                                for B in range(dimension):
                                    value += (
                                        flat_gradients[support_index, A]
                                        * dP_dF[local_q, i, A, j, B]
                                        * flat_gradients[right_index, B])
                            tangent[dimension*node+i, dimension*right_node+j] += weight*value
    return force, tangent


def _reference_assembly_result(assembler, coefficients, state_n, *,
                               need_tangent, gradients, F_active, response,
                               active):
    force, tangent = finite_strain_reference_assembly_kernel(
        np.asarray(assembler.support_offsets, dtype=np.int64),
        np.asarray(assembler.flat_supports, dtype=np.int64),
        np.asarray(assembler.flat_gradients[:, :assembler.dimension], dtype=float),
        np.asarray(active, dtype=np.int64),
        np.asarray(assembler.integration_volume[active], dtype=float),
        np.asarray(response.first_piola),
        (np.zeros((active.size, 3, 3, 3, 3), dtype=float) if response.dP_dF is None
         else np.asarray(response.dP_dF)),
        assembler.dimension, assembler.num_dofs, bool(need_tangent))
    state_trial = state_n.with_points(active, response.state_trial)
    return FiniteStrainAssemblyResult(
        internal_force=force,
        tangent=None if not need_tangent else csr_matrix(tangent),
        state_trial=state_trial, active_point_ids=active,
        deformation_gradients=F_active, material_response=response,
        minimum_jacobian=float(np.min(response.jacobian)),
        elastic_energy=float(np.dot(
            assembler.integration_volume[active], response.elastic_energy_density)),
        plastic_point_count=int(np.count_nonzero(response.yielded_this_update)))


def _subcell_arrays(assembler):
    """Pack variable-support Taylor subcells into flat kernel buffers."""
    offsets = [0]
    supports = []
    gradients = []
    volumes = []
    for point in range(assembler.num_nodes):
        support = np.asarray(assembler.supports[point], dtype=np.int64)
        for subcell in range(assembler.subcell_count):
            supports.extend(support.tolist())
            gradients.append(np.asarray(
                assembler._subcell_gradients[point, subcell], dtype=float))
            offsets.append(offsets[-1]+support.size)
            volumes.append(float(assembler._subcell_volumes[
                point*assembler.subcell_count+subcell]))
    return (np.asarray(offsets, dtype=np.int64),
            np.asarray(supports, dtype=np.int64),
            np.vstack(gradients), np.asarray(volumes, dtype=float))


def _subcell_assembly_result(assembler, base, P, A):
    offsets, supports, gradients, volumes = _subcell_arrays(assembler)
    force, tangent = finite_strain_reference_assembly_kernel(
        offsets, supports, gradients,
        np.arange(assembler.num_nodes*assembler.subcell_count, dtype=np.int64),
        volumes, np.asarray(P),
        (np.zeros((P.shape[0], 3, 3, 3, 3), dtype=float)
         if A is None else np.asarray(A)), assembler.dimension,
        assembler.num_dofs, A is not None)
    return FiniteStrainAssemblyResult(
        internal_force=force,
        tangent=None if A is None else csr_matrix(tangent),
        state_trial=base.state_trial,
        active_point_ids=base.active_point_ids,
        deformation_gradients=base.deformation_gradients,
        material_response=base.material_response,
        minimum_jacobian=base.minimum_jacobian,
        elastic_energy=base.elastic_energy,
        plastic_point_count=base.plastic_point_count)


def _subcell_material_result(assembler, coefficients, state_n, *,
                             need_tangent):
    F = assembler._kinematics(coefficients)
    response = assembler.material.integrate(
        F, state_n, need_tangent=need_tangent)
    state_trial = state_n.with_points(assembler._subcell_point_ids,
                                      response.state_trial)
    base = FiniteStrainAssemblyResult(
        internal_force=np.zeros(assembler.num_dofs), tangent=None,
        state_trial=state_trial,
        active_point_ids=assembler._subcell_point_ids,
        deformation_gradients=F, material_response=response,
        minimum_jacobian=float(np.min(response.jacobian)),
        elastic_energy=float(np.dot(
            assembler._subcell_volumes, response.elastic_energy_density)),
        plastic_point_count=int(np.count_nonzero(response.yielded_this_update)))
    return base, response


class NumbaFiniteStrainNIRKPMAssembler(FiniteStrainNIRKPMAssembler):
    """Direct nodal RKPM assembler using a Numba finite-strain material."""

    backend_name = "numba-cpu"

    def __init__(self, *args, **kwargs):
        if not AVAILABLE:
            raise ImportError("the Numba backend requires the 'numba' package")
        super().__init__(*args, **kwargs)

    def assemble(self, coefficients, state_n: FiniteStrainJ2State, *,
                 need_tangent: bool = True):
        u = np.asarray(coefficients, dtype=float)
        if u.shape != (self.num_nodes, self.dimension):
            raise ValueError("coefficients have the wrong shape")
        active = np.asarray(self.integration_indices, dtype=np.int64)
        F_active = deformation_gradients(
            u, [self.supports[index] for index in active],
            [self.gradients[index] for index in active], dimension=self.dimension)
        response = self.material.integrate(
            F_active, state_n.take(active), need_tangent=need_tangent)
        return _reference_assembly_result(
            self, u, state_n, need_tangent=need_tangent,
            gradients=self.gradients, F_active=F_active, response=response,
            active=active)


class NumbaFiniteStrainNSRKPMAssembler(FiniteStrainNSRKPMAssembler):
    """NSRKPM assembler using a Numba finite-strain material."""

    backend_name = "numba-cpu"

    def __init__(self, *args, **kwargs):
        if not AVAILABLE:
            raise ImportError("the Numba backend requires the 'numba' package")
        super().__init__(*args, **kwargs)

    def assemble(self, coefficients, state_n, *, need_tangent=True):
        base, response = _subcell_material_result(
            self, coefficients, state_n, need_tangent=need_tangent)
        return _subcell_assembly_result(
            self, base, response.first_piola,
            None if not need_tangent else response.dP_dF)


class NumbaFiniteStrainNSRKPMDEVAssembler(FiniteStrainNSRKPMDEVAssembler):
    """NSRKPMDEV assembler using a Numba finite-strain material."""

    backend_name = "numba-cpu"

    def __init__(self, *args, **kwargs):
        if not AVAILABLE:
            raise ImportError("the Numba backend requires the 'numba' package")
        super().__init__(*args, **kwargs)

    def assemble(self, coefficients, state_n, *, need_tangent=True):
        base, response = _subcell_material_result(
            self, coefficients, state_n, need_tangent=need_tangent)
        P = response.first_piola.copy()
        A = None if not need_tangent else response.dP_dF.copy()
        Pvol, Avol = self._volumetric_response(
            base.deformation_gradients, self.material.bulk_modulus)
        P -= Pvol
        if A is not None:
            A -= Avol
        return _subcell_assembly_result(self, base, P, A)


__all__ = [
    "AVAILABLE",
    "NumbaFiniteStrainNIRKPMAssembler",
    "NumbaFiniteStrainNSRKPMAssembler",
    "NumbaFiniteStrainNSRKPMDEVAssembler",
    "finite_strain_reference_assembly_kernel",
]
