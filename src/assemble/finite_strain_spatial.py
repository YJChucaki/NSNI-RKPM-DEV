"""Spatial weak-form adapter for the finite-strain J2 material contract."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

from formulations.finite_strain.kinematics import deformation_gradients
from .finite_strain_plasticity import (
    FiniteStrainAssemblyResult,
    FiniteStrainPlasticityRKPMAssembler,
)


class FiniteStrainSpatialRKPMAssembler(FiniteStrainPlasticityRKPMAssembler):
    """Assemble the same constitutive update in the current configuration.

    The class reuses V1 geometry and state validation but evaluates the
    residual as ``w0*J*sigma:g``.  Its directional tangent differentiates
    ``J``, ``sigma`` and the pushed-forward shape gradient explicitly.  The
    resulting operators are equivalent to the reference ``P-F`` form for the
    same point data and committed state.
    """

    def assemble(self, coefficients, state_n, *, need_tangent=True):
        u = np.asarray(coefficients, dtype=float)
        if u.shape != (self.num_nodes, self.dimension):
            raise ValueError(
                f"coefficients must have shape ({self.num_nodes}, {self.dimension})")
        if state_n.point_count != self.num_points:
            raise ValueError("state_n must contain one entry per integration point")
        active = np.asarray(self.integration_indices, dtype=int)
        F_active = deformation_gradients(
            u, [self.supports[index] for index in active],
            [self.gradients[index] for index in active], dimension=self.dimension)
        response = self.material.integrate(
            F_active, state_n.take(active), need_tangent=need_tangent)
        state_trial = state_n.with_points(active, response.state_trial)
        f_int = np.zeros(self.num_dofs)
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        for local_point, point in enumerate(active):
            support = self.supports[point]
            G = self.gradients[point]
            G3 = np.zeros((support.size, 3))
            G3[:, :self.dimension] = G
            F = F_active[local_point]
            F_inv = np.linalg.inv(F)
            J = response.jacobian[local_point]
            sigma = response.cauchy[local_point]
            g = G3@F_inv
            dofs = self._local_dofs(support)
            local_force = float(self.integration_volume[point])*J*np.einsum(
                "ij,qj->qi", sigma, g)[:, :self.dimension]
            f_int[dofs] += local_force.reshape(-1)
            if need_tangent:
                if response.dP_dF is None:
                    raise RuntimeError("material omitted tangent")
                local_tangent = np.empty((dofs.size, dofs.size))
                P = response.first_piola[local_point]
                tangent_P = response.dP_dF[local_point]
                for column in range(dofs.size):
                    particle, component = divmod(column, self.dimension)
                    dF = np.zeros((3, 3))
                    dF[component, :self.dimension] = G[particle]
                    L = dF@F_inv
                    dP = np.einsum("iAjB,jB->iA", tangent_P, dF)
                    dsigma = ((dP@F.T+P@dF.T)/J
                              -np.trace(L)*sigma)
                    dg = -g@L
                    column_force = float(self.integration_volume[point])*J* (
                        np.trace(L)*np.einsum("ij,qj->qi", sigma, g)
                        +np.einsum("ij,qj->qi", dsigma, g)
                        +np.einsum("ij,qj->qi", sigma, dg))[:, :self.dimension]
                    local_tangent[:, column] = column_force.reshape(-1)
                for row_index, row in enumerate(dofs):
                    for column_index, column in enumerate(dofs):
                        rows.append(int(row)); columns.append(int(column))
                        values.append(float(local_tangent[row_index, column_index]))
        tangent = None
        if need_tangent:
            tangent = coo_matrix(
                (values, (rows, columns)),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        return FiniteStrainAssemblyResult(
            internal_force=f_int, tangent=tangent, state_trial=state_trial,
            active_point_ids=active, deformation_gradients=F_active,
            material_response=response,
            minimum_jacobian=float(np.min(response.jacobian)),
            elastic_energy=float(np.dot(
                self.integration_volume[active],
                response.elastic_energy_density)),
            plastic_point_count=int(np.count_nonzero(response.yielded_this_update)),
        )


__all__ = ["FiniteStrainSpatialRKPMAssembler"]
