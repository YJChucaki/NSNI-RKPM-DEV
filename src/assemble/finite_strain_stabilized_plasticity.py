"""Taylor-stabilized finite-strain J2 RKPM assembly.

The stabilization is evaluated from the same discrete constitutive map as the
standard ``P-F`` residual.  Nodal committed states are reconstructed through
the RKPM support, so the stress gradient includes both deformation and history
variation.  The tangent is a directional derivative of the complete discrete
residual, which also covers the return-map branch changes consistently.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

from materials.finite_strain_contracts import FiniteStrainJ2State
from .finite_strain_plasticity import (
    FiniteStrainAssemblyResult,
    FiniteStrainPlasticityRKPMAssembler,
)


class FiniteStrainStabilizedPlasticityRKPMAssembler(
        FiniteStrainPlasticityRKPMAssembler):
    """Finite-strain J2 assembler with NSRKPM Taylor stabilization.

    ``stabilization_mode='full'`` is NSRKPM and ``'isochoric'`` is
    NSRKPMDEV.  The first version is intentionally nodal-only: one committed
    material state is required at every active RKPM node.
    """

    def __init__(self, model, approximation, material, *,
                 stabilization_mode: str = "full",
                 stabilization_scale: float = 1.0,
                 tangent_step: float = 1.0e-7):
        if stabilization_mode not in ("full", "isochoric"):
            raise ValueError("stabilization_mode must be full or isochoric")
        if not np.isfinite(stabilization_scale) or stabilization_scale < 0.0:
            raise ValueError("stabilization_scale must be non-negative")
        if not np.isfinite(tangent_step) or tangent_step <= 0.0:
            raise ValueError("tangent_step must be positive")
        super().__init__(
            model, approximation, material, integration_method="NIRKPM")
        if self.num_points != self.num_nodes:
            raise ValueError(
                "finite-strain NSRKPM requires one nodal state per model node")
        if not self.quadrature.supports_taylor_stabilization:
            raise ValueError("finite-strain NSRKPM requires nodal integration")
        if any(item.shape != (support.size, self.dimension, self.dimension)
               for item, support in zip(self.hessians, self.supports)):
            raise ValueError("approximation Hessians have invalid shapes")
        if any(item.shape != (support.size,) for item, support in
               zip(self.values, self.supports)):
            raise ValueError("approximation values have invalid shapes")
        self.stabilization_mode = stabilization_mode
        self.stabilization_scale = float(stabilization_scale)
        self.tangent_step = float(tangent_step)

    def _selected_piola(self, response, F):
        if self.stabilization_mode == "full":
            return response.first_piola
        # tau_dev F^{-T}; this is the isochoric/deviatoric NSRKPMDEV channel.
        tau_dev = response.kirchhoff - np.trace(response.kirchhoff, axis1=1,
                                                 axis2=2)[:, None, None]/3.0*np.eye(3)
        return np.einsum("qij,qjk->qik", tau_dev, np.transpose(
            np.linalg.inv(F), (0, 2, 1)))

    def _stable_internal_force(self, standard):
        active = np.asarray(self.integration_indices, dtype=int)
        F = standard.deformation_gradients
        response = standard.material_response
        selected = self._selected_piola(response, F)
        by_point = {int(point): index for index, point in enumerate(active)}
        if set(by_point) != set(range(self.num_points)):
            raise ValueError("NSRKPM requires all nodal points to be active")
        f_stab = np.zeros(self.num_dofs)
        for local_q, point in enumerate(active):
            support = self.supports[point]
            G = self.gradients[point]
            H = self.hessians[point]
            m1 = self.quadrature.first_moments[point]
            m2 = self.quadrature.second_moments[point]
            P = selected[local_q]
            # Reconstruct the committed-state constitutive field over the
            # support. This includes the spatial gradient of plastic history.
            P_support = np.asarray([
                selected[by_point[int(node)]] for node in support])
            grad_P = np.einsum("sij,sb->bij", P_support, G)
            grad_G = H
            local = np.einsum("ij,sj->si", P, G)
            for a in range(self.dimension):
                local += self.stabilization_scale*m1[a]*(
                    np.einsum("ij,sj->si", P, grad_G[:, :, a])
                    + np.einsum("ij,sj->si", grad_P[a], G))
                for b in range(self.dimension):
                    local += self.stabilization_scale*m2[a, b]*np.einsum(
                        "ij,sj->si", grad_P[b], grad_G[:, :, a])
            dofs = self._local_dofs(support)
            # The first term above is the standard force and must not be
            # counted twice when adding only the Taylor correction.
            local -= np.einsum("ij,sj->si", P, G)
            f_stab[dofs] += (self.integration_volume[point]*local).reshape(-1)
        return f_stab

    def _residual_only(self, u, state_n):
        standard = super().assemble(u, state_n, need_tangent=False)
        return standard, standard.internal_force + self._stable_internal_force(standard)

    def assemble(self, coefficients, state_n: FiniteStrainJ2State, *,
                 need_tangent: bool = True):
        u = np.asarray(coefficients, dtype=float)
        standard, internal = self._residual_only(u, state_n)
        tangent = None
        if need_tangent:
            rows = []
            columns = []
            values = []
            scale = max(float(np.linalg.norm(u)), 1.0)
            step = self.tangent_step*scale
            for dof in range(self.num_dofs):
                direction = np.zeros_like(u).reshape(-1)
                direction[dof] = step
                plus = self._residual_only((u.reshape(-1)+direction).reshape(u.shape),
                                           state_n)[1]
                minus = self._residual_only((u.reshape(-1)-direction).reshape(u.shape),
                                            state_n)[1]
                column = (plus-minus)/(2.0*step)
                rows.extend(np.arange(self.num_dofs))
                columns.extend(np.full(self.num_dofs, dof, dtype=int))
                values.extend(column)
        if need_tangent:
            tangent = coo_matrix(
                (values, (rows, columns)),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        return FiniteStrainAssemblyResult(
            internal_force=internal,
            tangent=tangent,
            state_trial=standard.state_trial,
            active_point_ids=standard.active_point_ids,
            deformation_gradients=standard.deformation_gradients,
            material_response=standard.material_response,
            minimum_jacobian=standard.minimum_jacobian,
            elastic_energy=standard.elastic_energy,
            plastic_point_count=standard.plastic_point_count)


class FiniteStrainNSRKPMAssembler(FiniteStrainStabilizedPlasticityRKPMAssembler):
    def __init__(self, model, approximation, material, **kwargs):
        super().__init__(model, approximation, material,
                         stabilization_mode="full", **kwargs)


class FiniteStrainNSRKPMDEVAssembler(FiniteStrainStabilizedPlasticityRKPMAssembler):
    def __init__(self, model, approximation, material, **kwargs):
        super().__init__(model, approximation, material,
                         stabilization_mode="isochoric", **kwargs)


__all__ = [
    "FiniteStrainStabilizedPlasticityRKPMAssembler",
    "FiniteStrainNSRKPMAssembler",
    "FiniteStrainNSRKPMDEVAssembler",
]
