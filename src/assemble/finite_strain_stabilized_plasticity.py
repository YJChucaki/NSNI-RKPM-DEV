"""Finite-strain J2 NSRKPM Taylor subcell assembly."""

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
    """NSRKPM assembler with independent, moment-matched subcell history."""

    state_layout_version = "ns-subcell-v1"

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
        super().__init__(model, approximation, material, integration_method="NIRKPM")
        if self.num_points != self.num_nodes or not self.quadrature.supports_taylor_stabilization:
            raise ValueError("finite-strain NSRKPM requires all nodal integration points")
        self.stabilization_mode = stabilization_mode
        self.stabilization_scale = float(stabilization_scale)
        self.tangent_step = float(tangent_step)
        self.subcell_count = 1 + 2*self.dimension
        self._subcell_offsets, self._subcell_weights = self._make_subcells()
        self._subcell_gradients = self._make_subcell_gradients()
        self._subcell_volumes = np.repeat(
            self.integration_volume/self.subcell_count, self.subcell_count)
        self._subcell_point_ids = np.arange(
            self.num_nodes*self.subcell_count, dtype=int)
        # The solver/checkpoint contract counts constitutive points, not
        # nodal control volumes.  Geometry arrays above remain node-indexed.
        self.num_points = int(self._subcell_point_ids.size)

    def _make_subcells(self):
        offsets = np.zeros((self.num_nodes, self.subcell_count, self.dimension))
        weights = np.full((self.num_nodes, self.subcell_count),
                          1.0/self.subcell_count)
        for point in range(self.num_nodes):
            first = self.quadrature.first_moments[point]
            covariance = (self.quadrature.second_moments[point]
                          - np.outer(first, first))
            covariance = 0.5*(covariance+covariance.T)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            if np.min(eigenvalues) < -1.0e-10:
                raise ValueError("nodal cell covariance must be positive semidefinite")
            root = (eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0.0)))
                    @ eigenvectors.T)
            offsets[point, 0] = first
            for axis in range(self.dimension):
                direction = np.sqrt(self.dimension*self.stabilization_scale)*root[:, axis]
                offsets[point, 1+2*axis] = first-direction
                offsets[point, 2+2*axis] = first+direction
        return offsets, weights

    def _make_subcell_gradients(self):
        gradients = np.empty((self.num_nodes, self.subcell_count), dtype=object)
        for point in range(self.num_nodes):
            G = self.gradients[point]
            H = self.hessians[point]
            for subcell, offset in enumerate(self._subcell_offsets[point]):
                gradients[point, subcell] = G + np.einsum("sab,b->sa", H, offset)
        return gradients

    @property
    def subcell_offsets(self):
        return self._subcell_offsets.copy()

    @property
    def subcell_weights(self):
        return self._subcell_weights.copy()

    def initial_state(self) -> FiniteStrainJ2State:
        return self.material.initial_state(self.num_nodes*self.subcell_count)

    def _kinematics(self, coefficients):
        u = np.asarray(coefficients, dtype=float)
        if u.shape != (self.num_nodes, self.dimension):
            raise ValueError("coefficients have the wrong shape")
        F = []
        for point in range(self.num_nodes):
            support = self.supports[point]
            local = u[support]
            for subcell in range(self.subcell_count):
                gradient = self._subcell_gradients[point, subcell]
                F2 = np.eye(3)
                F2[:self.dimension, :self.dimension] += local.T@gradient
                F.append(F2)
        return np.asarray(F)

    @staticmethod
    def _volumetric_response(F, bulk_modulus):
        inverse_transpose = np.transpose(np.linalg.inv(F), (0, 2, 1))
        pressure = bulk_modulus*np.log(np.linalg.det(F))
        Pvol = pressure[:, None, None]*inverse_transpose
        Avol = np.empty((F.shape[0], 3, 3, 3, 3))
        for q in range(F.shape[0]):
            invt = inverse_transpose[q]
            inverse = np.linalg.inv(F[q])
            for j in range(3):
                for B in range(3):
                    dF = np.zeros((3, 3)); dF[j, B] = 1.0
                    Avol[q, :, :, j, B] = (
                        bulk_modulus*np.trace(inverse@dF)*invt
                        - pressure[q]*invt@dF.T@invt)
        return Pvol, Avol

    def assemble(self, coefficients, state_n: FiniteStrainJ2State, *,
                 need_tangent: bool = True):
        expected = self.num_nodes*self.subcell_count
        if state_n.point_count != expected:
            raise ValueError("state_n must use the ns-subcell-v1 state layout")
        F = self._kinematics(coefficients)
        response = self.material.integrate(F, state_n, need_tangent=need_tangent)
        P = response.first_piola.copy()
        A = response.dP_dF.copy() if need_tangent else None
        if self.stabilization_mode == "isochoric":
            Pvol, Avol = self._volumetric_response(F, self.material.bulk_modulus)
            P -= Pvol
            if need_tangent:
                A -= Avol
        f_int = np.zeros(self.num_dofs)
        rows, columns, values = [], [], []
        for point in range(self.num_nodes):
            support = self.supports[point]
            dofs = self._local_dofs(support)
            for subcell in range(self.subcell_count):
                q = point*self.subcell_count+subcell
                gradient = self._subcell_gradients[point, subcell]
                weight = self._subcell_volumes[q]
                local_force = weight*np.einsum(
                    "iA,sA->si", P[q, :self.dimension, :self.dimension],
                    gradient)
                f_int[dofs] += local_force.reshape(-1)
                if need_tangent:
                    local_A = A[q, :self.dimension, :self.dimension,
                                :self.dimension, :self.dimension]
                    local_tangent = weight*np.einsum(
                        "iAjB,sA,rB->sirj", local_A, gradient, gradient)
                    rows.extend(np.repeat(dofs, dofs.size).tolist())
                    columns.extend(np.tile(dofs, dofs.size).tolist())
                    values.extend(local_tangent.reshape(-1).tolist())
        tangent = None if not need_tangent else coo_matrix(
            (values, (rows, columns)),
            shape=(self.num_dofs, self.num_dofs)).tocsr()
        state_trial = state_n.with_points(self._subcell_point_ids,
                                          response.state_trial)
        return FiniteStrainAssemblyResult(
            internal_force=f_int, tangent=tangent, state_trial=state_trial,
            active_point_ids=self._subcell_point_ids,
            deformation_gradients=F, material_response=response,
            minimum_jacobian=float(np.min(response.jacobian)),
            elastic_energy=float(np.dot(
                self._subcell_volumes, response.elastic_energy_density)),
            plastic_point_count=int(np.count_nonzero(
                response.yielded_this_update)))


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
