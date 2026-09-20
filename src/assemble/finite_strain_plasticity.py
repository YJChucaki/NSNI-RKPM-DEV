"""Reference-configuration RKPM assembly for finite-strain J2 plasticity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from core.model import ComputationalModel
from formulations.finite_strain.kinematics import deformation_gradients
from integration.quadrature import (
    resolve_quadrature,
    validate_quadrature_evaluation,
)
from materials.finite_strain_contracts import (
    FiniteStrainJ2State,
    FiniteStrainMaterialResponse,
)
from .elasticity import _vector_dofs, assemble_model_body_force


def _readonly(value, *, dtype=float):
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class FiniteStrainAssemblyResult:
    """Internal operators and trial state for one displacement iterate."""

    internal_force: np.ndarray
    tangent: csr_matrix | None
    state_trial: FiniteStrainJ2State
    active_point_ids: np.ndarray
    deformation_gradients: np.ndarray
    material_response: FiniteStrainMaterialResponse
    minimum_jacobian: float
    elastic_energy: float
    plastic_point_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "internal_force", _readonly(self.internal_force))
        if self.tangent is not None:
            object.__setattr__(self, "tangent", self.tangent.tocsr().copy())
        object.__setattr__(self, "active_point_ids",
                           _readonly(self.active_point_ids, dtype=int))
        object.__setattr__(self, "deformation_gradients",
                           _readonly(self.deformation_gradients))

    @property
    def num_dofs(self) -> int:
        return int(self.internal_force.size)


class FiniteStrainPlasticityRKPMAssembler:
    """Assemble the V1 reference ``P-F`` weak form.

    The default uses background-cell Gauss quadrature. Direct nodal integration
    is selected explicitly by :class:`FiniteStrainNIRKPMAssembler`. Taylor
    stabilization remains a separate formulation because plastic history
    gradients require an additional constitutive derivation.
    """

    def __init__(
            self, model: ComputationalModel,
            approximation: RkpmApproximationData, material: Any, *,
            integration_method: Literal["GAUSS", "NIRKPM"] = "GAUSS"):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, RkpmApproximationData):
            raise TypeError("approximation must be RkpmApproximationData")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        if model.dimension not in (2, 3):
            raise ValueError("finite-strain assembly supports dimension 2 or 3")
        quadrature = resolve_quadrature(model.nodes, model.integration_data)
        validate_quadrature_evaluation(approximation, quadrature)
        method = str(integration_method).upper()
        if method not in ("GAUSS", "NIRKPM"):
            raise ValueError("integration_method must be GAUSS or NIRKPM")
        if method == "GAUSS" and quadrature.is_nodal:
            raise ValueError(
                "GAUSS finite-strain plasticity requires background-cell quadrature")
        if method == "NIRKPM" and not quadrature.is_nodal:
            raise ValueError("NIRKPM requires direct nodal integration data")
        if not callable(getattr(material, "integrate", None)):
            raise TypeError("material must provide integrate")
        if not callable(getattr(material, "initial_state", None)):
            raise TypeError("material must provide initial_state")
        self.model = model
        self.approximation = approximation
        self.material = material
        self.quadrature = quadrature
        self.integration_method = method
        self.dimension = int(model.dimension)
        self.num_nodes = int(model.number_of_nodes)
        self.num_dofs = self.num_nodes*self.dimension
        self.num_points = int(quadrature.point_count)
        self.integration_indices = quadrature.active.copy()
        self.integration_volume = quadrature.weights.copy()
        shape_data = approximation.shape_data
        self.support_offsets = shape_data.offsets
        self.flat_supports = shape_data.flat_supports
        self.flat_values = shape_data.flat_values
        self.flat_gradients = shape_data.flat_gradients
        self.flat_hessians = shape_data.flat_hessians
        if self.flat_gradients is None or self.flat_hessians is None:
            raise ValueError(
                "finite-strain assembly requires gradients and Hessians")
        self.supports = shape_data.supports
        self.values = shape_data.values
        self.gradients = shape_data.gradients
        self.hessians = shape_data.hessians
        self._validate_geometry()
        self.model_external_force = assemble_model_body_force(
            model, approximation, quadrature)

    def _validate_geometry(self) -> None:
        if len(self.supports) != self.num_points or len(self.gradients) != self.num_points:
            raise ValueError("approximation must have one support and gradient per point")
        for point in self.integration_indices:
            support = self.supports[point]
            gradient = self.gradients[point]
            if gradient.shape != (support.size, self.dimension):
                raise ValueError(f"invalid gradient shape at integration point {point}")
            if np.any(support < 0) or np.any(support >= self.num_nodes):
                raise ValueError(f"support index out of range at point {point}")
            if not np.all(np.isfinite(gradient)):
                raise ValueError(f"non-finite gradient at point {point}")
            if self.integration_volume[point] <= 0.0:
                raise ValueError(f"non-positive integration weight at point {point}")

    def initial_state(self) -> FiniteStrainJ2State:
        return self.material.initial_state(self.num_points)

    def external_force(self) -> np.ndarray:
        """Return body forces declared on the model, if any."""
        return self.model_external_force.copy()

    def _local_dofs(self, support: np.ndarray) -> np.ndarray:
        return _vector_dofs(support, self.dimension)

    def assemble(
            self, coefficients: np.ndarray, state_n: FiniteStrainJ2State,
            *, need_tangent: bool = True) -> FiniteStrainAssemblyResult:
        u = np.asarray(coefficients, dtype=float)
        if u.shape != (self.num_nodes, self.dimension):
            raise ValueError(
                f"coefficients must have shape ({self.num_nodes}, {self.dimension})")
        if not isinstance(state_n, FiniteStrainJ2State):
            raise TypeError("state_n must be a FiniteStrainJ2State")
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
            gradient = self.gradients[point]
            weight = float(self.integration_volume[point])
            dofs = self._local_dofs(support)
            P = response.first_piola[local_point, :self.dimension, :self.dimension]
            local_force = weight*np.einsum(
                "iA,qA->qi", P, gradient)
            f_int[dofs] += local_force.reshape(-1)
            if need_tangent:
                if response.dP_dF is None:
                    raise RuntimeError("material omitted tangent")
                A = response.dP_dF[
                    local_point, :self.dimension, :self.dimension,
                    :self.dimension, :self.dimension]
                local_tangent = weight*np.einsum(
                    "iAjB,qA,rB->qirj",
                    A, gradient, gradient)
                local_tangent = local_tangent.reshape(dofs.size, dofs.size)
                rows.extend(np.repeat(dofs, dofs.size).tolist())
                columns.extend(np.tile(dofs, dofs.size).tolist())
                values.extend(local_tangent.reshape(-1).tolist())
        tangent = None
        if need_tangent:
            tangent = coo_matrix(
                (values, (rows, columns)),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        return FiniteStrainAssemblyResult(
            internal_force=f_int,
            tangent=tangent,
            state_trial=state_trial,
            active_point_ids=active,
            deformation_gradients=F_active,
            material_response=response,
            minimum_jacobian=float(np.min(response.jacobian)),
            elastic_energy=float(np.dot(
                self.integration_volume[active],
                response.elastic_energy_density)),
            plastic_point_count=int(np.count_nonzero(response.yielded_this_update)),
        )


class FiniteStrainNIRKPMAssembler(FiniteStrainPlasticityRKPMAssembler):
    """Finite-strain J2 assembler using direct nodal RKPM integration."""

    def __init__(self, model: ComputationalModel,
                 approximation: RkpmApproximationData, material: Any):
        super().__init__(
            model, approximation, material, integration_method="NIRKPM")


__all__ = [
    "FiniteStrainAssemblyResult",
    "FiniteStrainNIRKPMAssembler",
    "FiniteStrainPlasticityRKPMAssembler",
]
