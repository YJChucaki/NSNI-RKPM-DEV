r"""Small-strain elastoplastic RKPM residual and consistent-tangent assembly.

The assembly layer only translates kinematics into material input and material
output into equilibrium operators:

.. math::

   \Delta\varepsilon_q = B_q\,\Delta u,

.. math::

   (\sigma_q, C_q, \bar\varepsilon^p_q) =
   \text{material.integrate}(\Delta\varepsilon_q, \sigma_{q,n},
   \bar\varepsilon^p_{q,n}),

.. math::

   f_{\mathrm{int}} = \sum_q B_q^T \sigma_q\, w_q,
   \qquad
   K_T = \sum_q B_q^T C_q B_q\, w_q.

No hardening formula, return mapping or yield criterion appears here.  Every
integration point is integrated from the **committed** state ``state_n`` with
the total step increment ``u_trial - u_n``; the resulting trial state is
returned, never committed by the assembler.  This makes repeated Newton
residual evaluations idempotent, so a rejected line-search step or a diverging
global iteration cannot accumulate plastic history.

The strain operator and body-force integral are shared with the linear-elastic
assembler, so the engineering-shear Voigt convention is identical on both
paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from core.model import ComputationalModel
from integration.quadrature import (
    QuadratureData,
    resolve_quadrature,
    validate_quadrature_evaluation,
)
from materials.j2_saturation import J2SaturationPlasticity, J2State
from core.tensor import stress_from_voigt, stress_to_voigt

from .elasticity import (
    _vector_dofs,
    assemble_model_body_force,
    assemble_rkpm_elasticity,
    strain_displacement_matrices,
)


#: Voigt rows retained by each supported problem dimension.  Plane strain
#: keeps ``[11, 22, 12]`` and therefore the 3x3 principal block of the 6x6
#: three-dimensional tangent.
_ACTIVE_VOIGT_ROWS = {2: (0, 1, 3), 3: (0, 1, 2, 3, 4, 5)}


@dataclass(frozen=True)
class SmallStrainAssemblyResult:
    """Trial material state and equilibrium operators of one assembly call.

    Attributes
    ----------
    internal_force:
        ``(n_dofs,)`` internal force ``f_int = sum_q w_q B_q^T sigma_q``.
    tangent:
        ``(n_dofs, n_dofs)`` CSR algorithmic tangent.
    state_trial:
        Trial material state obtained from ``state_n``.  It is *not* committed.
    external_force:
        ``(n_dofs,)`` external force declared on the model (body forces).  A
        solver replaces it when it controls the load independently.
    residual:
        ``internal_force - external_force``.
    plastic_point_count:
        Number of integration points that returned on the plastic branch.
        Diagnostic only.
    maximum_local_iterations:
        Largest local Newton iteration count observed.  Diagnostic only.
    """

    internal_force: np.ndarray
    tangent: csr_matrix
    state_trial: J2State
    external_force: np.ndarray
    residual: np.ndarray
    plastic_point_count: int
    maximum_local_iterations: int
    point_tangents: np.ndarray | None = None

    @property
    def num_dofs(self) -> int:
        return int(self.internal_force.size)


def assemble_small_strain_plasticity(
        *,
        num_nodes: int,
        dimension: int,
        quadrature: QuadratureData,
        supports,
        gradients,
        integration_volume: np.ndarray,
        displacement_increment: np.ndarray,
        state_n: J2State,
        material: J2SaturationPlasticity,
        external_force: np.ndarray | None = None) -> SmallStrainAssemblyResult:
    r"""Assemble ``f_int``, ``K_T`` and the trial state for one Newton iterate.

    ``displacement_increment`` must be the total increment from the last
    committed load step, ``u_trial - u_n``.  Passing the current Newton
    correction instead would double-count plastic history.
    """
    dimension = int(dimension)
    if dimension not in _ACTIVE_VOIGT_ROWS:
        raise ValueError("dimension must be 2 or 3")
    if not isinstance(material, J2SaturationPlasticity):
        raise TypeError("material must be a J2SaturationPlasticity")
    if not isinstance(state_n, J2State):
        raise TypeError("state_n must be a J2State")
    num_nodes = int(num_nodes)
    size = num_nodes*dimension
    Δu = np.asarray(displacement_increment, dtype=float).reshape(-1)
    if Δu.shape != (size,):
        raise ValueError(
            "displacement_increment must have one entry per nodal DOF")
    if state_n.point_count != int(quadrature.point_count):
        raise ValueError(
            "state_n must carry one entry per quadrature point: "
            f"{state_n.point_count} != {quadrature.point_count}")
    rows = _ACTIVE_VOIGT_ROWS[dimension]
    V = np.asarray(integration_volume, dtype=float)
    active = np.asarray(quadrature.active, dtype=int)

    strain_increment = np.zeros((active.size, 6))
    operators: list[np.ndarray | None] = [None]*quadrature.point_count
    for index, ip in enumerate(active):
        ip = int(ip)
        B, _ = strain_displacement_matrices(
            gradients[ip], dimension=dimension)
        operators[ip] = B
        strain_increment[index, rows] = (
            B @ Δu[_vector_dofs(supports[ip], dimension)])

    stress, tangent, eqp_trial, is_plastic, local_iterations = (
        material.integrate_with_diagnostics(
            strain_increment,
            state_n.stress[active],
            state_n.equivalent_plastic_strain[active],
        ))

    state_trial = state_n.copy()
    state_trial.stress[active] = stress
    state_trial.equivalent_plastic_strain[active] = eqp_trial

    f_int = np.zeros(size)
    rows_ij: list[int] = []
    columns_ij: list[int] = []
    values_ij: list[float] = []
    for index, ip in enumerate(active):
        ip = int(ip)
        B = operators[ip]
        support = np.asarray(supports[ip], dtype=int)
        dof = _vector_dofs(support, dimension)
        weight = V[ip]
        C = tangent[index][np.ix_(rows, rows)]
        K_I = weight*(B.T @ C @ B)
        f_int[dof] += weight*(B.T @ stress[index, rows])
        rows_ij.extend(np.repeat(dof, dof.size))
        columns_ij.extend(np.tile(dof, dof.size))
        values_ij.extend(K_I.ravel())

    K = coo_matrix(
        (values_ij, (rows_ij, columns_ij)), shape=(size, size)).tocsr()
    if external_force is None:
        f_ext = np.zeros(size)
    else:
        f_ext = np.asarray(external_force, dtype=float).reshape(-1).copy()
        if f_ext.shape != (size,):
            raise ValueError("external_force must have one entry per DOF")
    return SmallStrainAssemblyResult(
        internal_force=f_int,
        tangent=K,
        state_trial=state_trial,
        external_force=f_ext,
        residual=f_int-f_ext,
        plastic_point_count=int(np.count_nonzero(is_plastic)),
        maximum_local_iterations=int(np.max(local_iterations, initial=0)),
        point_tangents=tangent,
    )


class SmallStrainPlasticityRKPMAssembler:
    """State-aware assembler for small-strain J2 RKPM equilibrium.

    The assembler resolves the model quadrature once and exposes the number of
    integration points so the solver can allocate its committed state.
    """

    def __init__(
            self,
            model: ComputationalModel,
            approximation: RkpmApproximationData,
            material: J2SaturationPlasticity,
            stabilization_mode: str = "none",
            stabilization_scale: float = 0.0):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, RkpmApproximationData):
            raise TypeError("approximation must be RkpmApproximationData")
        if not isinstance(material, J2SaturationPlasticity):
            raise TypeError("material must be a J2SaturationPlasticity")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        if model.dimension not in _ACTIVE_VOIGT_ROWS:
            raise ValueError(
                "small-strain J2 assembly supports two and three dimensions")
        if stabilization_mode not in ("none", "full", "isochoric"):
            raise ValueError(
                "stabilization_mode must be none, full, or isochoric")
        if not np.isfinite(stabilization_scale) or stabilization_scale < 0.0:
            raise ValueError("stabilization_scale must be non-negative")
        quadrature = resolve_quadrature(model.nodes, model.integration_data)
        validate_quadrature_evaluation(approximation, quadrature)
        if (stabilization_mode != "none" and stabilization_scale > 0.0
                and not quadrature.supports_taylor_stabilization):
            raise ValueError("Taylor stabilization requires nodal integration")
        self.model = model
        self.approximation = approximation
        self.material = material
        self.quadrature = quadrature
        self.stabilization_mode = stabilization_mode
        self.stabilization_scale = float(stabilization_scale)
        self.stabilization_matrix = self._build_stabilization_matrix()

    @property
    def num_nodes(self) -> int:
        return int(self.model.number_of_nodes)

    @property
    def dimension(self) -> int:
        return int(self.model.dimension)

    @property
    def num_dofs(self) -> int:
        return self.num_nodes*self.dimension

    @property
    def integration_point_count(self) -> int:
        """Number of quadrature points, i.e. the length of every state array."""
        return int(self.quadrature.point_count)

    def initial_state(self) -> J2State:
        """Return the virgin committed state of this discretization."""
        return J2State.zeros(self.integration_point_count)

    def external_force(self) -> np.ndarray:
        """Integrate the model body forces with the linear-elastic routine."""
        return assemble_model_body_force(
            self.model, self.approximation, self.quadrature)

    def assemble(
            self,
            displacement_increment: np.ndarray,
            state_n: J2State,
            *,
            external_force: np.ndarray | None = None,
            need_tangent: bool = True) -> SmallStrainAssemblyResult:
        """Assemble one trial state from the committed state ``state_n``."""
        if external_force is None:
            f_ext = self.external_force()
        else:
            f_ext = external_force
        result = assemble_small_strain_plasticity(
            num_nodes=self.num_nodes,
            dimension=self.dimension,
            quadrature=self.quadrature,
            supports=self.approximation.supports,
            gradients=self.approximation.gradients,
            integration_volume=self.quadrature.weights,
            displacement_increment=displacement_increment,
            state_n=state_n,
            material=self.material,
            external_force=f_ext,
        )
        if self.stabilization_mode == "none" or self.stabilization_scale == 0.0:
            return result
        increment = np.asarray(displacement_increment, dtype=float).reshape(-1)
        f_stab = self.stabilization_matrix @ increment
        internal_force = result.internal_force + f_stab
        tangent = (result.tangent + self.stabilization_matrix).tocsr()
        return SmallStrainAssemblyResult(
            internal_force=internal_force,
            tangent=tangent,
            state_trial=result.state_trial,
            external_force=result.external_force,
            residual=internal_force-result.external_force,
            plastic_point_count=result.plastic_point_count,
            maximum_local_iterations=result.maximum_local_iterations,
            point_tangents=result.point_tangents,
        )

    def _build_stabilization_matrix(self):
        """Build the energy-consistent Taylor stiffness for the selected mode."""
        if self.stabilization_mode == "none" or self.stabilization_scale == 0.0:
            return csr_matrix((self.num_dofs, self.num_dofs))
        active = _ACTIVE_VOIGT_ROWS[self.dimension]
        elastic = self.material.elastic_matrix
        channel = elastic[np.ix_(active, active)]
        if self.stabilization_mode == "isochoric":
            channel = np.zeros_like(channel)
            for column, strain_index in enumerate(active):
                delta = stress_from_voigt(elastic[:, strain_index])
                delta -= np.trace(delta)/3.0*np.eye(3)
                channel[:, column] = stress_to_voigt(delta)[list(active)]
        stiffness = assemble_rkpm_elasticity(
            num_nodes=self.num_nodes,
            dimension=self.dimension,
            supports=self.approximation.supports,
            shapes=self.approximation.values,
            gradients=self.approximation.gradients,
            hessians=self.approximation.hessians,
            integration_indices=self.quadrature.active,
            integration_volume=self.quadrature.weights,
            material_matrix=np.zeros_like(channel),
            first_moment=self.quadrature.first_moments,
            second_moment=self.quadrature.second_moments,
            stabilization_material=channel,
            stabilization_scale=self.stabilization_scale,
        )
        return stiffness.stiffness.tocsr()


__all__ = [
    "SmallStrainAssemblyResult",
    "SmallStrainPlasticityRKPMAssembler",
    "assemble_small_strain_plasticity",
]
