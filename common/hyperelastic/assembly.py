"""Total-Lagrangian RKPM residual and consistent tangent assembly.

Weak form
---------
The discrete equilibrium (virtual work) statement per integration cell ``K``
with volume ``omega_K`` reads

.. math::

   R = f_{\\mathrm{int}} - f_{\\mathrm{ext}}, \\qquad
   f_{\\mathrm{int}} = \\sum_K \\omega_K\\, B_K^T S_K,

where ``S_K`` is the PK2 stress and ``B_K`` the Green--Lagrange
strain--displacement matrix.  The consistent tangent is

.. math::

   K = \\sum_K \\omega_K\\left( B_K^T D_K B_K + K_K^{\\mathrm{geo}} \\right),
   \\qquad
   K^{\\mathrm{geo}} = \\sum_I \\nabla N_I \\cdot S \\cdot \\nabla N_J \\; \\delta_{ij},

with ``D_K = dS/dE`` the material tangent and ``K^geo`` the geometric
(initial-stress) stiffness assembled from the reference gradients.

Stabilization
-------------
Direct nodal integration under-integrates the weak form; a Taylor
stabilization about each particle restores consistency.  Retaining both the
normalized first moment ``m_a`` and second moment ``M_ab`` of the cell
(clipped boundary cells have non-zero first moments) the stabilized internal
force is

.. math::

   f^{\\mathrm{stab}} = \\sum_K \\gamma\\, \\omega_K\\Big[
     m_a\\, B_{,a}^T S^{\\mathrm{stab}}
   + m_a\\, B^T S^{\\mathrm{stab}}_{,a}
   + M_{ab}\\, B_{,a}^T S^{\\mathrm{stab}}_{,b}\\Big],

where the superscript ``stab`` selects the full material channel
(``full`` mode) or only its isochoric part (``isochoric`` mode) and
``gamma`` is ``stabilization_scale``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .kinematics import (
    b_green_3d,
    b_green_plane_strain,
    deformation_gradient,
    deformation_gradient_gradient,
    green_lagrange_strain_gradient,
)
from .neo_hookean import NeoHookean
from .voigt import PLANE_STRAIN_ACTIVE, strain_to_voigt, stress_from_voigt, stress_to_voigt


@dataclass(frozen=True)
class AssemblyResult:
    """Global equilibrium state at one displacement iterate.

    ``residual = internal_force - external_force``; ``tangent`` is the
    consistent (stabilized) stiffness matrix or ``None`` when only the
    residual was requested.
    """

    residual: np.ndarray
    internal_force: np.ndarray
    tangent: csr_matrix | None
    minimum_jacobian: float
    strain_energy: float


class TotalLagrangianRKPMAssembler:
    """Assemble Neo-Hookean RKPM equilibrium in the reference configuration.

    The stabilization is the complete Taylor product about each particle.  It
    retains both normalized first moments and normalized second moments, so it
    also applies to clipped boundary cells and nonuniform Voronoi cells.
    """

    def __init__(
            self,
            dimension: int,
            supports: list[np.ndarray],
            gradients: list[np.ndarray],
            hessians: list[np.ndarray],
            integration_indices: np.ndarray,
            integration_volume: np.ndarray,
            integration_first_moment: np.ndarray,
            integration_second_moment: np.ndarray,
            material: NeoHookean,
            stabilization_scale: float = 0.0,
            higher_tangent_step: float = 1.0e-7,
            stabilization_mode: str = "isochoric"):
        if dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3")
        if stabilization_scale < 0:
            raise ValueError("stabilization_scale must be non-negative")
        if higher_tangent_step <= 0:
            raise ValueError("higher_tangent_step must be positive")
        if stabilization_mode not in ("none", "full", "isochoric"):
            raise ValueError("stabilization_mode must be none, full, or isochoric")
        self.dimension = dimension
        self.supports = supports
        self.gradients = gradients
        self.hessians = hessians
        self.integration_indices = np.asarray(integration_indices, dtype=int)
        self.integration_volume = np.asarray(integration_volume, dtype=float)
        self.integration_first_moment = np.asarray(
            integration_first_moment, dtype=float)
        self.integration_second_moment = np.asarray(
            integration_second_moment, dtype=float)
        self.material = material
        self.stabilization_scale = float(stabilization_scale)
        self.higher_tangent_step = float(higher_tangent_step)
        self.stabilization_mode = stabilization_mode
        self.num_nodes = len(supports)
        self.num_dofs = self.dimension*self.num_nodes
        self._validate_geometry()

    @classmethod
    def from_2d_solver(
            cls, solver, material: NeoHookean,
            stabilization_scale: float = 0.0,
            higher_tangent_step: float = 1.0e-7,
            stabilization_mode: str = "isochoric"):
        """Adapt the reference geometry precomputed by ``NSRKPMDEV``."""
        return cls(
            dimension=2,
            supports=solver.rkpm_supports,
            gradients=solver.rkpm_gradient,
            hessians=solver.rkpm_hessian,
            integration_indices=solver.integration_node_ind,
            integration_volume=solver.integration_volume,
            integration_first_moment=solver.integration_first_moment,
            integration_second_moment=solver.integration_second_moment,
            material=material,
            stabilization_scale=stabilization_scale,
            higher_tangent_step=higher_tangent_step,
            stabilization_mode=stabilization_mode)

    @classmethod
    def from_3d_solver(
            cls, solver, material: NeoHookean,
            stabilization_scale: float = 0.0,
            higher_tangent_step: float = 1.0e-7,
            stabilization_mode: str = "isochoric"):
        """Adapt the reference geometry precomputed by ``RKPM3DBase``."""
        return cls(
            dimension=3,
            supports=solver.supports,
            gradients=solver.gradients,
            hessians=solver.hessians,
            integration_indices=solver.physical_indices,
            integration_volume=solver.integration_volume,
            integration_first_moment=solver.integration_first_moment,
            integration_second_moment=solver.integration_second_moment,
            material=material,
            stabilization_scale=stabilization_scale,
            higher_tangent_step=higher_tangent_step,
            stabilization_mode=stabilization_mode)

    def _validate_geometry(self):
        if len(self.gradients) != self.num_nodes or len(self.hessians) != self.num_nodes:
            raise ValueError("support, gradient and Hessian lists must have equal length")
        expected_first = (self.num_nodes, self.dimension)
        expected_second = (self.num_nodes, self.dimension, self.dimension)
        if self.integration_volume.shape != (self.num_nodes,):
            raise ValueError("integration_volume has an invalid shape")
        if self.integration_first_moment.shape != expected_first:
            raise ValueError("integration_first_moment has an invalid shape")
        if self.integration_second_moment.shape != expected_second:
            raise ValueError("integration_second_moment has an invalid shape")
        for node in self.integration_indices:
            support_size = len(self.supports[node])
            if self.gradients[node].shape != (support_size, self.dimension):
                raise ValueError(f"invalid gradient shape at integration node {node}")
            if self.hessians[node].shape != (
                    support_size, self.dimension, self.dimension):
                raise ValueError(f"invalid Hessian shape at integration node {node}")
            if self.integration_volume[node] <= 0:
                raise ValueError(f"non-positive integration volume at node {node}")

    def assemble(
            self,
            displacement_coefficients: np.ndarray,
            external_force: np.ndarray | None = None,
            need_tangent: bool = True) -> AssemblyResult:
        """Assemble the stabilized residual and tangent at one iterate.

        Per integration cell the code evaluates, in order:

        1. ``F`` and ``F_,a`` from the RKPM coefficients and derivatives;
        2. the material response ``S``, ``D = dS/dE`` at ``F``;
        3. the strain--displacement matrices ``B``, ``B_,a``;
        4. the standard term ``omega B^T S`` and, if enabled, the Taylor
           stabilization terms with the cell moments ``m``, ``M``;
        5. the tangent ``omega (B^T D B + K_geo)`` plus the consistent
           stabilization tangent (including the third-order term ``H``).
        """
        coefficients = np.asarray(displacement_coefficients, dtype=float)
        if coefficients.shape != (self.num_nodes, self.dimension):
            raise ValueError(
                f"displacement coefficients must have shape "
                f"({self.num_nodes}, {self.dimension})")
        if external_force is None:
            applied_force = np.zeros(self.num_dofs)
        else:
            applied_force = np.asarray(external_force, dtype=float)
            if applied_force.shape != (self.num_dofs,):
                raise ValueError("external force has an invalid shape")

        internal_force = np.zeros(self.num_dofs)
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        minimum_jacobian = np.inf
        strain_energy = 0.0

        for node in self.integration_indices:
            support = np.asarray(self.supports[node], dtype=int)
            local_coefficients = coefficients[support]
            gradient = self.gradients[node]
            hessian = self.hessians[node]
            volume = self.integration_volume[node]
            first = self.integration_first_moment[node]
            second = self.integration_second_moment[node]

            Fsmall = deformation_gradient(local_coefficients, gradient)
            Fgrad_small = deformation_gradient_gradient(local_coefficients, hessian)
            if self.dimension == 2:
                # Embed the 2x2 plane-strain F into a 3x3 tensor so the same
                # 3-D material evaluation is reused for both dimensions.
                Fmaterial = np.eye(3)
                Fmaterial[:2, :2] = Fsmall
                response = self.material.evaluate(Fmaterial)
                active = PLANE_STRAIN_ACTIVE
                stress = stress_to_voigt(response.second_piola)[active]
                stress_iso = stress_to_voigt(response.second_piola_iso)[active]
                tangent = response.tangent[np.ix_(active, active)]
                tangent_iso = response.tangent_iso[np.ix_(active, active)]
                B = self._build_b_plane_strain(Fsmall, gradient)
                Bgrad = self._build_bgrad_plane_strain(
                    Fsmall, Fgrad_small, gradient, hessian)
                Egrad_tensor = green_lagrange_strain_gradient(Fsmall, Fgrad_small)
                egrad = np.array([
                    [item[0, 0], item[1, 1], 2.0*item[0, 1]]
                    for item in Egrad_tensor])
            else:
                Fmaterial = Fsmall
                response = self.material.evaluate(Fmaterial)
                stress = stress_to_voigt(response.second_piola)
                stress_iso = stress_to_voigt(response.second_piola_iso)
                tangent = response.tangent
                tangent_iso = response.tangent_iso
                B = self._build_b_3d(Fsmall, gradient)
                Bgrad = self._build_bgrad_3d(
                    Fsmall, Fgrad_small, gradient, hessian)
                Egrad_tensor = green_lagrange_strain_gradient(Fsmall, Fgrad_small)
                egrad = np.array([strain_to_voigt(item) for item in Egrad_tensor])

            minimum_jacobian = min(minimum_jacobian, response.jacobian)
            strain_energy += volume*response.energy
            # The stabilization channel: full material response (NSRKPM) or
            # isochoric-only response (NSRKPMDEV); "none" disables the terms.
            if self.stabilization_mode == "full":
                stabilization_stress = stress
                stabilization_tangent = tangent
            else:
                stabilization_stress = stress_iso
                stabilization_tangent = tangent_iso
            # S_,a = dS/dE : E_,a  (stress gradient used by the Taylor terms)
            stabilization_stress_grad = egrad @ stabilization_tangent.T
            # Standard direct-nodal-integration internal force  f = omega B^T S
            local_force = volume*(B.T @ stress)

            use_stabilization = (
                self.stabilization_mode != "none"
                and self.stabilization_scale > 0.0)
            if use_stabilization:
                gamma = self.stabilization_scale
                for a in range(self.dimension):
                    # m_a * omega * (B_,a^T S_stab + B^T S_stab_,a)
                    local_force += gamma*volume*first[a]*(
                        Bgrad[a].T @ stabilization_stress)
                    local_force += gamma*volume*first[a]*(
                        B.T @ stabilization_stress_grad[a])
                    for b in range(self.dimension):
                        # M_ab * omega * B_,a^T S_stab_,b
                        local_force += gamma*volume*second[a, b]*(
                            Bgrad[a].T @ stabilization_stress_grad[b])

            local_dofs = self._local_dofs(support)
            internal_force[local_dofs] += local_force

            if not need_tangent:
                continue
            # Material stiffness  omega B^T D B
            local_tangent = volume*(B.T @ tangent @ B)
            # Geometric (initial-stress) stiffness  omega G^T S G (x) I
            local_tangent += volume*self._geometric_matrix(
                gradient, self._in_plane_tensor(response.second_piola))

            if use_stabilization:
                # Third-order material derivative dD/dE (central difference)
                # needed by the stress-gradient part of the stabilized tangent.
                H = self.material.tangent_derivative(
                    Fmaterial,
                    channel=("total" if self.stabilization_mode == "full"
                             else "isochoric"),
                    active=(PLANE_STRAIN_ACTIVE if self.dimension == 2 else None),
                    relative_step=self.higher_tangent_step)
                local_tangent += self._stabilization_tangent(
                    volume, first, second, gradient, hessian,
                    B, Bgrad, stabilization_stress,
                    stabilization_tangent, egrad,
                    stabilization_stress_grad, H)

            rows.extend(np.repeat(local_dofs, local_dofs.size))
            columns.extend(np.tile(local_dofs, local_dofs.size))
            values.extend(local_tangent.ravel())

        tangent_matrix = None
        if need_tangent:
            tangent_matrix = coo_matrix(
                (values, (rows, columns)),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        return AssemblyResult(
            residual=internal_force-applied_force,
            internal_force=internal_force,
            tangent=tangent_matrix,
            minimum_jacobian=float(minimum_jacobian),
            strain_energy=float(strain_energy),
        )

    def _build_b_plane_strain(self, F, gradients):
        """Stack per-support-function plane-strain B blocks into one matrix."""
        return np.hstack([b_green_plane_strain(F, item) for item in gradients])

    def _build_b_3d(self, F, gradients):
        """Stack per-support-function 3-D B blocks into one matrix."""
        return np.hstack([b_green_3d(F, item) for item in gradients])

    def _build_bgrad_plane_strain(self, F, Fgrad, gradients, hessians):
        """Build ``B_,a`` from ``B(F_,a) + B(F, N_,Aa)``.

        Differentiating ``delta E = B delta d`` with respect to the material
        coordinate ``X_a``: ``B_,a`` enters through ``F_,a`` and through the
        shape-function Hessian ``N_,Aa``.
        """
        result = []
        for a in range(2):
            result.append(np.hstack([
                b_green_plane_strain(Fgrad[a], gradients[I])
                + b_green_plane_strain(F, hessians[I, :, a])
                for I in range(gradients.shape[0])]))
        return np.asarray(result)

    def _build_bgrad_3d(self, F, Fgrad, gradients, hessians):
        """Build ``B_,a`` (3-D analogue of ``_build_bgrad_plane_strain``)."""
        result = []
        for a in range(3):
            result.append(np.hstack([
                b_green_3d(Fgrad[a], gradients[I])
                + b_green_3d(F, hessians[I, :, a])
                for I in range(gradients.shape[0])]))
        return np.asarray(result)

    def _local_dofs(self, support):
        """Global DOF indices of a support, interleaved per component.

        DOF ``(node, component)`` maps to ``dimension*node + component``.
        """
        dofs = np.empty(self.dimension*support.size, dtype=int)
        for component in range(self.dimension):
            dofs[component::self.dimension] = self.dimension*support+component
        return dofs

    def _in_plane_tensor(self, tensor):
        """Restrict a 3x3 tensor to the active in-plane block."""
        return tensor[:self.dimension, :self.dimension]

    def _active_stress_tensor(self, vector):
        """Rebuild the stress tensor from the active Voigt vector."""
        if self.dimension == 2:
            return np.array([[vector[0], vector[2]], [vector[2], vector[1]]])
        return stress_from_voigt(vector)

    def _geometric_matrix(self, left_gradients, stress_tensor, right_gradients=None):
        """Geometric stiffness ``K_geo = G^T S G (x) I``.

        The scalar block ``G^T S G`` (reference gradients contracted with the
        stress tensor) is replicated over the displacement components via the
        Kronecker product with the identity, i.e. for one pair of shape
        functions ``(I, J)``: ``K_geo[I i, J j] = G_I^T S G_J delta_ij``.
        """
        if right_gradients is None:
            right_gradients = left_gradients
        scalars = left_gradients @ stress_tensor @ right_gradients.T
        return np.kron(scalars, np.eye(self.dimension))

    @staticmethod
    def _higher_material_matrix(left_B, H, right_B, egrad):
        """Third-order material contribution ``B^T (H : E_,a) B``.

        ``H[alpha, beta, gamma] = dD_alphabeta/dE_gamma`` and
        ``Q[alpha, q] = H[alpha,beta,gamma] egrad[beta] B[gamma,q]``;
        the result is ``left_B^T Q``.
        """
        # Q[alpha,q] = H[alpha,beta,gamma] egrad[beta] B[gamma,q]
        directional_stress = np.einsum("abg,b,gq->aq", H, egrad, right_B)
        return left_B.T @ directional_stress

    def _stabilization_tangent(
            self, volume, first, second, gradient, hessian,
            B, Bgrad, stress_iso, tangent_iso, egrad, siso_grad, H):
        """Consistent linearization of the Taylor stabilization force.

        Linearizing ``f_stab`` (see module docstring) with respect to the
        displacement increment ``delta d`` yields, per cell:

        * ``m_a`` terms: variation of ``B_,a`` (geometric part with the
          Hessian), of ``S_stab`` (``D_stab B delta d``) and of
          ``S_stab_,a = D_stab E_,a`` (which involves ``delta E_,a``, hence
          the third-order tensor ``H``);
        * ``M_ab`` terms: the same three channels with ``B_,a`` on both
          sides.

        The returned matrix is symmetric for a hyperelastic material.
        """
        gamma = self.stabilization_scale
        result = np.zeros((B.shape[1], B.shape[1]))
        stress_iso_tensor = self._active_stress_tensor(stress_iso)
        for a in range(self.dimension):
            # m_a * delta(E)_,a : S_iso
            result += gamma*volume*first[a]*(Bgrad[a].T @ tangent_iso @ B)
            result += gamma*volume*first[a]*(
                self._geometric_matrix(hessian[:, :, a], stress_iso_tensor, gradient)
                + self._geometric_matrix(gradient, stress_iso_tensor, hessian[:, :, a]))

            # m_b * delta(E) : S_iso_,b
            sgrad_tensor = self._active_stress_tensor(siso_grad[a])
            result += gamma*volume*first[a]*(B.T @ tangent_iso @ Bgrad[a])
            result += gamma*volume*first[a]*self._geometric_matrix(
                gradient, sgrad_tensor)
            result += gamma*volume*first[a]*self._higher_material_matrix(
                B, H, B, egrad[a])

            for b in range(self.dimension):
                factor = gamma*volume*second[a, b]
                sgrad_tensor = self._active_stress_tensor(siso_grad[b])
                result += factor*(Bgrad[a].T @ tangent_iso @ Bgrad[b])
                result += factor*(
                    self._geometric_matrix(
                        hessian[:, :, a], sgrad_tensor, gradient)
                    + self._geometric_matrix(
                        gradient, sgrad_tensor, hessian[:, :, a]))
                result += factor*self._higher_material_matrix(
                    Bgrad[a], H, B, egrad[b])
        return result
