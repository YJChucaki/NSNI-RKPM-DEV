"""Total-Lagrangian RKPM residual and consistent tangent assembly.

Weak form
---------
The discrete equilibrium (virtual work) statement per integration cell ``K``
with V_I ``omega_K`` reads

.. math::

   R = f_{\\mathrm{int}} - f_{\\mathrm{ext}}, \\qquad
   f_{\\mathrm{int}} = \\sum_K \\omega_K\\, B_K^T S_K,

where ``S_K`` is the PK2 S and ``B_K`` the Green--Lagrange
strain--displacement matrix.  The consistent tangent is

.. math::

   K = \\sum_K \\omega_K\\left( B_K^T D_K B_K + K_K^{\\mathrm{geo}} \\right),
   \\qquad
   K^{\\mathrm{geo}} = \\sum_I \\nabla N_I \\cdot S \\cdot \\nabla N_J \\; \\delta_{ij},

with ``D_K = dS/dE`` the material tangent and ``K^geo`` the geometric
(initial-S) stiffness assembled from the reference gradients.

Stabilization
-------------
Direct nodal integration under-integrates the weak form; a Taylor
stabilization about each particle restores consistency.  Retaining both the
normalized m1 moment ``m_a`` and m2 moment ``M_ab`` of the cell
(clipped boundary cells have non-zero m1 moments) the stabilized internal
force is

.. math::

   f^{\\mathrm{stab}} = \\sum_K \\γ\\, \\omega_K\\Big[
     m_a\\, B_{,a}^T S^{\\mathrm{stab}}
   + m_a\\, B^T S^{\\mathrm{stab}}_{,a}
   + M_{ab}\\, B_{,a}^T S^{\\mathrm{stab}}_{,b}\\Big],

where the superscript ``stab`` selects the full material channel
(``full`` mode) or only its isochoric part (``isochoric`` mode) and
``γ`` is ``stabilization_scale``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from core.model import ComputationalModel
from integration.quadrature import (
    resolve_quadrature,
    validate_quadrature_evaluation,
)
from formulations.hyperelastic.kinematics import (
    b_green_3d,
    b_green_plane_strain,
    deformation_gradient,
    deformation_gradient_gradient,
    green_lagrange_strain_gradient,
)
from core.tensor import (
    PLANE_STRAIN_ACTIVE,
    strain_to_voigt,
    stress_from_voigt,
    stress_to_voigt,
)
from formulations.hyperelastic.weak_form import reference_internal_force, reference_tangent
from materials.neo_hookean import NeoHookean
from .elasticity import assemble_model_body_force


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
    retains both normalized m1 moments and normalized m2 moments, so it
    also applies to clipped boundary cells and nonuniform Voronoi cells.
    """

    def __init__(
            self,
            model: ComputationalModel,
            approximation: RkpmApproximationData,
            material: NeoHookean,
            stabilization_scale: float = 0.0,
            higher_tangent_step: float = 1.0e-7,
            stabilization_mode: str = "isochoric"):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, RkpmApproximationData):
            raise TypeError("approximation must be RkpmApproximationData")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        if model.dimension not in (2, 3):
            raise ValueError("model dimension must be 2 or 3")
        if stabilization_scale < 0:
            raise ValueError("stabilization_scale must be non-negative")
        if higher_tangent_step <= 0:
            raise ValueError("higher_tangent_step must be positive")
        if stabilization_mode not in ("none", "full", "isochoric"):
            raise ValueError("stabilization_mode must be none, full, or isochoric")
        quadrature = resolve_quadrature(model.nodes, model.integration_data)
        validate_quadrature_evaluation(approximation, quadrature)
        if (not quadrature.is_nodal and stabilization_scale > 0.0
                and stabilization_mode != "none"):
            raise ValueError(
                "Taylor stabilization requires nodal integration; "
                "background-cell Gauss quadrature must use "
                "stabilization_scale=0 or stabilization_mode='none'")
        self.model = model
        self.quadrature = quadrature
        self.approximation = approximation
        self.dimension = model.dimension
        self.num_points = quadrature.point_count
        shape_data = approximation.shape_data
        self.support_offsets = shape_data.offsets
        self.flat_supports = shape_data.flat_supports
        self.flat_gradients = shape_data.flat_gradients
        self.flat_hessians = shape_data.flat_hessians
        if self.flat_gradients is None or self.flat_hessians is None:
            raise ValueError(
                "total-Lagrangian assembly requires gradients and Hessians")
        self.supports = shape_data.supports
        self.gradients = shape_data.gradients
        self.hessians = shape_data.hessians
        self.integration_indices = quadrature.active.copy()
        self.integration_volume = quadrature.weights.copy()
        self.integration_first_moment = quadrature.first_moments.copy()
        self.integration_second_moment = quadrature.second_moments.copy()
        self.material = material
        self.stabilization_scale = float(stabilization_scale)
        self.higher_tangent_step = float(higher_tangent_step)
        self.stabilization_mode = stabilization_mode
        self.num_nodes = model.number_of_nodes
        self.num_dofs = self.dimension*self.num_nodes
        self._validate_geometry()
        self.model_external_force = assemble_model_body_force(
            model, approximation, quadrature)

    def _validate_geometry(self):
        if len(self.supports) != self.num_points:
            raise ValueError(
                "approximation must have one evaluation per integration point")
        if (len(self.gradients) != self.num_points
                or len(self.hessians) != self.num_points):
            raise ValueError("support, grad_φ_I and Hessian lists must have equal length")
        expected_first = (self.num_points, self.dimension)
        expected_second = (self.num_points, self.dimension, self.dimension)
        if self.integration_volume.shape != (self.num_points,):
            raise ValueError("integration_volume has an invalid shape")
        if self.integration_first_moment.shape != expected_first:
            raise ValueError("integration_first_moment has an invalid shape")
        if self.integration_second_moment.shape != expected_second:
            raise ValueError("integration_second_moment has an invalid shape")
        for node in self.integration_indices:
            support_size = len(self.supports[node])
            if self.gradients[node].shape != (support_size, self.dimension):
                raise ValueError(f"invalid grad_φ_I shape at integration node {node}")
            if self.hessians[node].shape != (
                    support_size, self.dimension, self.dimension):
                raise ValueError(f"invalid Hessian shape at integration node {node}")
            if self.integration_volume[node] <= 0:
                raise ValueError(f"non-positive integration V_I at node {node}")

    def assemble(
            self,
            displacement_coefficients: np.ndarray,
            external_force: np.ndarray | None = None,
            need_tangent: bool = True) -> AssemblyResult:
        """Assemble the stabilized residual and tangent at one iterate.

        Per integration cell the code evaluates, in order:

        1. ``F`` and ``F_,a`` from the RKPM u and derivatives;
        2. the material resp ``S``, ``D = dS/dE`` at ``F``;
        3. the strain--displacement matrices ``B``, ``B_,a``;
        4. the standard term ``omega B^T S`` and, if enabled, the Taylor
           stabilization terms with the cell moments ``m``, ``M``;
        5. the tangent ``omega (B^T D B + K_geo)`` plus the consistent
           stabilization tangent (including the third-order term ``H``).
        """
        u = np.asarray(displacement_coefficients, dtype=float)
        if u.shape != (self.num_nodes, self.dimension):
            raise ValueError(
                f"displacement u must have shape "
                f"({self.num_nodes}, {self.dimension})")
        if external_force is None:
            f_ext = self.model_external_force
        else:
            f_add = np.asarray(external_force, dtype=float)
            if f_add.shape != (self.num_dofs,):
                raise ValueError("external force has an invalid shape")
            f_ext = self.model_external_force+f_add

        f_int = np.zeros(self.num_dofs)
        rows: list[int] = []
        columns: list[int] = []
        values: list[float] = []
        J_min = np.inf
        W = 0.0

        for node in self.integration_indices:
            support = np.asarray(self.supports[node], dtype=int)
            u_I = u[support]
            grad_φ_I = self.gradients[node]
            hess_φ_I = self.hessians[node]
            V_I = self.integration_volume[node]
            m1 = self.integration_first_moment[node]
            m2 = self.integration_second_moment[node]

            # Kinematics at X_I:
            # F = I + sum_A u_A (x) Grad(phi_A),
            # F_,a = sum_A u_A (x) Grad(phi_A)_,a.
            F = deformation_gradient(u_I, grad_φ_I)
            grad_F = deformation_gradient_gradient(u_I, hess_φ_I)
            if self.dimension == 2:
                # Embed the 2x2 plane-strain F into a 3x3 tensor so the same
                # 3-D material evaluation is reused for both dimensions.
                F_3d = np.eye(3)
                F_3d[:2, :2] = F
                resp = self.material.evaluate(F_3d)
                active = PLANE_STRAIN_ACTIVE
                S = stress_to_voigt(resp.second_piola)[active]
                S_iso = stress_to_voigt(resp.second_piola_iso)[active]
                D = resp.tangent[np.ix_(active, active)]
                D_iso = resp.tangent_iso[np.ix_(active, active)]
                B = self._build_b_plane_strain(F, grad_φ_I)
                grad_B = self._build_bgrad_plane_strain(
                    F, grad_F, grad_φ_I, hess_φ_I)
                grad_E_GL = green_lagrange_strain_gradient(F, grad_F)
                grad_e_GL = np.array([
                    [item[0, 0], item[1, 1], 2.0*item[0, 1]]
                    for item in grad_E_GL])
            else:
                F_3d = F
                resp = self.material.evaluate(F_3d)
                S = stress_to_voigt(resp.second_piola)
                S_iso = stress_to_voigt(resp.second_piola_iso)
                D = resp.tangent
                D_iso = resp.tangent_iso
                B = self._build_b_3d(F, grad_φ_I)
                grad_B = self._build_bgrad_3d(
                    F, grad_F, grad_φ_I, hess_φ_I)
                grad_E_GL = green_lagrange_strain_gradient(F, grad_F)
                grad_e_GL = np.array([strain_to_voigt(item) for item in grad_E_GL])

            J_min = min(J_min, resp.jacobian)
            # Pi_int = sum_I V_I Psi(F_I): stored strain energy.
            W += V_I*resp.energy
            # The stabilization channel: full material resp (NSRKPM) or
            # isochoric-only resp (NSRKPMDEV); "none" disables the terms.
            if self.stabilization_mode == "full":
                S_stab = S
                D_stab = D
            else:
                S_stab = S_iso
                D_stab = D_iso
            # S_,a = (dS/dE):E_,a = D:E_,a (stress derivative used by
            # the Taylor terms).
            grad_S_stab = grad_e_GL @ D_stab.T
            # Standard direct-nodal-integration internal force  f = omega B^T S
            f_I = reference_internal_force(B, S, V_I)

            use_stab = (
                self.stabilization_mode != "none"
                and self.stabilization_scale > 0.0)
            if use_stab:
                γ = self.stabilization_scale
                for a in range(self.dimension):
                    # m_a * omega * (B_,a^T S_stab + B^T S_stab_,a)
                    f_I += γ*V_I*m1[a]*(
                        grad_B[a].T @ S_stab)
                    f_I += γ*V_I*m1[a]*(
                        B.T @ grad_S_stab[a])
                    for b in range(self.dimension):
                        # M_ab * omega * B_,a^T S_stab_,b
                        f_I += γ*V_I*m2[a, b]*(
                            grad_B[a].T @ grad_S_stab[b])

            dof_I = self._local_dofs(support)
            f_int[dof_I] += f_I

            if not need_tangent:
                continue
            # Material stiffness  omega B^T D B
            K_I = reference_tangent(
                B, D, grad_φ_I, self._in_plane_tensor(resp.second_piola), V_I)

            if use_stab:
                # Third-order material derivative dD/dE (central difference)
                # needed by the S-grad_φ_I part of the stabilized tangent.
                H = self.material.tangent_derivative(
                    F_3d,
                    channel=("total" if self.stabilization_mode == "full"
                             else "isochoric"),
                    active=(PLANE_STRAIN_ACTIVE if self.dimension == 2 else None),
                    relative_step=self.higher_tangent_step)
                K_I += self._stabilization_tangent(
                    V_I, m1, m2, grad_φ_I, hess_φ_I,
                    B, grad_B, S_stab,
                    D_stab, grad_e_GL,
                    grad_S_stab, H)

            rows.extend(np.repeat(dof_I, dof_I.size))
            columns.extend(np.tile(dof_I, dof_I.size))
            values.extend(K_I.ravel())

        K_T = None
        if need_tangent:
            K_T = coo_matrix(
                (values, (rows, columns)),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        return AssemblyResult(
            residual=f_int-f_ext,
            internal_force=f_int,
            tangent=K_T,
            minimum_jacobian=float(J_min),
            strain_energy=float(W),
        )

    def _build_b_plane_strain(self, F, grad_φ_I):
        """Stack per-support-function plane-strain B blocks into one matrix."""
        return np.hstack([b_green_plane_strain(F, g_I) for g_I in grad_φ_I])

    def _build_b_3d(self, F, grad_φ_I):
        """Stack per-support-function 3-D B blocks into one matrix."""
        return np.hstack([b_green_3d(F, g_I) for g_I in grad_φ_I])

    def _build_bgrad_plane_strain(self, F, grad_F, grad_φ_I, hess_φ_I):
        """Build ``B_,a`` from ``B(F_,a) + B(F, N_,Aa)``.

        Differentiating ``delta E = B delta d`` with respect to the material
        coordinate ``X_a``: ``B_,a`` enters through ``F_,a`` and through the
        shape-function Hessian ``N_,Aa``.
        """
        result = []
        for a in range(2):
            result.append(np.hstack([
                b_green_plane_strain(grad_F[a], grad_φ_I[I])
                + b_green_plane_strain(F, hess_φ_I[I, :, a])
                for I in range(grad_φ_I.shape[0])]))
        return np.asarray(result)

    def _build_bgrad_3d(self, F, grad_F, grad_φ_I, hess_φ_I):
        """Build ``B_,a`` (3-D analogue of ``_build_bgrad_plane_strain``)."""
        result = []
        for a in range(3):
            result.append(np.hstack([
                b_green_3d(grad_F[a], grad_φ_I[I])
                + b_green_3d(F, hess_φ_I[I, :, a])
                for I in range(grad_φ_I.shape[0])]))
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
        """Rebuild the S tensor from the active Voigt vector."""
        if self.dimension == 2:
            return np.array([[vector[0], vector[2]], [vector[2], vector[1]]])
        return stress_from_voigt(vector)

    def _geometric_matrix(self, left_gradients, stress_tensor, right_gradients=None):
        """Geometric stiffness ``K_geo = G^T S G (x) I``.

        The scalar block ``G^T S G`` (reference gradients contracted with the
        S tensor) is replicated over the displacement components via the
        Kronecker product with the identity, i.e. for one pair of shape
        functions ``(I, J)``: ``K_geo[I i, J j] = G_I^T S G_J delta_ij``.
        """
        if right_gradients is None:
            right_gradients = left_gradients
        scalars = left_gradients @ stress_tensor @ right_gradients.T
        return np.kron(scalars, np.eye(self.dimension))

    @staticmethod
    def _higher_material_matrix(left_B, H, right_B, grad_e_GL):
        """Third-order material contribution ``B^T (H : E_,a) B``.

        ``H[alpha, beta, γ] = dD_alphabeta/dE_gamma`` and
        ``Q[alpha, q] = H[alpha,beta,γ] grad_e_GL[beta] B[γ,q]``;
        the result is ``left_B^T Q``.
        """
        # Q[alpha,q] = H[alpha,beta,γ] grad_e_GL[beta] B[γ,q]
        directional_stress = np.einsum("abg,b,gq->aq", H, grad_e_GL, right_B)
        return left_B.T @ directional_stress

    def _stabilization_tangent(
            self, V_I, m1, m2, grad_φ_I, hess_φ_I,
            B, Bgrad, S_iso, tangent_iso, grad_e_GL, siso_grad, H):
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
        γ = self.stabilization_scale
        result = np.zeros((B.shape[1], B.shape[1]))
        stress_iso_tensor = self._active_stress_tensor(S_iso)
        for a in range(self.dimension):
            # m_a * delta(E)_,a : S_iso
            result += γ*V_I*m1[a]*(Bgrad[a].T @ tangent_iso @ B)
            result += γ*V_I*m1[a]*(
                self._geometric_matrix(hess_φ_I[:, :, a], stress_iso_tensor, grad_φ_I)
                + self._geometric_matrix(grad_φ_I, stress_iso_tensor, hess_φ_I[:, :, a]))

            # m_b * delta(E) : S_iso_,b
            sgrad_tensor = self._active_stress_tensor(siso_grad[a])
            result += γ*V_I*m1[a]*(B.T @ tangent_iso @ Bgrad[a])
            result += γ*V_I*m1[a]*self._geometric_matrix(
                grad_φ_I, sgrad_tensor)
            result += γ*V_I*m1[a]*self._higher_material_matrix(
                B, H, B, grad_e_GL[a])

            for b in range(self.dimension):
                factor = γ*V_I*m2[a, b]
                sgrad_tensor = self._active_stress_tensor(siso_grad[b])
                result += factor*(Bgrad[a].T @ tangent_iso @ Bgrad[b])
                result += factor*(
                    self._geometric_matrix(
                        hess_φ_I[:, :, a], sgrad_tensor, grad_φ_I)
                    + self._geometric_matrix(
                        grad_φ_I, sgrad_tensor, hess_φ_I[:, :, a]))
                result += factor*self._higher_material_matrix(
                    Bgrad[a], H, B, grad_e_GL[b])
        return result
