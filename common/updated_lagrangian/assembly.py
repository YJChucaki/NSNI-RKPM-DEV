"""Spatial RKPM residual and consistent updated-Lagrangian tangent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .kinematics import (
    deformation_kinematics,
    deviatoric,
    spatial_shape_kinematics,
)
from .material import UpdatedLagrangianNeoHookean
from .voigt import strain_to_voigt, stress_from_voigt


@dataclass(frozen=True)
class SpatialAssemblyResult:
    """Equilibrium state assembled in the current configuration."""

    residual: np.ndarray
    internal_force: np.ndarray
    tangent: csr_matrix | None
    minimum_jacobian: float
    strain_energy: float


class UpdatedLagrangianRKPMAssembler:
    r"""Two- or three-dimensional RKPM assembler for the spatial weak form.

    The standard term is

    ``sum_K omega_K J_K A_K:sigma_K``.

    The optional NSRKPMDEV correction is

    ``sum_K omega_K J_K M_K**ab A_dev_,a:sigma_iso_,b``.

    ``M`` must be the normalized second moment about the integration point;
    the corresponding normalized first moment is therefore zero.  This is the
    centering assumption used in the supplied updated-Lagrangian derivation.
    """

    def __init__(
            self,
            supports: list[np.ndarray],
            gradients: list[np.ndarray],
            hessians: list[np.ndarray],
            integration_volume: np.ndarray,
            centered_second_moment: np.ndarray,
            material: UpdatedLagrangianNeoHookean,
            stabilization_scale: float = 1.0,
            stabilization_mode: str = "isochoric",
            higher_tangent_step: float = 1.0e-6,
            dimension: int = 2):
        if dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3")
        if stabilization_scale < 0.0:
            raise ValueError("stabilization_scale must be non-negative")
        if higher_tangent_step <= 0.0:
            raise ValueError("higher_tangent_step must be positive")
        if stabilization_mode not in ("none", "full", "isochoric"):
            raise ValueError("stabilization_mode must be none, full, or isochoric")
        self.supports = [np.asarray(item, dtype=int) for item in supports]
        self.gradients = [np.asarray(item, dtype=float) for item in gradients]
        self.hessians = [np.asarray(item, dtype=float) for item in hessians]
        self.integration_volume = np.asarray(integration_volume, dtype=float)
        self.centered_second_moment = np.asarray(
            centered_second_moment, dtype=float)
        self.material = material
        self.stabilization_scale = float(stabilization_scale)
        self.stabilization_mode = stabilization_mode
        self.higher_tangent_step = float(higher_tangent_step)
        self.dimension = int(dimension)
        self.num_nodes = len(self.supports)
        self.num_dofs = self.dimension*self.num_nodes
        self.integration_indices = np.arange(self.num_nodes, dtype=int)
        self._validate_geometry()

    @classmethod
    def from_centered_2d_geometry(
            cls, geometry, material: UpdatedLagrangianNeoHookean,
            stabilization_scale: float = 1.0,
            stabilization_mode: str = "isochoric",
            higher_tangent_step: float = 1.0e-6):
        return cls(
            supports=geometry.integration_supports,
            gradients=geometry.integration_gradients,
            hessians=geometry.integration_hessians,
            integration_volume=geometry.integration_volume,
            centered_second_moment=geometry.centered_second_moment,
            material=material,
            stabilization_scale=stabilization_scale,
            stabilization_mode=stabilization_mode,
            higher_tangent_step=higher_tangent_step,
            dimension=2,
        )

    @classmethod
    def from_centered_3d_geometry(
            cls, geometry, material: UpdatedLagrangianNeoHookean,
            stabilization_scale: float = 1.0,
            stabilization_mode: str = "isochoric",
            higher_tangent_step: float = 1.0e-6):
        """Adapt a centered-cell three-dimensional RKPM geometry."""
        return cls(
            supports=geometry.integration_supports,
            gradients=geometry.integration_gradients,
            hessians=geometry.integration_hessians,
            integration_volume=geometry.integration_volume,
            centered_second_moment=geometry.centered_second_moment,
            material=material,
            stabilization_scale=stabilization_scale,
            stabilization_mode=stabilization_mode,
            higher_tangent_step=higher_tangent_step,
            dimension=3,
        )

    def _validate_geometry(self) -> None:
        if len(self.gradients) != self.num_nodes or len(self.hessians) != self.num_nodes:
            raise ValueError("support, gradient and Hessian lists must have equal length")
        if self.integration_volume.shape != (self.num_nodes,):
            raise ValueError("integration_volume has an invalid shape")
        expected_moment = (self.num_nodes, self.dimension, self.dimension)
        if self.centered_second_moment.shape != expected_moment:
            raise ValueError("centered_second_moment has an invalid shape")
        for point in self.integration_indices:
            support_size = self.supports[point].size
            if self.gradients[point].shape != (support_size, self.dimension):
                raise ValueError(f"invalid gradient shape at point {point}")
            if self.hessians[point].shape != (
                    support_size, self.dimension, self.dimension):
                raise ValueError(f"invalid Hessian shape at point {point}")
            if self.integration_volume[point] <= 0.0:
                raise ValueError(f"non-positive integration volume at point {point}")
            moment = self.centered_second_moment[point]
            if not np.allclose(moment, moment.T, atol=1.0e-13):
                raise ValueError(f"second moment is not symmetric at point {point}")
            if np.min(np.linalg.eigvalsh(moment)) < -1.0e-12:
                raise ValueError(f"second moment is not positive semidefinite at point {point}")

    def assemble(
            self, displacement_coefficients: np.ndarray,
            external_force: np.ndarray | None = None,
            need_tangent: bool = True) -> SpatialAssemblyResult:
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

        for point in self.integration_indices:
            support = self.supports[point]
            local_coefficients = coefficients[support]
            gradient = self.gradients[point]
            hessian = self.hessians[point]
            volume = self.integration_volume[point]
            moment = self.centered_second_moment[point]
            local_force, local_tangent, jacobian, energy = self._point_response(
                local_coefficients, gradient, hessian, volume, moment,
                need_tangent)
            local_dofs = self._local_dofs(support)
            internal_force[local_dofs] += local_force
            minimum_jacobian = min(minimum_jacobian, jacobian)
            strain_energy += volume*energy
            if need_tangent:
                rows.extend(np.repeat(local_dofs, local_dofs.size))
                columns.extend(np.tile(local_dofs, local_dofs.size))
                values.extend(local_tangent.ravel())

        tangent = None
        if need_tangent:
            tangent = coo_matrix(
                (values, (rows, columns)),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        return SpatialAssemblyResult(
            residual=internal_force-applied_force,
            internal_force=internal_force,
            tangent=tangent,
            minimum_jacobian=float(minimum_jacobian),
            strain_energy=float(strain_energy),
        )

    def _point_response(
            self, coefficients, gradients, hessians, volume, moment,
            need_tangent):
        F, Fgrad = deformation_kinematics(coefficients, gradients, hessians)
        Finv = np.linalg.inv(F)
        response = self.material.evaluate(F)
        g, ggrad = spatial_shape_kinematics(F, Fgrad, gradients, hessians)
        A, Agrad, Htest = self._test_tensors(g, ggrad)
        stabilization_test = (
            Agrad if self.stabilization_mode == "full" else Htest)
        Egrad = np.array([
            self._sym(F.T @ Fgrad[direction])
            for direction in range(self.dimension)])
        egrad = np.array([strain_to_voigt(item) for item in Egrad])
        if self.stabilization_mode == "full":
            stabilization_second_piola = response.second_piola
            stabilization_tangent = response.tangent
            stabilization_cauchy = response.cauchy
        else:
            stabilization_second_piola = response.second_piola_iso
            stabilization_tangent = response.tangent_iso
            stabilization_cauchy = response.cauchy_iso
        stabilization_stress_grad = np.array([
            stress_from_voigt(stabilization_tangent @ item) for item in egrad])
        alpha = np.array([
            np.trace(Finv @ Fgrad[direction])
            for direction in range(self.dimension)])
        Q = np.empty((self.dimension, 3, 3))
        stabilization_cauchy_grad = np.empty((self.dimension, 3, 3))
        for direction in range(self.dimension):
            Q[direction] = (
                Fgrad[direction] @ stabilization_second_piola @ F.T
                + F @ stabilization_stress_grad[direction] @ F.T
                + F @ stabilization_second_piola @ Fgrad[direction].T)
            stabilization_cauchy_grad[direction] = (
                -alpha[direction]*stabilization_cauchy
                + Q[direction]/response.jacobian)

        local_force = volume*response.jacobian*np.einsum(
            "qij,ij->q", A, response.cauchy)
        use_stabilization = (
            self.stabilization_mode != "none"
            and self.stabilization_scale > 0.0)
        if use_stabilization:
            local_force += (
                self.stabilization_scale*volume*response.jacobian
                * np.einsum(
                    "ab,qaij,bij->q", moment, stabilization_test,
                    stabilization_cauchy_grad))
        if not need_tangent:
            return local_force, None, response.jacobian, response.energy

        third_stabilization = None
        if use_stabilization:
            third_stabilization = self.material.tangent_derivative(
                F, channel=(
                    "total" if self.stabilization_mode == "full"
                    else "isochoric"),
                relative_step=self.higher_tangent_step)
        ndof = local_force.size
        local_tangent = np.empty((ndof, ndof))
        for column in range(ndof):
            particle, component = divmod(column, self.dimension)
            delta_F = np.zeros((3, 3))
            delta_F[component, :self.dimension] = gradients[particle]
            delta_Fgrad = np.zeros((self.dimension, 3, 3))
            for direction in range(self.dimension):
                delta_Fgrad[direction, component, :self.dimension] = (
                    hessians[particle, :, direction])
            local_tangent[:, column] = self._point_directional_tangent(
                volume, moment, F, Fgrad, Finv, response, Egrad, egrad,
                stabilization_second_piola, stabilization_tangent,
                stabilization_cauchy, stabilization_stress_grad,
                alpha, Q, stabilization_cauchy_grad, A, Agrad,
                stabilization_test,
                delta_F, delta_Fgrad, third_stabilization,
                use_stabilization)
        return local_force, local_tangent, response.jacobian, response.energy

    def _point_directional_tangent(
            self, volume, moment, F, Fgrad, Finv, response, Egrad, egrad,
            stabilization_second_piola, stabilization_tangent,
            stabilization_cauchy, stabilization_stress_grad,
            alpha, Q, stabilization_cauchy_grad, A, Agrad,
            stabilization_test,
            delta_F, delta_Fgrad, third_stabilization,
            use_stabilization):
        incremental_gradient = delta_F @ Finv
        trace_increment = float(np.trace(incremental_gradient))
        delta_E = self._sym(F.T @ delta_F)
        delta_e = strain_to_voigt(delta_E)
        delta_S = stress_from_voigt(response.tangent @ delta_e)
        delta_sigma = (
            -trace_increment*response.cauchy
            + incremental_gradient @ response.cauchy
            + response.cauchy @ incremental_gradient.T
            + F @ delta_S @ F.T/response.jacobian)
        delta_A = -np.einsum("qij,jk->qik", A, incremental_gradient)
        result = volume*response.jacobian*(
            trace_increment*np.einsum("qij,ij->q", A, response.cauchy)
            + np.einsum("qij,ij->q", delta_A, response.cauchy)
            + np.einsum("qij,ij->q", A, delta_sigma))
        if not use_stabilization:
            return result

        incremental_gradient_derivative = np.empty((self.dimension, 3, 3))
        delta_stabilization_cauchy_grad = np.empty((self.dimension, 3, 3))
        delta_stabilization_test = np.empty_like(stabilization_test)
        delta_stabilization_second_piola = stress_from_voigt(
            stabilization_tangent @ delta_e)
        delta_stabilization_cauchy = (
            -trace_increment*stabilization_cauchy
            + incremental_gradient @ stabilization_cauchy
            + stabilization_cauchy @ incremental_gradient.T
            + F @ delta_stabilization_second_piola @ F.T/response.jacobian)
        delta_stabilization_tangent = np.einsum(
            "ijg,g->ij", third_stabilization, delta_e)
        for direction in range(self.dimension):
            incremental_gradient_derivative[direction] = (
                delta_Fgrad[direction] @ Finv
                - delta_F @ Finv @ Fgrad[direction] @ Finv)
            delta_alpha = np.trace(
                -Finv @ delta_F @ Finv @ Fgrad[direction]
                + Finv @ delta_Fgrad[direction])
            delta_Egrad = self._sym(
                delta_F.T @ Fgrad[direction]
                + F.T @ delta_Fgrad[direction])
            delta_stabilization_stress_grad = stress_from_voigt(
                delta_stabilization_tangent @ egrad[direction]
                + stabilization_tangent @ strain_to_voigt(delta_Egrad))
            delta_Q = (
                delta_Fgrad[direction] @ stabilization_second_piola @ F.T
                + Fgrad[direction] @ delta_stabilization_second_piola @ F.T
                + Fgrad[direction] @ stabilization_second_piola @ delta_F.T
                + delta_F @ stabilization_stress_grad[direction] @ F.T
                + F @ delta_stabilization_stress_grad @ F.T
                + F @ stabilization_stress_grad[direction] @ delta_F.T
                + delta_F @ stabilization_second_piola @ Fgrad[direction].T
                + F @ delta_stabilization_second_piola @ Fgrad[direction].T
                + F @ stabilization_second_piola @ delta_Fgrad[direction].T)
            delta_stabilization_cauchy_grad[direction] = (
                -delta_alpha*stabilization_cauchy
                - alpha[direction]*delta_stabilization_cauchy
                - trace_increment*Q[direction]/response.jacobian
                + delta_Q/response.jacobian)
            raw_delta = (
                np.einsum("qij,jk->qik", Agrad[:, direction], incremental_gradient)
                + np.einsum(
                    "qij,jk->qik", A,
                    incremental_gradient_derivative[direction]))
            if self.stabilization_mode == "full":
                delta_stabilization_test[:, direction] = -raw_delta
            else:
                delta_stabilization_test[:, direction] = -deviatoric(raw_delta)

        base_contraction = np.einsum(
            "ab,qaij,bij->q", moment, stabilization_test,
            stabilization_cauchy_grad)
        gradient_contraction = np.einsum(
            "ab,qaij,bij->q", moment, delta_stabilization_test,
            stabilization_cauchy_grad)
        material_contraction = np.einsum(
            "ab,qaij,bij->q", moment, stabilization_test,
            delta_stabilization_cauchy_grad)
        result += self.stabilization_scale*volume*response.jacobian*(
            trace_increment*base_contraction
            + gradient_contraction+material_contraction)
        return result

    def _test_tensors(self, spatial_gradients, spatial_gradient_derivatives):
        support_size = spatial_gradients.shape[0]
        ndof = self.dimension*support_size
        A = np.zeros((ndof, 3, 3))
        Agrad = np.zeros((ndof, self.dimension, 3, 3))
        Htest = np.zeros_like(Agrad)
        for particle in range(support_size):
            for component in range(self.dimension):
                dof = self.dimension*particle+component
                A[dof, component] = spatial_gradients[particle]
                for direction in range(self.dimension):
                    Agrad[dof, direction, component] = (
                        spatial_gradient_derivatives[particle, direction])
                    Htest[dof, direction] = deviatoric(
                        Agrad[dof, direction])
        return A, Agrad, Htest

    @staticmethod
    def _sym(tensor):
        return 0.5*(tensor+tensor.T)

    def _local_dofs(self, support):
        dofs = np.empty(self.dimension*support.size, dtype=int)
        for component in range(self.dimension):
            dofs[component::self.dimension] = self.dimension*support+component
        return dofs
