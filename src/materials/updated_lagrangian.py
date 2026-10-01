"""Independent decoupled Neo-Hookean law for updated-Lagrangian RKPM.

This package is deliberately independent of :mod:`hyperelastic`: it evaluates
both the reference (PK2) response and the pushed-forward (Cauchy) response

.. math::

   \\sigma = \\frac{1}{J}\\, F\\, S\\, F^T,

because the spatial weak form is written against the Cauchy stress.  The
isochoric/volumetric split is kept so the NSRKPMDEV stabilization can use
only the isochoric channel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.tensor import (
    engineering_strain_basis,
    strain_from_voigt,
    strain_to_voigt,
    stress_to_voigt,
)


_ENGINEERING_STRAIN_BASES = np.asarray([
    engineering_strain_basis(index) for index in range(6)])
_ENGINEERING_STRAIN_BASES.setflags(write=False)


@dataclass(frozen=True)
class SpatialMaterialResponse:
    """Reference and pushed-forward constitutive state at one material point.

    ``second_piola_*`` are the PK2 split stresses, ``tangent_*`` the material
    tangent ``dS/dE`` and ``cauchy_*`` the push-forward
    ``sigma = F S F^T / J`` of the same split.
    """

    energy_iso: float
    energy_vol: float
    second_piola_iso: np.ndarray
    second_piola_vol: np.ndarray
    tangent_iso: np.ndarray | None
    tangent_vol: np.ndarray | None
    cauchy_iso: np.ndarray
    cauchy_vol: np.ndarray
    jacobian: float

    @property
    def energy(self) -> float:
        return self.energy_iso+self.energy_vol

    @property
    def second_piola(self) -> np.ndarray:
        return self.second_piola_iso+self.second_piola_vol

    @property
    def tangent(self) -> np.ndarray:
        if self.tangent_iso is None or self.tangent_vol is None:
            raise RuntimeError(
                "material tangent was not requested for this response")
        return self.tangent_iso+self.tangent_vol

    @property
    def cauchy(self) -> np.ndarray:
        return self.cauchy_iso+self.cauchy_vol


@dataclass(frozen=True)
class VolumetricResponse:
    """Scalar volume energy and its first two derivatives with respect to J."""

    energy: float
    pressure: float
    tangent: float


class UpdatedLagrangianNeoHookean:
    r"""Decoupled Neo-Hookean model used only by the spatial formulation.

    The Cook variant uses

    ``Psi_iso = μ/2 * (J**(-2/3) tr(C) - 3)`` and
    ``U(J) = κ/2 * ((J**2 - 1)/2 - log(J))``.

    Stresses follow ``S = dPsi/dE`` (see :mod:`hyperelastic.neo_hookean` for
    the identical isochoric algebra); the Cauchy stress is obtained by the
    push-forward ``sigma = F S F^T / J``.
    """

    supports_energy_split = True

    def __init__(self, μ: float, κ: float):
        if not np.isfinite(μ) or μ <= 0.0:
            raise ValueError("shear_modulus must be positive and finite")
        if not np.isfinite(κ) or κ <= 0.0:
            raise ValueError("bulk_modulus must be positive and finite")
        self.shear_modulus = float(μ)
        self.bulk_modulus = float(κ)

    def evaluate(
            self, F: np.ndarray, *,
            need_tangent: bool = True) -> SpatialMaterialResponse:
        """Evaluate the response from ``F`` (validates ``J = det(F) > 0``)."""
        F = np.asarray(F, dtype=float)
        if F.shape != (3, 3):
            raise ValueError("F gradient must be 3-by-3")
        J = float(np.linalg.det(F))
        if not np.isfinite(J) or J <= 0.0:
            raise ValueError(
                f"F gradient must have positive det_C; J={J}")
        return self._evaluate_from_c_and_j(
            F.T @ F, J, F, need_tangent=need_tangent)

    def volumetric_response(self, J: float) -> VolumetricResponse:
        r"""Evaluate ``U(J)``, ``dU/dJ`` and ``d2U/dJ2`` for F-bar."""
        if not np.isfinite(J) or J <= 0.0:
            raise ValueError("J must be positive and finite")
        κ = self.bulk_modulus
        return VolumetricResponse(
            energy=float(0.5*κ*(0.5*(J*J-1.0)-np.log(J))),
            pressure=float(0.5*κ*(J-1.0/J)),
            tangent=float(0.5*κ*(1.0+1.0/(J*J))),
        )

    def _evaluate_from_c_and_j(
            self, C: np.ndarray, J: float,
            F: np.ndarray | None = None, *,
            need_tangent: bool = True) -> SpatialMaterialResponse:
        C = np.asarray(C, dtype=float)
        C_inv = np.linalg.inv(C)
        I1 = float(np.trace(C))
        Jm23 = J**(-2.0/3.0)
        I3 = np.eye(3)
        μ = self.shear_modulus
        κ = self.bulk_modulus
        J2 = J*J

        # Isochoric energy  Psi_iso = μ/2 (J^{-2/3} trC - 3)
        energy_iso = 0.5*μ*(Jm23*I1-3.0)
        # Volumetric energy  U(J) = κ/2 [(J^2-1)/2 - ln J]  (Elguedj form)
        energy_vol = 0.5*κ*(0.5*(J2-1.0)-np.log(J))
        # S_iso = μ J^{-2/3} (I - (I1/3) C^-1)
        stress_iso = μ*Jm23*(
            I3-(I1/3.0)*C_inv)
        # S_vol = κ/2 (J^2 - 1) C^-1
        stress_vol = 0.5*κ*(J2-1.0)*C_inv

        tangent_iso = None
        tangent_vol = None
        if need_tangent:
            tangent_iso = np.empty((6, 6))
            tangent_vol = np.empty((6, 6))
            for component in range(6):
                dE = _ENGINEERING_STRAIN_BASES[component]
                tangent_iso[:, component] = stress_to_voigt(
                    self._iso_tangent_action(
                        C_inv, I1, Jm23, dE))
                tangent_vol[:, component] = stress_to_voigt(
                    self._vol_tangent_action(C_inv, J2, dE))

        if F is None:
            # Recover F from C = F^T F (upper-triangular Cholesky factor).
            F = np.linalg.cholesky(C).T
        else:
            F = F
        # Push-forward to Cauchy:  sigma = F S F^T / J
        cauchy_iso = F @ stress_iso @ F.T/J
        cauchy_vol = F @ stress_vol @ F.T/J
        return SpatialMaterialResponse(
            energy_iso=float(energy_iso),
            energy_vol=float(energy_vol),
            second_piola_iso=stress_iso,
            second_piola_vol=stress_vol,
            tangent_iso=tangent_iso,
            tangent_vol=tangent_vol,
            cauchy_iso=cauchy_iso,
            cauchy_vol=cauchy_vol,
            jacobian=J,
        )

    def _iso_tangent_action(
            self, C_inv: np.ndarray, I1: float,
            Jm23: float, dE: np.ndarray) -> np.ndarray:
        """``dS_iso/dE : delta_E`` -- identical algebra to the TL material."""
        contraction = float(np.sum(C_inv*dE))
        inverse_increment_inverse = C_inv @ dE @ C_inv
        result = self.shear_modulus*Jm23*(
            -(2.0/3.0)*contraction*(
                np.eye(3)-(I1/3.0)*C_inv)
            -(2.0/3.0)*np.trace(dE)*C_inv
            +(2.0*I1/3.0)*inverse_increment_inverse)
        return 0.5*(result+result.T)

    def _vol_tangent_action(
            self, C_inv: np.ndarray, J2: float,
            dE: np.ndarray) -> np.ndarray:
        """``dS_vol/dE : delta_E`` for the Elguedj volumetric energy.

        ``dS_vol = κ [ J^2 (C^-1:delta_E) C^-1
                           - (J^2 - 1) C^-1 delta_E C^-1 ]``.
        """
        contraction = float(np.sum(C_inv*dE))
        result = self.bulk_modulus*(
            J2*contraction*C_inv
            -(J2-1.0)*(C_inv @ dE @ C_inv))
        return 0.5*(result+result.T)

    def isochoric_tangent_derivative(
            self, F: np.ndarray,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(C_iso)/d(E)`` in work-conjugate Voigt coordinates."""
        return self.tangent_derivative(
            F, channel="isochoric",
            relative_step=relative_step)

    def tangent_derivative(
            self, F: np.ndarray, channel: str = "total",
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(C_channel)/d(E)`` in work-conjugate Voigt form.

        Central difference of the material tangent along each e_GL
        strain direction; the result is the third-order tensor needed by the
        stress-gradient stabilization tangent (see the TL assembler).
        """
        if channel not in ("isochoric", "total"):
            raise ValueError("channel must be isochoric or total")
        if relative_step <= 0.0:
            raise ValueError("relative_step must be positive")
        F = np.asarray(F, dtype=float)
        resp = self.evaluate(F)
        e_GL = strain_to_voigt(
            0.5*(F.T @ F-np.eye(3)))
        step = relative_step*max(1.0, float(np.linalg.norm(e_GL)))
        result = np.empty((6, 6, 6))
        for component in range(6):
            plus = e_GL.copy()
            minus = e_GL.copy()
            plus[component] += step
            minus[component] -= step
            plus_response = self._evaluate_from_engineering_strain(plus)
            minus_response = self._evaluate_from_engineering_strain(minus)
            plus_tangent = (
                plus_response.tangent_iso
                if channel == "isochoric" else plus_response.tangent)
            minus_tangent = (
                minus_response.tangent_iso
                if channel == "isochoric" else minus_response.tangent)
            result[:, :, component] = (
                plus_tangent-minus_tangent)/(2.0*step)
        _ = resp
        return result

    def _evaluate_from_engineering_strain(
            self, engineering_strain: np.ndarray) -> SpatialMaterialResponse:
        """Evaluate from ``C = I + 2E`` with ``J = sqrt(det(C))``."""
        strain = strain_from_voigt(engineering_strain)
        C = np.eye(3)+2.0*strain
        det_C = float(np.linalg.det(C))
        if not np.isfinite(det_C) or det_C <= 0.0:
            raise ValueError("strain perturbation produced non-positive det(C)")
        return self._evaluate_from_c_and_j(C, np.sqrt(det_C))


class UpdatedLagrangianPunchNeoHookean(UpdatedLagrangianNeoHookean):
    r"""Wang et al. compressible Neo-Hookean law for the 3-D punch test.

    The total energy is

    ``lambda/2*log(J)**2 - μ*log(J) + μ/2*(tr(C)-3)``

    with PK2 stress ``S = μ I + (lambda ln J - μ) C^-1``.  The response
    fields carrying the ``iso`` suffix are the pull-back of the deviatoric
    Cauchy stress used by the NSRKPMDEV spatial stabilization.  They are a
    stabilization channel, not an additive isochoric energy split.
    """

    supports_energy_split = False

    def __init__(self, μ: float, κ: float):
        super().__init__(μ, κ)
        # lambda = κ - 2*μ/3 (consistency with κ = lambda + 2*μ/3).
        self.lame_lambda = self.bulk_modulus-2.0*self.shear_modulus/3.0

    def volumetric_response(self, J: float) -> VolumetricResponse:
        """Reject F-bar because this material's ``iso`` fields are diagnostic."""
        raise NotImplementedError(
            "F-bar requires an additive isochoric/volumetric material split")

    def _evaluate_from_c_and_j(
            self, C: np.ndarray, J: float,
            F: np.ndarray | None = None, *,
            need_tangent: bool = True,
            ) -> SpatialMaterialResponse:
        C = np.asarray(C, dtype=float)
        C_inv = np.linalg.inv(C)
        I1 = float(np.trace(C))
        lnJ = float(np.log(J))
        I3 = np.eye(3)
        μ = self.shear_modulus
        λ = self.lame_lambda

        energy = 0.5*λ*lnJ**2-μ*lnJ+0.5*μ*(I1-3.0)
        stress_total = μ*I3+(λ*lnJ-μ)*C_inv
        # Pull-back of sigma_dev = μ/J * dev(b).
        stress_deviatoric_channel = μ*(
            I3-(I1/3.0)*C_inv)
        tangent_total = None
        tangent_deviatoric_channel = None
        if need_tangent:
            tangent_total = np.empty((6, 6))
            tangent_deviatoric_channel = np.empty((6, 6))
            for component in range(6):
                dE = _ENGINEERING_STRAIN_BASES[component]
                contraction = float(np.sum(C_inv*dE))
                inverse_increment_inverse = C_inv @ dE @ C_inv
                # dS/dE : delta_E = lambda (C^-1:delta_E) C^-1
                #                 - 2 (lambda ln J - μ) C^-1 delta_E C^-1
                total_action = (
                    λ*contraction*C_inv
                    - 2.0*(λ*lnJ-μ)*inverse_increment_inverse)
                deviatoric_action = μ*(
                    -(2.0/3.0)*np.trace(dE)*C_inv
                    +(2.0*I1/3.0)*inverse_increment_inverse)
                tangent_total[:, component] = stress_to_voigt(
                    0.5*(total_action+total_action.T))
                tangent_deviatoric_channel[:, component] = stress_to_voigt(
                    0.5*(deviatoric_action+deviatoric_action.T))

        if F is None:
            F = np.linalg.cholesky(C).T
        else:
            F = np.asarray(F, dtype=float)
        # Push-forward to Cauchy:  sigma = F S F^T / J
        cauchy_total = F @ stress_total @ F.T/J
        cauchy_deviatoric = (
            F @ stress_deviatoric_channel
            @ F.T/J)
        return SpatialMaterialResponse(
            energy_iso=float(energy),
            energy_vol=0.0,
            second_piola_iso=stress_deviatoric_channel,
            second_piola_vol=stress_total-stress_deviatoric_channel,
            tangent_iso=tangent_deviatoric_channel,
            tangent_vol=(
                None if tangent_total is None
                else tangent_total-tangent_deviatoric_channel),
            cauchy_iso=cauchy_deviatoric,
            cauchy_vol=cauchy_total-cauchy_deviatoric,
            jacobian=float(J),
        )

    def tangent_derivative(
            self, F: np.ndarray, channel: str = "total",
            relative_step: float = 1.0e-6) -> np.ndarray:
        r"""Return the analytic ``d(C_channel)/d(E)`` in Voigt form.

        The public signature intentionally matches the finite-difference
        implementation inherited by the other updated-Lagrangian materials.
        ``relative_step`` is therefore validated for compatibility, but the
        closed form does not use it.

        For the total Wang material, write ``A = C^-1`` and
        ``g = lambda log(J) - μ``.  The material tangent applied to an
        e_GL-strain basis tensor ``B_i`` is

        ``D:B_i = lambda (A:B_i) A - 2 g A B_i A``.

        Differentiating this expression along every ``B_j`` gives the total
        third-order tensor.  The stabilization-only isochoric channel used by
        this spatial punch formulation is instead

        ``S_iso = μ [I - tr(C) A/3]``;

        its derivative is evaluated analytically from that definition rather
        than from the decoupled ``J^(-2/3)`` material used elsewhere.

        The returned axes are ``[row, column, component]`` so that
        ``result[:, :, k]`` is the derivative of the 6-by-6 tangent with
        respect to e_GL Green--Lagrange strain component ``k``.
        """
        if channel not in ("isochoric", "total"):
            raise ValueError("channel must be isochoric or total")
        if relative_step <= 0.0:
            raise ValueError("relative_step must be positive")

        F = np.asarray(F, dtype=float)
        resp = self.evaluate(F)
        C = F.T @ F
        C_inv = np.linalg.inv(C)
        I1 = float(np.trace(C))
        lnJ = float(np.log(resp.jacobian))
        μ = self.shear_modulus
        λ = self.lame_lambda
        g = λ*lnJ-μ

        basis = _ENGINEERING_STRAIN_BASES
        traces = np.trace(basis, axis1=1, axis2=2)
        contractions = np.einsum("ab,iab->i", C_inv, basis)
        inverse_basis_inverse = np.einsum(
            "ab,ibc,cd->iad", C_inv, basis, C_inv)

        # s[i,j] = (A B_j A):B_i.  ``cross[i,j]`` is the derivative
        # contribution from A B_i A when C changes along B_j, excluding the
        # common factor -2.
        pair_contractions = np.einsum(
            "iab,jab->ij", basis, inverse_basis_inverse)
        cross = (
            np.einsum(
                "jab,ibc,cd->ijad",
                inverse_basis_inverse, basis, C_inv)
            + np.einsum(
                "ab,ibc,jcd->ijad",
                C_inv, basis, inverse_basis_inverse))

        total_tensor_actions = (
            -2.0*λ*np.einsum(
                "ij,ab->ijab", pair_contractions, C_inv)
            - 2.0*λ*np.einsum(
                "i,jab->ijab", contractions, inverse_basis_inverse)
            - 2.0*λ*np.einsum(
                "j,iab->ijab", contractions, inverse_basis_inverse)
            + 4.0*g*cross)
        isochoric_tensor_actions = μ*(
            (4.0/3.0)*np.einsum(
                "i,jab->ijab", traces, inverse_basis_inverse)
            + (4.0/3.0)*np.einsum(
                "j,iab->ijab", traces, inverse_basis_inverse)
            - (4.0*I1/3.0)*cross)

        tensor_actions = (
            total_tensor_actions
            if channel == "total" else isochoric_tensor_actions)
        # tensor_actions[i,j,:,:] is d(D:B_i)/de_j.  Convert its stress
        # tensor output to Voigt rows, retaining i and j as column/component.
        symmetric = 0.5*(
            tensor_actions+tensor_actions.transpose(0, 1, 3, 2))
        return np.stack([
            symmetric[:, :, 0, 0], symmetric[:, :, 1, 1],
            symmetric[:, :, 2, 2], symmetric[:, :, 0, 1],
            symmetric[:, :, 1, 2], symmetric[:, :, 0, 2],
        ], axis=0)
