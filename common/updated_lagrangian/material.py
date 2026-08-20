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

from .voigt import (
    engineering_strain_basis,
    strain_from_voigt,
    strain_to_voigt,
    stress_to_voigt,
)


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
    tangent_iso: np.ndarray
    tangent_vol: np.ndarray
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
        return self.tangent_iso+self.tangent_vol

    @property
    def cauchy(self) -> np.ndarray:
        return self.cauchy_iso+self.cauchy_vol


class UpdatedLagrangianNeoHookean:
    r"""Decoupled Neo-Hookean model used only by the spatial formulation.

    The Cook variant uses

    ``Psi_iso = mu/2 * (J**(-2/3) tr(C) - 3)`` and
    ``U(J) = kappa/2 * ((J**2 - 1)/2 - log(J))``.

    Stresses follow ``S = dPsi/dE`` (see :mod:`hyperelastic.neo_hookean` for
    the identical isochoric algebra); the Cauchy stress is obtained by the
    push-forward ``sigma = F S F^T / J``.
    """

    def __init__(self, shear_modulus: float, bulk_modulus: float):
        if not np.isfinite(shear_modulus) or shear_modulus <= 0.0:
            raise ValueError("shear_modulus must be positive and finite")
        if not np.isfinite(bulk_modulus) or bulk_modulus <= 0.0:
            raise ValueError("bulk_modulus must be positive and finite")
        self.shear_modulus = float(shear_modulus)
        self.bulk_modulus = float(bulk_modulus)

    def evaluate(self, deformation_gradient: np.ndarray) -> SpatialMaterialResponse:
        """Evaluate the response from ``F`` (validates ``J = det(F) > 0``)."""
        deformation = np.asarray(deformation_gradient, dtype=float)
        if deformation.shape != (3, 3):
            raise ValueError("deformation gradient must be 3-by-3")
        jacobian = float(np.linalg.det(deformation))
        if not np.isfinite(jacobian) or jacobian <= 0.0:
            raise ValueError(
                f"deformation gradient must have positive determinant; J={jacobian}")
        return self._evaluate_from_c_and_j(
            deformation.T @ deformation, jacobian, deformation)

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray, jacobian: float,
            deformation_gradient: np.ndarray | None = None) -> SpatialMaterialResponse:
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        invariant = float(np.trace(c_tensor))
        j_minus_two_thirds = jacobian**(-2.0/3.0)
        identity = np.eye(3)
        mu = self.shear_modulus
        kappa = self.bulk_modulus
        j_squared = jacobian*jacobian

        # Isochoric energy  Psi_iso = mu/2 (J^{-2/3} trC - 3)
        energy_iso = 0.5*mu*(j_minus_two_thirds*invariant-3.0)
        # Volumetric energy  U(J) = kappa/2 [(J^2-1)/2 - ln J]  (Elguedj form)
        energy_vol = 0.5*kappa*(0.5*(j_squared-1.0)-np.log(jacobian))
        # S_iso = mu J^{-2/3} (I - (I1/3) C^-1)
        stress_iso = mu*j_minus_two_thirds*(
            identity-(invariant/3.0)*c_inverse)
        # S_vol = kappa/2 (J^2 - 1) C^-1
        stress_vol = 0.5*kappa*(j_squared-1.0)*c_inverse

        tangent_iso = np.empty((6, 6))
        tangent_vol = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            tangent_iso[:, component] = stress_to_voigt(
                self._iso_tangent_action(
                    c_inverse, invariant, j_minus_two_thirds, increment))
            tangent_vol[:, component] = stress_to_voigt(
                self._vol_tangent_action(c_inverse, j_squared, increment))

        if deformation_gradient is None:
            # Recover F from C = F^T F (upper-triangular Cholesky factor).
            deformation = np.linalg.cholesky(c_tensor).T
        else:
            deformation = deformation_gradient
        # Push-forward to Cauchy:  sigma = F S F^T / J
        cauchy_iso = deformation @ stress_iso @ deformation.T/jacobian
        cauchy_vol = deformation @ stress_vol @ deformation.T/jacobian
        return SpatialMaterialResponse(
            energy_iso=float(energy_iso),
            energy_vol=float(energy_vol),
            second_piola_iso=stress_iso,
            second_piola_vol=stress_vol,
            tangent_iso=tangent_iso,
            tangent_vol=tangent_vol,
            cauchy_iso=cauchy_iso,
            cauchy_vol=cauchy_vol,
            jacobian=jacobian,
        )

    def _iso_tangent_action(
            self, c_inverse: np.ndarray, invariant: float,
            j_minus_two_thirds: float, increment: np.ndarray) -> np.ndarray:
        """``dS_iso/dE : delta_E`` -- identical algebra to the TL material."""
        contraction = float(np.sum(c_inverse*increment))
        inverse_increment_inverse = c_inverse @ increment @ c_inverse
        result = self.shear_modulus*j_minus_two_thirds*(
            -(2.0/3.0)*contraction*(
                np.eye(3)-(invariant/3.0)*c_inverse)
            -(2.0/3.0)*np.trace(increment)*c_inverse
            +(2.0*invariant/3.0)*inverse_increment_inverse)
        return 0.5*(result+result.T)

    def _vol_tangent_action(
            self, c_inverse: np.ndarray, j_squared: float,
            increment: np.ndarray) -> np.ndarray:
        """``dS_vol/dE : delta_E`` for the Elguedj volumetric energy.

        ``dS_vol = kappa [ J^2 (C^-1:delta_E) C^-1
                           - (J^2 - 1) C^-1 delta_E C^-1 ]``.
        """
        contraction = float(np.sum(c_inverse*increment))
        result = self.bulk_modulus*(
            j_squared*contraction*c_inverse
            -(j_squared-1.0)*(c_inverse @ increment @ c_inverse))
        return 0.5*(result+result.T)

    def isochoric_tangent_derivative(
            self, deformation_gradient: np.ndarray,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(C_iso)/d(E)`` in work-conjugate Voigt coordinates."""
        return self.tangent_derivative(
            deformation_gradient, channel="isochoric",
            relative_step=relative_step)

    def tangent_derivative(
            self, deformation_gradient: np.ndarray, channel: str = "total",
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(C_channel)/d(E)`` in work-conjugate Voigt form.

        Central difference of the material tangent along each engineering
        strain direction; the result is the third-order tensor needed by the
        stress-gradient stabilization tangent (see the TL assembler).
        """
        if channel not in ("isochoric", "total"):
            raise ValueError("channel must be isochoric or total")
        if relative_step <= 0.0:
            raise ValueError("relative_step must be positive")
        deformation = np.asarray(deformation_gradient, dtype=float)
        response = self.evaluate(deformation)
        engineering = strain_to_voigt(
            0.5*(deformation.T @ deformation-np.eye(3)))
        step = relative_step*max(1.0, float(np.linalg.norm(engineering)))
        result = np.empty((6, 6, 6))
        for component in range(6):
            plus = engineering.copy()
            minus = engineering.copy()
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
        _ = response
        return result

    def _evaluate_from_engineering_strain(
            self, engineering_strain: np.ndarray) -> SpatialMaterialResponse:
        """Evaluate from ``C = I + 2E`` with ``J = sqrt(det(C))``."""
        strain = strain_from_voigt(engineering_strain)
        c_tensor = np.eye(3)+2.0*strain
        determinant = float(np.linalg.det(c_tensor))
        if not np.isfinite(determinant) or determinant <= 0.0:
            raise ValueError("strain perturbation produced non-positive det(C)")
        return self._evaluate_from_c_and_j(c_tensor, np.sqrt(determinant))


class UpdatedLagrangianPunchNeoHookean(UpdatedLagrangianNeoHookean):
    r"""Wang et al. compressible Neo-Hookean law for the 3-D punch test.

    The total energy is

    ``lambda/2*log(J)**2 - mu*log(J) + mu/2*(tr(C)-3)``

    with PK2 stress ``S = mu I + (lambda ln J - mu) C^-1``.  The response
    fields carrying the ``iso`` suffix are the pull-back of the deviatoric
    Cauchy stress used by the NSRKPMDEV spatial stabilization.  They are a
    stabilization channel, not an additive isochoric energy split.
    """

    def __init__(self, shear_modulus: float, bulk_modulus: float):
        super().__init__(shear_modulus, bulk_modulus)
        # lambda = kappa - 2*mu/3 (consistency with kappa = lambda + 2*mu/3).
        self.lame_lambda = self.bulk_modulus-2.0*self.shear_modulus/3.0

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray, jacobian: float,
            deformation_gradient: np.ndarray | None = None
            ) -> SpatialMaterialResponse:
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        invariant = float(np.trace(c_tensor))
        log_j = float(np.log(jacobian))
        identity = np.eye(3)
        mu = self.shear_modulus
        lam = self.lame_lambda

        energy = 0.5*lam*log_j**2-mu*log_j+0.5*mu*(invariant-3.0)
        stress_total = mu*identity+(lam*log_j-mu)*c_inverse
        # Pull-back of sigma_dev = mu/J * dev(b).
        stress_deviatoric_channel = mu*(
            identity-(invariant/3.0)*c_inverse)
        tangent_total = np.empty((6, 6))
        tangent_deviatoric_channel = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            contraction = float(np.sum(c_inverse*increment))
            inverse_increment_inverse = c_inverse @ increment @ c_inverse
            # dS/dE : delta_E = lambda (C^-1:delta_E) C^-1
            #                 - 2 (lambda ln J - mu) C^-1 delta_E C^-1
            total_action = (
                lam*contraction*c_inverse
                - 2.0*(lam*log_j-mu)*inverse_increment_inverse)
            deviatoric_action = mu*(
                -(2.0/3.0)*np.trace(increment)*c_inverse
                +(2.0*invariant/3.0)*inverse_increment_inverse)
            tangent_total[:, component] = stress_to_voigt(
                0.5*(total_action+total_action.T))
            tangent_deviatoric_channel[:, component] = stress_to_voigt(
                0.5*(deviatoric_action+deviatoric_action.T))

        if deformation_gradient is None:
            deformation = np.linalg.cholesky(c_tensor).T
        else:
            deformation = np.asarray(deformation_gradient, dtype=float)
        # Push-forward to Cauchy:  sigma = F S F^T / J
        cauchy_total = deformation @ stress_total @ deformation.T/jacobian
        cauchy_deviatoric = (
            deformation @ stress_deviatoric_channel
            @ deformation.T/jacobian)
        return SpatialMaterialResponse(
            energy_iso=float(energy),
            energy_vol=0.0,
            second_piola_iso=stress_deviatoric_channel,
            second_piola_vol=stress_total-stress_deviatoric_channel,
            tangent_iso=tangent_deviatoric_channel,
            tangent_vol=tangent_total-tangent_deviatoric_channel,
            cauchy_iso=cauchy_deviatoric,
            cauchy_vol=cauchy_total-cauchy_deviatoric,
            jacobian=float(jacobian),
        )
