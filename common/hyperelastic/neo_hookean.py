"""Decoupled compressible Neo-Hookean material in PK2 form."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .voigt import (
    PLANE_STRAIN_ACTIVE,
    engineering_strain_basis,
    strain_from_voigt,
    strain_to_voigt,
    stress_to_voigt,
)


@dataclass(frozen=True)
class MaterialResponse:
    """Constitutive response per unit reference volume."""

    energy_iso: float
    energy_vol: float
    second_piola_iso: np.ndarray
    second_piola_vol: np.ndarray
    tangent_iso: np.ndarray
    tangent_vol: np.ndarray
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


class NeoHookean:
    r"""Decoupled Neo-Hookean material.

    .. math::
       \Psi = \frac{\mu}{2}(J^{-2/3}\operatorname{tr}C-3)
              +\frac{\kappa}{2}(\ln J)^2.

    The public entry point accepts ``F`` so an inverted configuration cannot
    be hidden by reconstructing ``J`` from ``C = F.T @ F``.
    """

    def __init__(self, shear_modulus: float, bulk_modulus: float):
        if not np.isfinite(shear_modulus) or shear_modulus <= 0:
            raise ValueError("shear_modulus must be positive and finite")
        if not np.isfinite(bulk_modulus) or bulk_modulus <= 0:
            raise ValueError("bulk_modulus must be positive and finite")
        self.shear_modulus = float(shear_modulus)
        self.bulk_modulus = float(bulk_modulus)

    @classmethod
    def from_young_poisson(cls, young_modulus: float, poisson_ratio: float):
        if not np.isfinite(young_modulus) or young_modulus <= 0:
            raise ValueError("young_modulus must be positive and finite")
        if not -1.0 < poisson_ratio < 0.5:
            raise ValueError("Poisson ratio must satisfy -1 < nu < 0.5")
        shear = young_modulus/(2.0*(1.0+poisson_ratio))
        bulk = young_modulus/(3.0*(1.0-2.0*poisson_ratio))
        return cls(shear, bulk)

    def evaluate(self, deformation_gradient: np.ndarray) -> MaterialResponse:
        """Evaluate energy, split PK2 stresses and consistent ``dS/dE``."""
        deformation = np.asarray(deformation_gradient, dtype=float)
        if deformation.shape != (3, 3):
            raise ValueError("NeoHookean.evaluate expects a 3-by-3 F")
        jacobian = float(np.linalg.det(deformation))
        if not np.isfinite(jacobian) or jacobian <= 0.0:
            raise ValueError(
                f"deformation gradient must have positive determinant; J={jacobian}")
        right_cauchy_green = deformation.T @ deformation
        return self._evaluate_from_c_and_j(right_cauchy_green, jacobian)

    def evaluate_plane_strain(self, deformation_gradient_2d: np.ndarray):
        """Evaluate a three-dimensional material under plane strain."""
        deformation = np.asarray(deformation_gradient_2d, dtype=float)
        if deformation.shape != (2, 2):
            raise ValueError("plane-strain deformation gradient must be 2-by-2")
        embedded = np.eye(3)
        embedded[:2, :2] = deformation
        return self.evaluate(embedded)

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray, jacobian: float) -> MaterialResponse:
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        first_invariant = float(np.trace(c_tensor))
        j_minus_two_thirds = jacobian**(-2.0/3.0)
        log_j = np.log(jacobian)
        identity = np.eye(3)
        mu = self.shear_modulus
        kappa = self.bulk_modulus

        energy_iso = 0.5*mu*(j_minus_two_thirds*first_invariant-3.0)
        energy_vol = 0.5*kappa*log_j**2
        stress_iso = mu*j_minus_two_thirds*(
            identity-(first_invariant/3.0)*c_inverse)
        stress_vol = kappa*log_j*c_inverse

        tangent_iso = np.empty((6, 6))
        tangent_vol = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            tangent_iso[:, component] = stress_to_voigt(self._iso_tangent_action(
                c_inverse, first_invariant, j_minus_two_thirds, increment))
            tangent_vol[:, component] = stress_to_voigt(self._vol_tangent_action(
                c_inverse, log_j, increment))

        return MaterialResponse(
            energy_iso=float(energy_iso),
            energy_vol=float(energy_vol),
            second_piola_iso=stress_iso,
            second_piola_vol=stress_vol,
            tangent_iso=tangent_iso,
            tangent_vol=tangent_vol,
            jacobian=jacobian,
        )

    def _iso_tangent_action(
            self,
            c_inverse: np.ndarray,
            first_invariant: float,
            j_minus_two_thirds: float,
            increment: np.ndarray) -> np.ndarray:
        contraction = float(np.sum(c_inverse*increment))
        inverse_increment_inverse = c_inverse @ increment @ c_inverse
        result = self.shear_modulus*j_minus_two_thirds*(
            -(2.0/3.0)*contraction*(
                np.eye(3)-(first_invariant/3.0)*c_inverse)
            -(2.0/3.0)*np.trace(increment)*c_inverse
            +(2.0*first_invariant/3.0)*inverse_increment_inverse)
        return 0.5*(result+result.T)

    def _vol_tangent_action(
            self,
            c_inverse: np.ndarray,
            log_j: float,
            increment: np.ndarray) -> np.ndarray:
        contraction = float(np.sum(c_inverse*increment))
        result = self.bulk_modulus*(
            contraction*c_inverse
            - 2.0*log_j*(c_inverse @ increment @ c_inverse))
        return 0.5*(result+result.T)

    def iso_tangent_derivative(
            self,
            deformation_gradient: np.ndarray,
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(D_iso)/d(e)`` by a guarded central difference.

        This is intentionally optional: the third derivative is only needed
        by the strictly consistent stress-gradient stabilization tangent.
        """
        return self.tangent_derivative(
            deformation_gradient, channel="isochoric", active=active,
            relative_step=relative_step)

    def tangent_derivative(
            self,
            deformation_gradient: np.ndarray,
            channel: str = "total",
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(D_channel)/d(e)`` by a guarded central difference."""
        if channel not in ("isochoric", "volumetric", "total"):
            raise ValueError("channel must be isochoric, volumetric, or total")
        if relative_step <= 0:
            raise ValueError("relative_step must be positive")
        deformation = np.asarray(deformation_gradient, dtype=float)
        response = self.evaluate(deformation)
        green_strain = 0.5*(deformation.T @ deformation-np.eye(3))
        engineering = strain_to_voigt(green_strain)
        active_indices = (
            np.arange(6, dtype=int) if active is None
            else np.asarray(active, dtype=int))
        if active_indices.ndim != 1 or np.any(active_indices < 0) or np.any(active_indices > 5):
            raise ValueError("active Voigt indices are invalid")
        step = relative_step*max(1.0, float(np.linalg.norm(engineering)))
        base_rows = active_indices
        result = np.empty((active_indices.size, active_indices.size, active_indices.size))
        for local_component, global_component in enumerate(active_indices):
            plus = engineering.copy()
            minus = engineering.copy()
            plus[global_component] += step
            minus[global_component] -= step
            plus_response = self._evaluate_from_engineering_strain(plus)
            minus_response = self._evaluate_from_engineering_strain(minus)
            if channel == "isochoric":
                plus_full = plus_response.tangent_iso
                minus_full = minus_response.tangent_iso
            elif channel == "volumetric":
                plus_full = plus_response.tangent_vol
                minus_full = minus_response.tangent_vol
            else:
                plus_full = plus_response.tangent
                minus_full = minus_response.tangent
            plus_tangent = plus_full[np.ix_(base_rows, base_rows)]
            minus_tangent = minus_full[np.ix_(base_rows, base_rows)]
            result[:, :, local_component] = (
                plus_tangent-minus_tangent)/(2.0*step)
        # Keep the base evaluation above: it validates the supplied F and
        # makes the intended expansion state explicit.
        _ = response
        return result

    def _evaluate_from_engineering_strain(self, engineering_strain: np.ndarray):
        green_strain = strain_from_voigt(engineering_strain)
        c_tensor = np.eye(3)+2.0*green_strain
        determinant = float(np.linalg.det(c_tensor))
        if not np.isfinite(determinant) or determinant <= 0.0:
            raise ValueError("finite-difference perturbation produced non-positive det(C)")
        return self._evaluate_from_c_and_j(c_tensor, np.sqrt(determinant))

    def plane_strain_response(self, deformation_gradient_2d: np.ndarray):
        """Return full response plus active plane-strain stress and tangent."""
        response = self.evaluate_plane_strain(deformation_gradient_2d)
        active = PLANE_STRAIN_ACTIVE
        stress = stress_to_voigt(response.second_piola)[active]
        tangent = response.tangent[np.ix_(active, active)]
        return response, stress, tangent


class ElguedjNeoHookean(NeoHookean):
    r"""Decoupled Neo-Hookean material used by the Cook membrane benchmark.

    The isochoric energy is identical to :class:`NeoHookean`, while the
    volumetric energy is

    .. math::
       U(J)=\frac{\kappa}{2}\left[\frac{1}{2}(J^2-1)-\ln J\right].

    This model must remain distinct from the logarithmic-squared volumetric
    energy in ``NeoHookean`` because the two produce different finite-strain
    benchmark responses even when ``mu`` and ``kappa`` are identical.
    """

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray, jacobian: float) -> MaterialResponse:
        response = super()._evaluate_from_c_and_j(
            right_cauchy_green, jacobian)
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        kappa = self.bulk_modulus
        j_squared = jacobian*jacobian

        energy_vol = 0.5*kappa*(0.5*(j_squared-1.0)-np.log(jacobian))
        stress_vol = 0.5*kappa*(j_squared-1.0)*c_inverse
        tangent_vol = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            tangent_vol[:, component] = stress_to_voigt(
                self._vol_tangent_action_elguedj(
                    c_inverse, j_squared, increment))

        return MaterialResponse(
            energy_iso=response.energy_iso,
            energy_vol=float(energy_vol),
            second_piola_iso=response.second_piola_iso,
            second_piola_vol=stress_vol,
            tangent_iso=response.tangent_iso,
            tangent_vol=tangent_vol,
            jacobian=response.jacobian,
        )

    def _vol_tangent_action_elguedj(
            self,
            c_inverse: np.ndarray,
            j_squared: float,
            increment: np.ndarray) -> np.ndarray:
        contraction = float(np.sum(c_inverse*increment))
        result = self.bulk_modulus*(
            j_squared*contraction*c_inverse
            -(j_squared-1.0)*(c_inverse @ increment @ c_inverse))
        return 0.5*(result+result.T)


class WangNeoHookean(NeoHookean):
    r"""Compressible Neo-Hookean law used by Wang et al.'s 3-D punch test.

    .. math::
       \Psi=\frac{\lambda}{2}(\ln J)^2-\mu\ln J
             +\frac{\mu}{2}(\operatorname{tr}C-3).

    The total response follows Wang's energy exactly.  For NSRKPMDEV only,
    ``second_piola_iso`` provides the same decoupled isochoric PK2 channel as
    the project's two-dimensional hyperelastic formulation,

    .. math::
       S_{\mathrm{stab}}^{\mathrm{iso}}
       =\mu J^{-2/3}\left(I-\frac{I_1}{3}C^{-1}\right).

    This stabilization channel is an explicitly selected numerical split; it
    is not an additive energy split of Wang's constitutive law and it is not
    Wang et al.'s deviatoric-Cauchy stabilization.  The complementary channel
    is defined algebraically so their sum remains the exact Wang response.
    """

    def __init__(self, shear_modulus: float, bulk_modulus: float):
        super().__init__(shear_modulus, bulk_modulus)
        self.lame_lambda = self.bulk_modulus-2.0*self.shear_modulus/3.0

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray,
            jacobian: float) -> MaterialResponse:
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        invariant = float(np.trace(c_tensor))
        log_j = float(np.log(jacobian))
        j_minus_two_thirds = jacobian**(-2.0/3.0)
        identity = np.eye(3)
        mu = self.shear_modulus
        lam = self.lame_lambda

        energy = 0.5*lam*log_j**2-mu*log_j+0.5*mu*(invariant-3.0)
        stress_total = mu*identity+(lam*log_j-mu)*c_inverse
        stress_stabilization_iso = mu*j_minus_two_thirds*(
            identity-(invariant/3.0)*c_inverse)
        tangent_total = np.empty((6, 6))
        tangent_stabilization_iso = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            contraction = float(np.sum(c_inverse*increment))
            inverse_increment_inverse = c_inverse @ increment @ c_inverse
            total_action = (
                lam*contraction*c_inverse
                - 2.0*(lam*log_j-mu)*inverse_increment_inverse)
            stabilization_iso_action = self._iso_tangent_action(
                c_inverse, invariant, j_minus_two_thirds, increment)
            tangent_total[:, component] = stress_to_voigt(
                0.5*(total_action+total_action.T))
            tangent_stabilization_iso[:, component] = stress_to_voigt(
                stabilization_iso_action)

        return MaterialResponse(
            energy_iso=float(energy),
            energy_vol=0.0,
            second_piola_iso=stress_stabilization_iso,
            second_piola_vol=stress_total-stress_stabilization_iso,
            tangent_iso=tangent_stabilization_iso,
            tangent_vol=tangent_total-tangent_stabilization_iso,
            jacobian=jacobian)
