r"""Small-strain J2 plasticity with linear isotropic hardening.

This module implements perfect plasticity (H=0) and linear hardening (H=const),
both of which admit closed-form solutions for the plastic multiplier:

.. math::

   \Delta\gamma = \frac{f^{\text{trial}}}{3G + H}

where the trial yield function is

.. math::

   f^{\text{trial}} = q^{\text{trial}} - \sigma_{y0} - H\bar\varepsilon^p_n.

Perfect Plasticity
------------------
When ``linear_hardening=0``, the yield surface remains constant and the
plastic multiplier is

.. math::

   \Delta\gamma = \frac{q^{\text{trial}} - \sigma_{y0}}{3G}.

Linear Hardening
----------------
When ``linear_hardening > 0``, the yield stress grows linearly:

.. math::

   \sigma_y(\bar\varepsilon^p) = \sigma_{y0} + H\bar\varepsilon^p.

Conventions
-----------
Engineering-strain Voigt ordering: ``[e11, e22, e33, 2*e12, 2*e23, 2*e13]``.
Fully compatible with :class:`J2SaturationPlasticity` and the shared assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from core.tensor import (
    engineering_strain_basis,
    strain_from_voigt,
    stress_from_voigt,
    stress_to_voigt,
)


class MaterialIntegrationError(RuntimeError):
    """Raised when a material-point update cannot be completed."""


@dataclass(frozen=True)
class J2LinearState:
    """Committed material state: stress and equivalent plastic strain.
    
    Compatible with :class:`~j2_saturation.J2State` for assembly interoperability.
    """
    
    stress: np.ndarray
    equivalent_plastic_strain: np.ndarray

    def __post_init__(self) -> None:
        stress = np.asarray(self.stress, dtype=float)
        eqp = np.asarray(self.equivalent_plastic_strain, dtype=float)
        if stress.ndim != 2 or stress.shape[1] != 6:
            raise ValueError("stress must have shape (n_points, 6)")
        if eqp.shape != (stress.shape[0],):
            raise ValueError(
                "equivalent_plastic_strain must have shape (n_points,)")
        if not np.all(np.isfinite(stress)) or not np.all(np.isfinite(eqp)):
            raise ValueError("material state must be finite")
        if np.any(eqp < 0.0):
            raise ValueError("equivalent plastic strain must be non-negative")
        object.__setattr__(self, "stress", stress.copy())
        object.__setattr__(self, "equivalent_plastic_strain", eqp.copy())

    @property
    def point_count(self) -> int:
        return int(self.stress.shape[0])

    @classmethod
    def zeros(cls, point_count: int) -> "J2LinearState":
        count = int(point_count)
        if count < 0:
            raise ValueError("point_count must be non-negative")
        return cls(
            stress=np.zeros((count, 6)),
            equivalent_plastic_strain=np.zeros(count),
        )

    def copy(self) -> "J2LinearState":
        return J2LinearState(self.stress, self.equivalent_plastic_strain)


class J2LinearResponse(NamedTuple):
    """Trial response of a single integration point."""
    
    stress: np.ndarray
    tangent: np.ndarray
    equivalent_plastic_strain: float
    is_plastic: bool


@dataclass(frozen=True)
class J2LinearPlasticity:
    r"""J2 plasticity with linear hardening or perfect plasticity.
    
    Parameters
    ----------
    young_modulus : float
        Young's modulus :math:`E > 0`.
    poisson_ratio : float
        Poisson's ratio :math:`\nu \in (0, 0.5)`.
    initial_yield_stress : float
        Initial yield stress :math:`\sigma_{y0} > 0`.
    linear_hardening : float, optional
        Linear hardening modulus :math:`H \geq 0`. Default is 0 (perfect plasticity).
    yield_tolerance : float, optional
        Relative tolerance for yield surface detection. Default 1e-10.
    
    Examples
    --------
    Perfect plasticity (ideal elastic-plastic):
    
    >>> mat = J2LinearPlasticity(210e3, 0.3, 200.0)
    
    Linear hardening:
    
    >>> mat = J2LinearPlasticity(210e3, 0.3, 200.0, linear_hardening=2000.0)
    """
    
    young_modulus: float
    poisson_ratio: float
    initial_yield_stress: float
    linear_hardening: float = 0.0
    yield_tolerance: float = 1.0e-10

    def __post_init__(self) -> None:
        E = float(self.young_modulus)
        ν = float(self.poisson_ratio)
        σ_y0 = float(self.initial_yield_stress)
        H = float(self.linear_hardening)
        tol = float(self.yield_tolerance)
        
        if not np.isfinite(E) or E <= 0.0:
            raise ValueError("young_modulus must be positive and finite")
        if not np.isfinite(ν) or not 0.0 < ν < 0.5:
            raise ValueError("poisson_ratio must lie in (0, 0.5)")
        if not np.isfinite(σ_y0) or σ_y0 <= 0.0:
            raise ValueError("initial_yield_stress must be positive and finite")
        if not np.isfinite(H) or H < 0.0:
            raise ValueError("linear_hardening must be non-negative and finite")
        if not np.isfinite(tol) or tol <= 0.0:
            raise ValueError("yield_tolerance must be positive and finite")
        
        object.__setattr__(self, "young_modulus", E)
        object.__setattr__(self, "poisson_ratio", ν)
        object.__setattr__(self, "initial_yield_stress", σ_y0)
        object.__setattr__(self, "linear_hardening", H)
        object.__setattr__(self, "yield_tolerance", tol)

    @property
    def shear_modulus(self) -> float:
        """Shear modulus :math:`G = E / (2(1+\\nu))`."""
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def bulk_modulus(self) -> float:
        """Bulk modulus :math:`K = E / (3(1-2\\nu))`."""
        return self.young_modulus / (3.0 * (1.0 - 2.0 * self.poisson_ratio))

    @property
    def elastic_matrix(self) -> np.ndarray:
        """6x6 elastic tangent in engineering-strain Voigt form."""
        G = self.shear_modulus
        K = self.bulk_modulus
        λ = K - 2.0 * G / 3.0
        C = np.zeros((6, 6))
        C[:3, :3] = λ
        C[0, 0] = C[1, 1] = C[2, 2] = λ + 2.0 * G
        C[3, 3] = C[4, 4] = C[5, 5] = G
        return C

    def yield_stress(self, eq_plastic_strain: float) -> float:
        """Yield stress :math:`\\sigma_y = \\sigma_{y0} + H\\bar\\varepsilon^p`."""
        return self.initial_yield_stress + self.linear_hardening * float(eq_plastic_strain)

    def integrate_point(
            self,
            strain_increment: np.ndarray,
            stress_n: np.ndarray,
            eq_plastic_strain_n: float) -> J2LinearResponse:
        """Update a single integration point with closed-form solution."""
        Δε = np.asarray(strain_increment, dtype=float)
        σ_n = np.asarray(stress_n, dtype=float)
        if Δε.shape != (6,) or σ_n.shape != (6,):
            raise ValueError("strain_increment and stress_n must have shape (6,)")
        eqp_n = float(eq_plastic_strain_n)

        # 1. Elastic predictor
        stress_trial = σ_n + self.elastic_matrix @ Δε
        stress_trial_tensor = stress_from_voigt(stress_trial)
        pressure_trial = float(np.trace(stress_trial_tensor)) / 3.0
        s_trial = stress_trial_tensor - pressure_trial * np.eye(3)
        q_trial = float(np.sqrt(1.5 * np.sum(s_trial * s_trial)))

        # 2. Trial yield condition
        σ_y_n = self.yield_stress(eqp_n)
        f_trial = q_trial - σ_y_n
        
        if f_trial <= self.yield_tolerance * max(σ_y_n, 1.0):
            # Elastic step
            return J2LinearResponse(stress_trial, self.elastic_matrix, eqp_n, False)

        # 3. Plastic multiplier (closed-form solution)
        G = self.shear_modulus
        H = self.linear_hardening
        delta_gamma = f_trial / (3.0 * G + H)
        
        if delta_gamma < 0.0:
            raise MaterialIntegrationError(
                f"negative plastic multiplier: delta_gamma={delta_gamma:.6e}, "
                f"f_trial={f_trial:.6e}, q_trial={q_trial:.6e}")

        # 4. Radial return
        eqp_trial = eqp_n + delta_gamma
        β = 1.0 - 3.0 * G * delta_gamma / q_trial
        stress_tensor = pressure_trial * np.eye(3) + β * s_trial
        stress = stress_to_voigt(stress_tensor)

        # 5. Consistent tangent
        tangent = self.consistent_tangent(s_trial, q_trial, delta_gamma)
        
        return J2LinearResponse(stress, tangent, eqp_trial, True)

    def consistent_tangent(
            self,
            s_trial: np.ndarray,
            q_trial: float,
            delta_gamma: float) -> np.ndarray:
        r"""Algorithmic tangent for linear hardening.
        
        .. math::
        
           \delta\sigma = K\,\text{tr}(\delta\varepsilon)\,I
           + 2G\beta\,\text{dev}(\delta\varepsilon)
           - 4G^2\left[\frac{1}{3G+H} - \frac{\Delta\gamma}{q^{\text{tr}}}\right]
           n(n:\delta\varepsilon)
        """
        G = self.shear_modulus
        K = self.bulk_modulus
        H = self.linear_hardening
        β = 1.0 - 3.0 * G * delta_gamma / float(q_trial)
        n = (1.5 / float(q_trial)) * np.asarray(s_trial, dtype=float)
        coefficient = 1.0 / (3.0 * G + H) - delta_gamma / float(q_trial)
        
        tangent = np.empty((6, 6))
        for component in range(6):
            δ_eps = engineering_strain_basis(component)
            dev = δ_eps - (np.trace(δ_eps) / 3.0) * np.eye(3)
            δ_sigma = (
                K * np.trace(δ_eps) * np.eye(3)
                + 2.0 * G * β * dev
                - 4.0 * G * G * coefficient * float(np.sum(n * δ_eps)) * n
            )
            tangent[:, component] = stress_to_voigt(δ_sigma)
        return tangent

    def integrate(
            self,
            strain_increment: np.ndarray,
            stress_n: np.ndarray,
            eq_plastic_strain_n: np.ndarray):
        """Batched integration for multiple integration points.
        
        Returns
        -------
        stress : ndarray, shape (n_points, 6)
        tangent : ndarray, shape (n_points, 6, 6)
        eq_plastic_strain : ndarray, shape (n_points,)
        """
        Δε = np.asarray(strain_increment, dtype=float)
        σ_n = np.asarray(stress_n, dtype=float)
        eqp_n = np.asarray(eq_plastic_strain_n, dtype=float)
        
        if Δε.ndim == 1:
            Δε = Δε.reshape(1, -1)
        if σ_n.ndim == 1:
            σ_n = σ_n.reshape(1, -1)
        eqp_n = np.atleast_1d(eqp_n)
        
        if Δε.shape != σ_n.shape or Δε.ndim != 2 or Δε.shape[1] != 6:
            raise ValueError(
                "strain_increment and stress_n must both have shape (n_points, 6)")
        if eqp_n.shape != (Δε.shape[0],):
            raise ValueError(
                "eq_plastic_strain_n must have shape (n_points,)")

        count = Δε.shape[0]
        stress = np.empty((count, 6))
        tangent = np.empty((count, 6, 6))
        eqp_trial = np.empty(count)
        
        for index in range(count):
            try:
                response = self.integrate_point(Δε[index], σ_n[index], eqp_n[index])
            except MaterialIntegrationError as error:
                raise MaterialIntegrationError(
                    f"material integration failed at integration point {index}: {error}"
                ) from error
            stress[index] = response.stress
            tangent[index] = response.tangent
            eqp_trial[index] = response.equivalent_plastic_strain
        
        return stress, tangent, eqp_trial


def von_mises_stress(stress: np.ndarray) -> np.ndarray:
    r"""Von Mises equivalent stress :math:`q=\sqrt{3/2\,s:s}`."""
    vector = np.asarray(stress, dtype=float)
    if vector.shape[-1] != 6:
        raise ValueError("stress must have a trailing dimension of six")
    tensor = np.empty(vector.shape[:-1] + (3, 3))
    tensor[..., 0, 0] = vector[..., 0]
    tensor[..., 1, 1] = vector[..., 1]
    tensor[..., 2, 2] = vector[..., 2]
    tensor[..., 0, 1] = tensor[..., 1, 0] = vector[..., 3]
    tensor[..., 1, 2] = tensor[..., 2, 1] = vector[..., 4]
    tensor[..., 0, 2] = tensor[..., 2, 0] = vector[..., 5]
    pressure = np.trace(tensor, axis1=-2, axis2=-1) / 3.0
    deviator = tensor - pressure[..., None, None] * np.eye(3)
    return np.sqrt(1.5 * np.sum(deviator * deviator, axis=(-2, -1)))


def equivalent_plastic_strain(state: J2LinearState) -> np.ndarray:
    """Return the accumulated equivalent plastic strain."""
    if not isinstance(state, J2LinearState):
        raise TypeError("state must be a J2LinearState")
    return state.equivalent_plastic_strain.copy()


def plastic_flag(state: J2LinearState, tolerance: float = 0.0) -> np.ndarray:
    """Return ``equivalent_plastic_strain > tolerance`` per integration point."""
    if not isinstance(state, J2LinearState):
        raise TypeError("state must be a J2LinearState")
    threshold = float(tolerance)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("tolerance must be non-negative and finite")
    return state.equivalent_plastic_strain > threshold


__all__ = [
    "J2LinearPlasticity",
    "J2LinearResponse",
    "J2LinearState",
    "MaterialIntegrationError",
    "equivalent_plastic_strain",
    "plastic_flag",
    "von_mises_stress",
]
