r"""Small-strain J2 (von Mises) plasticity with saturating isotropic hardening.

Scope
-----
This module only implements the material-point constitutive update

.. math::

   (\Delta\varepsilon,\; \sigma_n,\; \bar\varepsilon^p_n)
   \;\longrightarrow\;
   (\sigma_{n+1},\; \mathbb C_{\mathrm{alg}},\; \bar\varepsilon^p_{n+1}).

It never touches shape functions, supports, node numbering, sparse matrices,
boundary conditions, linear solvers, or the global Newton loop.

Conventions
-----------
The engineering-strain Voigt ordering of :mod:`core.tensor` is used:

* stress   ``[s11, s22, s33, s12, s23, s13]``
* strain   ``[e11, e22, e33, 2*e12, 2*e23, 2*e13]``

so that ``sigma^T strain`` is the work-conjugate scalar product and the
elastic tangent is the standard 6x6 matrix with shear diagonal ``G``.  All
internal J2 algebra uses 3x3 symmetric tensors and converts to Voigt only at
the interface boundary.

Constitutive model
------------------
Additive split ``epsilon = epsilon_e + epsilon_p`` with ``sigma = C : eps_e``
and the von Mises yield function

.. math::

   f(\sigma, \bar\varepsilon^p) = q - \sigma_y(\bar\varepsilon^p),
   \qquad q = \sqrt{\tfrac{3}{2}\,s:s}.

The hardening law of the reference model is

.. math::

   \sigma_y(\bar\varepsilon^p) =
   \sigma_{\mathrm{sat}}
   + H_{\mathrm{lin}}\bar\varepsilon^p
   + (\sigma_{y0}-\sigma_{\mathrm{sat}})\exp(-b\bar\varepsilon^p),

.. math::

   H(\bar\varepsilon^p) = \frac{\mathrm d\sigma_y}{\mathrm d\bar\varepsilon^p}
   = H_{\mathrm{lin}}
   + b\,(\sigma_{\mathrm{sat}}-\sigma_{y0})\exp(-b\bar\varepsilon^p).

Sign convention
---------------
Tension-positive Cauchy stress, consistent with
:class:`~materials.linear_elastic.LinearElasticIsotropic` and with
``B^T sigma`` internal-force assembly.

Algorithm
---------
Elastic predictor, radial return, and a scalar local Newton iteration on the
plastic multiplier increment.  The algorithmic tangent is the exact
linearization of the discrete update, evaluated by applying the tensor
operator of Section 11 of the development document to the six engineering
strain basis tensors.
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

#: Exponent clip: ``exp(-b*eqp)`` is negligible beyond ~700 and overflows after.
_MAX_HARDENING_EXPONENT = 700.0


class MaterialIntegrationError(RuntimeError):
    """Raised when a material-point update cannot be completed.

    The message carries the integration-point index when the caller supplies
    one, so that the assembly layer can report the offending point instead of
    printing per-point warnings.
    """


@dataclass(frozen=True)
class J2State:
    """Committed material state of every integration point.

    ``stress`` has shape ``(n_integration_points, 6)`` in engineering Voigt
    form and ``equivalent_plastic_strain`` has shape
    ``(n_integration_points,)``.  Continuum arrays are used deliberately: one
    material object is shared by all points and no per-point Python object is
    created.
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
        """Number of integration points carried by the state."""
        return int(self.stress.shape[0])

    @classmethod
    def zeros(cls, point_count: int) -> "J2State":
        """Return the virgin state of ``point_count`` integration points."""
        count = int(point_count)
        if count < 0:
            raise ValueError("point_count must be non-negative")
        return cls(
            stress=np.zeros((count, 6)),
            equivalent_plastic_strain=np.zeros(count),
        )

    def copy(self) -> "J2State":
        """Return an independent copy (used to snapshot committed state)."""
        return J2State(self.stress, self.equivalent_plastic_strain)


class J2PointResponse(NamedTuple):
    """Trial response of a single integration point.

    ``stress`` and ``tangent`` are in the six-component engineering Voigt
    convention; ``is_plastic`` and ``local_iterations`` are diagnostics only
    and are never required by the assembly or solver layers.
    """

    stress: np.ndarray
    tangent: np.ndarray
    equivalent_plastic_strain: float
    is_plastic: bool
    local_iterations: int


class J2SaturationPlasticity:
    r"""J2 plasticity with nonlinear isotropic saturation hardening.

    Parameters
    ----------
    young_modulus, poisson_ratio:
        Isotropic elastic constants.  ``-1 < nu < 0.5`` is enforced.
    initial_yield_stress:
        Initial yield stress :math:`\sigma_{y0} > 0`.
    linear_hardening:
        Long-range linear hardening modulus :math:`H_{\mathrm{lin}} \ge 0`.
    saturation_stress:
        Saturation stress parameter :math:`\sigma_{\mathrm{sat}}`.
    saturation_rate:
        Saturation rate :math:`b \ge 0`.
    yield_tolerance:
        Relative tolerance of the trial yield test.
    local_tolerance:
        Relative tolerance of the local Newton iteration on the plastic
        multiplier.
    local_max_iterations:
        Maximum number of local Newton iterations.
    hardening_overhead:
        Relative stress scale added to the ``abs`` floor of the local Newton
        tolerance, so that very small yield stresses remain solvable.
    """

    def __init__(
            self,
            young_modulus: float,
            poisson_ratio: float,
            initial_yield_stress: float,
            linear_hardening: float,
            saturation_stress: float,
            saturation_rate: float,
            *,
            yield_tolerance: float = 1.0e-10,
            local_tolerance: float = 1.0e-12,
            local_max_iterations: int = 25,
            hardening_overhead: float = 1.0e-6,
            debug: bool = False):
        E = float(young_modulus)
        ν = float(poisson_ratio)
        σ_y0 = float(initial_yield_stress)
        H_lin = float(linear_hardening)
        σ_sat = float(saturation_stress)
        b = float(saturation_rate)
        if not np.isfinite(E) or E <= 0.0:
            raise ValueError("young_modulus must be positive and finite")
        if not np.isfinite(ν) or not -1.0 < ν < 0.5:
            raise ValueError("poisson_ratio must satisfy -1 < nu < 0.5")
        if not np.isfinite(σ_y0) or σ_y0 <= 0.0:
            raise ValueError("initial_yield_stress must be positive and finite")
        if not np.isfinite(H_lin) or H_lin < 0.0:
            raise ValueError("linear_hardening must be non-negative and finite")
        if not np.isfinite(σ_sat):
            raise ValueError("saturation_stress must be finite")
        if not np.isfinite(b) or b < 0.0:
            raise ValueError("saturation_rate must be non-negative and finite")
        for name, value in (
                ("yield_tolerance", yield_tolerance),
                ("local_tolerance", local_tolerance)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if int(local_max_iterations) < 1:
            raise ValueError("local_max_iterations must be positive")
        if not np.isfinite(hardening_overhead) or hardening_overhead < 0.0:
            raise ValueError("hardening_overhead must be non-negative and finite")

        self.young_modulus = E
        self.poisson_ratio = ν
        self.shear_modulus = E/(2.0*(1.0+ν))
        self.bulk_modulus = E/(3.0*(1.0-2.0*ν))
        self.initial_yield_stress = σ_y0
        self.linear_hardening = H_lin
        self.saturation_stress = σ_sat
        self.saturation_rate = b
        self.yield_tolerance = float(yield_tolerance)
        self.local_tolerance = float(local_tolerance)
        self.local_max_iterations = int(local_max_iterations)
        self.hardening_overhead = float(hardening_overhead)
        self.debug = bool(debug)

    # ------------------------------------------------------------------
    # Elastic constants
    # ------------------------------------------------------------------
    @property
    def lame_lambda(self) -> float:
        """First Lame parameter ``lambda = K - 2G/3``."""
        return self.bulk_modulus - 2.0*self.shear_modulus/3.0

    @property
    def elastic_matrix(self) -> np.ndarray:
        """Return the 6x6 isotropic elastic tangent in engineering Voigt form."""
        G = self.shear_modulus
        λ = self.lame_lambda
        C = np.zeros((6, 6))
        C[:3, :3] = λ
        np.fill_diagonal(C[:3, :3], λ+2.0*G)
        C[3:, 3:] = G*np.eye(3)
        return C

    # ------------------------------------------------------------------
    # Hardening law
    # ------------------------------------------------------------------
    def yield_stress(self, eq_plastic_strain) -> np.ndarray:
        r"""Return :math:`\sigma_y(\bar\varepsilon^p)`.

        ``eq_plastic_strain`` may be a scalar or an array; the return value
        follows the input shape.
        """
        eqp = np.asarray(eq_plastic_strain, dtype=float)
        if np.any(eqp < 0.0):
            raise ValueError("equivalent plastic strain must be non-negative")
        exponent = np.clip(
            -self.saturation_rate*eqp, -_MAX_HARDENING_EXPONENT, 0.0)
        return (
            self.saturation_stress
            + self.linear_hardening*eqp
            + (self.initial_yield_stress-self.saturation_stress)*np.exp(exponent)
        )

    def hardening_modulus(self, eq_plastic_strain) -> np.ndarray:
        r"""Return :math:`H(\bar\varepsilon^p) = \mathrm d\sigma_y/\mathrm d\bar\varepsilon^p`.

        Implemented independently of :meth:`yield_stress` so that the two
        formulas of the development document never drift apart; the
        finite-difference test in the material-point suite ties them together.
        """
        eqp = np.asarray(eq_plastic_strain, dtype=float)
        if np.any(eqp < 0.0):
            raise ValueError("equivalent plastic strain must be non-negative")
        exponent = np.clip(
            -self.saturation_rate*eqp, -_MAX_HARDENING_EXPONENT, 0.0)
        return (
            self.linear_hardening
            + self.saturation_rate*(self.saturation_stress-self.initial_yield_stress)
            * np.exp(exponent)
        )

    # ------------------------------------------------------------------
    # Single-point integration
    # ------------------------------------------------------------------
    def _local_tolerance_scale(self, q_trial: float, yield_stress_n: float) -> float:
        """Stress scale of the local Newton residual (absolute + relative)."""
        return self.local_tolerance*max(
            float(q_trial), float(yield_stress_n), 0.0) + self.hardening_overhead

    def solve_plastic_multiplier(
            self, q_trial: float, eq_plastic_strain_n: float
    ) -> tuple[float, int]:
        r"""Solve :math:`g(\Delta\gamma)=0` by local Newton iteration.

        .. math::

           g(\Delta\gamma) = q^{tr} - 3G\Delta\gamma
           - \sigma_y(\bar\varepsilon^p_n + \Delta\gamma).

        The start value is the linearly predicted multiplier, which is
        non-negative and already close to the solution.  A failure to reach
        the local tolerance raises :class:`MaterialIntegrationError` instead of
        silently returning an unconverged state.
        """
        G = self.shear_modulus
        eqp_n = float(eq_plastic_strain_n)
        σ_y_n = float(self.yield_stress(eqp_n))
        f_trial = float(q_trial) - σ_y_n
        H_n = float(self.hardening_modulus(eqp_n))
        scale = self._local_tolerance_scale(q_trial, σ_y_n)
        delta_gamma = max(0.0, f_trial/(3.0*G+H_n))
        for local_iteration in range(self.local_max_iterations):
            eqp_trial = eqp_n + delta_gamma
            residual = (
                float(q_trial)
                - 3.0*G*delta_gamma
                - float(self.yield_stress(eqp_trial))
            )
            if abs(residual) <= scale:
                return delta_gamma, local_iteration
            hardening = float(self.hardening_modulus(eqp_trial))
            # Keep the iterate admissible (Delta gamma >= 0): the residual is
            # then always evaluated with a physical hardening argument.
            delta_gamma = max(0.0, delta_gamma+residual/(3.0*G+hardening))
        raise MaterialIntegrationError(
            "local Newton iteration for the plastic multiplier did not "
            f"converge in {self.local_max_iterations} iterations: "
            f"q_trial={q_trial:.6e}, eq_plastic_strain_n={eqp_n:.6e}, "
            f"delta_gamma={delta_gamma:.6e}, residual={residual:.6e}, "
            f"tolerance={scale:.6e}")

    def consistent_tangent(
            self,
            s_trial: np.ndarray,
            q_trial: float,
            delta_gamma: float,
            eq_plastic_strain: float) -> np.ndarray:
        r"""Return the algorithmic tangent ``d sigma_{n+1}/d eps_{n+1}``.

        Tensor form (development document, Section 11):

        .. math::

           \delta\sigma =
           K\,\mathrm{tr}(\delta\varepsilon)\,I
           + 2G\beta\,\mathrm{dev}(\delta\varepsilon)
           - 4G^2\left[
               \frac{1}{3G+H_{n+1}} - \frac{\Delta\gamma}{q^{tr}}
             \right] n\,\left(n:\delta\varepsilon\right),

        with ``beta = 1 - 3*G*delta_gamma/q_trial`` and
        ``n = 3/2 * s_trial/q_trial``.  The 6x6 matrix is built by applying
        that operator to the six engineering strain basis tensors, which keeps
        the engineering-shear mapping consistent with ``B`` by construction.
        """
        G = self.shear_modulus
        K = self.bulk_modulus
        β = 1.0-3.0*G*delta_gamma/float(q_trial)
        H_next = float(self.hardening_modulus(eq_plastic_strain))
        n = (1.5/float(q_trial))*np.asarray(s_trial, dtype=float)
        coefficient = (
            1.0/(3.0*G+H_next) - delta_gamma/float(q_trial))
        tangent = np.empty((6, 6))
        for component in range(6):
            δ_eps = engineering_strain_basis(component)
            dev = δ_eps - (np.trace(δ_eps)/3.0)*np.eye(3)
            δ_sigma = (
                K*np.trace(δ_eps)*np.eye(3)
                + 2.0*G*β*dev
                - 4.0*G*G*coefficient*float(np.sum(n*δ_eps))*n
            )
            tangent[:, component] = stress_to_voigt(δ_sigma)
        return tangent

    def integrate_point(
            self,
            strain_increment: np.ndarray,
            stress_n: np.ndarray,
            eq_plastic_strain_n: float) -> J2PointResponse:
        """Update a single integration point from its committed state."""
        Δε = np.asarray(strain_increment, dtype=float)
        σ_n = np.asarray(stress_n, dtype=float)
        if Δε.shape != (6,) or σ_n.shape != (6,):
            raise ValueError("strain_increment and stress_n must have shape (6,)")
        eqp_n = float(eq_plastic_strain_n)

        # 1. Elastic predictor.
        stress_trial = σ_n + self.elastic_matrix @ Δε
        stress_trial_tensor = stress_from_voigt(stress_trial)
        pressure_trial = float(np.trace(stress_trial_tensor))/3.0
        s_trial = stress_trial_tensor-pressure_trial*np.eye(3)
        q_trial = float(np.sqrt(1.5*np.sum(s_trial*s_trial)))

        # 2. Trial yield condition.
        σ_y_n = float(self.yield_stress(eqp_n))
        f_trial = q_trial-σ_y_n
        if f_trial <= self.yield_tolerance*max(σ_y_n, 1.0):
            return J2PointResponse(
                stress_trial, self.elastic_matrix, eqp_n, False, 0)

        # 3. Plastic multiplier (only reachable with q_trial > 0).
        delta_gamma, local_iterations = self.solve_plastic_multiplier(
            q_trial, eqp_n)
        if delta_gamma < -self.local_tolerance*max(q_trial, 1.0):
            raise MaterialIntegrationError(
                "radial return produced a negative plastic multiplier: "
                f"delta_gamma={delta_gamma:.6e}, q_trial={q_trial:.6e}")

        # 4. Radial return.
        eqp_trial = eqp_n+delta_gamma
        β = 1.0-3.0*self.shear_modulus*delta_gamma/q_trial
        stress_tensor = pressure_trial*np.eye(3)+β*s_trial
        stress = stress_to_voigt(stress_tensor)

        # 5. Consistent tangent.
        tangent = self.consistent_tangent(
            s_trial, q_trial, delta_gamma, eqp_trial)
        if self.debug and not (
                np.all(np.isfinite(stress)) and np.all(np.isfinite(tangent))):
            raise MaterialIntegrationError(
                "plastic update produced a non-finite stress or tangent")
        return J2PointResponse(
            stress, tangent, eqp_trial, True, local_iterations)

    # ------------------------------------------------------------------
    # Batched integration
    # ------------------------------------------------------------------
    def integrate(
            self,
            strain_increment: np.ndarray,
            stress_n: np.ndarray,
            eq_plastic_strain_n: np.ndarray):
        """Update every integration point of a block of committed state.

        Parameters
        ----------
        strain_increment:
            ``(n_points, 6)`` engineering strain increments measured **from
            the committed state**, not from the previous Newton iterate.
        stress_n:
            ``(n_points, 6)`` committed stress.
        eq_plastic_strain_n:
            ``(n_points,)`` committed equivalent plastic strain.

        Returns
        -------
        stress, tangent, equivalent_plastic_strain_trial:
            ``(n_points, 6)``, ``(n_points, 6, 6)`` and ``(n_points,)``.
            The tangent is ``C_elastic`` at every point on the elastic branch.

        The material never mutates ``stress_n`` or ``eq_plastic_strain_n``;
        the caller decides when the trial state becomes committed.
        """
        stress, tangent, eqp, _, _ = self.integrate_with_diagnostics(
            strain_increment, stress_n, eq_plastic_strain_n)
        return stress, tangent, eqp

    def integrate_with_diagnostics(
            self,
            strain_increment: np.ndarray,
            stress_n: np.ndarray,
            eq_plastic_strain_n: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batched integration plus the optional per-point diagnostics.

        Returns the same three arrays as :meth:`integrate` followed by
        ``is_plastic`` (``(n_points,)`` bool) and ``local_iterations``
        (``(n_points,)`` int).  The diagnostics are never required by the
        assembly or solver layers; they exist for verification and reporting.
        """
        Δε = np.asarray(strain_increment, dtype=float)
        σ_n = np.asarray(stress_n, dtype=float)
        eqp_n = np.asarray(eq_plastic_strain_n, dtype=float)
        if Δε.ndim == 1:
            Δε = Δε.reshape(1, -1)
        if σ_n.ndim == 1:
            σ_n = σ_n.reshape(1, -1)
        eqp_n = np.atleast_1d(np.asarray(eqp_n, dtype=float))
        if Δε.shape != σ_n.shape or Δε.ndim != 2 or Δε.shape[1] != 6:
            raise ValueError(
                "strain_increment and stress_n must both have shape (n_points, 6)")
        if eqp_n.shape != (Δε.shape[0],):
            raise ValueError(
                "eq_plastic_strain_n must have shape (n_points,)")
        if not (np.all(np.isfinite(Δε)) and np.all(np.isfinite(σ_n))
                and np.all(np.isfinite(eqp_n))):
            raise ValueError("material integration input must be finite")

        count = 1 if Δε.ndim == 1 else Δε.shape[0]
        stress = np.empty((count, 6))
        tangent = np.empty((count, 6, 6))
        eqp_trial = np.empty(count)
        is_plastic = np.zeros(count, dtype=bool)
        local_iterations = np.zeros(count, dtype=int)
        for index in range(count):
            try:
                response = self.integrate_point(
                    Δε[index], σ_n[index], eqp_n[index] if eqp_n.ndim else eqp_n)
            except MaterialIntegrationError as error:
                raise MaterialIntegrationError(
                    f"material integration failed at integration point "
                    f"{index}: {error}") from error
            stress[index] = response.stress
            tangent[index] = response.tangent
            eqp_trial[index] = response.equivalent_plastic_strain
            is_plastic[index] = response.is_plastic
            local_iterations[index] = response.local_iterations
        return stress, tangent, eqp_trial, is_plastic, local_iterations


def von_mises_stress(stress: np.ndarray) -> np.ndarray:
    r"""Return the von Mises equivalent stress :math:`q=\sqrt{3/2\,s:s}`.

    ``stress`` is an engineering-Voigt array of shape ``(..., 6)``; the return
    value has the leading shape.  This is a pure post-processing helper: the
    material integration does not depend on it.
    """
    vector = np.asarray(stress, dtype=float)
    if vector.shape[-1] != 6:
        raise ValueError("stress must have a trailing dimension of six")
    tensor = np.empty(vector.shape[:-1]+(3, 3))
    tensor[..., 0, 0] = vector[..., 0]
    tensor[..., 1, 1] = vector[..., 1]
    tensor[..., 2, 2] = vector[..., 2]
    tensor[..., 0, 1] = tensor[..., 1, 0] = vector[..., 3]
    tensor[..., 1, 2] = tensor[..., 2, 1] = vector[..., 4]
    tensor[..., 0, 2] = tensor[..., 2, 0] = vector[..., 5]
    pressure = np.trace(tensor, axis1=-2, axis2=-1)/3.0
    deviator = tensor-pressure[..., None, None]*np.eye(3)
    return np.sqrt(1.5*np.sum(deviator*deviator, axis=(-2, -1)))


def equivalent_plastic_strain(state: "J2State") -> np.ndarray:
    """Return the accumulated equivalent plastic strain of a material state."""
    if not isinstance(state, J2State):
        raise TypeError("state must be a J2State")
    return state.equivalent_plastic_strain.copy()


def plastic_flag(state: "J2State", tolerance: float = 0.0) -> np.ndarray:
    """Return ``equivalent_plastic_strain > tolerance`` per integration point."""
    if not isinstance(state, J2State):
        raise TypeError("state must be a J2State")
    threshold = float(tolerance)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("tolerance must be non-negative and finite")
    return state.equivalent_plastic_strain > threshold


__all__ = [
    "J2PointResponse",
    "J2SaturationPlasticity",
    "J2State",
    "MaterialIntegrationError",
    "equivalent_plastic_strain",
    "plastic_flag",
    "von_mises_stress",
]
