"""Finite-strain multiplicative J2 plasticity with Hencky elasticity.

The material uses ``F = Fe Fp`` and stores ``Cp_inv = inv(Fp.T @ Fp)``.  A
material call is pure: it integrates every point from the supplied committed
state and returns a separate trial state.  The tangent is the directional
derivative of the discrete update with respect to the total deformation
gradient, represented as ``dP_dF[i,A,j,B]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._symmetric_tensor_functions import (
    symmetric_exp,
    symmetric_log,
    symmetric_log_frechet,
)
from .finite_strain_contracts import (
    FiniteStrainJ2State,
    FiniteStrainMaterialIntegrationError,
    FiniteStrainMaterialResponse,
    FiniteStrainObservedFields,
    InvalidDeformationError,
    InvalidMaterialStateError,
)


_IDENTITY = np.eye(3)


def _deviatoric(value: np.ndarray) -> np.ndarray:
    return np.asarray(value) - np.trace(value)/3.0*_IDENTITY


def _as_batch_F(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 2:
        array = array.reshape(1, 3, 3)
    if array.ndim != 3 or array.shape[1:] != (3, 3):
        raise ValueError("deformation_gradients must have shape (Q, 3, 3)")
    if not np.all(np.isfinite(array)):
        raise ValueError("deformation_gradients must be finite")
    return array


@dataclass(frozen=True)
class _PointResponse:
    first_piola: np.ndarray
    kirchhoff: np.ndarray
    cauchy: np.ndarray
    cp_inv: np.ndarray
    eqp: float
    jacobian: float
    energy: float
    plastic_increment: float
    yielded: bool
    local_iterations: int
    tangent: np.ndarray | None


class FiniteStrainJ2Hencky:
    """Rate-independent finite-strain J2 plasticity.

    The elastic energy is quadratic in the elastic logarithmic strain.  The
    yield function uses the deviatoric Kirchhoff stress and the scalar
    equivalent plastic strain.  ``saturation_increment`` is the positive Voce
    increment above the initial yield stress.
    """

    def __init__(
            self, *, young_modulus: float, poisson_ratio: float,
            initial_yield_stress: float, linear_hardening: float = 0.0,
            saturation_increment: float = 0.0, saturation_rate: float = 0.0,
            yield_tolerance: float = 1.0e-10,
            local_tolerance: float = 1.0e-12,
            local_max_iterations: int = 30,
            minimum_jacobian: float = 1.0e-12):
        values = {
            "young_modulus": young_modulus,
            "poisson_ratio": poisson_ratio,
            "initial_yield_stress": initial_yield_stress,
            "linear_hardening": linear_hardening,
            "saturation_increment": saturation_increment,
            "saturation_rate": saturation_rate,
            "yield_tolerance": yield_tolerance,
            "local_tolerance": local_tolerance,
            "minimum_jacobian": minimum_jacobian,
        }
        if not all(np.isfinite(float(item)) for item in values.values()):
            raise ValueError("finite-strain material parameters must be finite")
        E = float(young_modulus)
        nu = float(poisson_ratio)
        sigma_y0 = float(initial_yield_stress)
        Hlin = float(linear_hardening)
        Q = float(saturation_increment)
        b = float(saturation_rate)
        if E <= 0.0 or not -1.0 < nu < 0.5 or sigma_y0 <= 0.0:
            raise ValueError("invalid elastic or initial-yield parameters")
        if Hlin < 0.0 or Q < 0.0 or b < 0.0:
            raise ValueError("hardening parameters must be non-negative")
        if yield_tolerance <= 0.0 or local_tolerance <= 0.0:
            raise ValueError("material tolerances must be positive")
        if int(local_max_iterations) != local_max_iterations or local_max_iterations < 1:
            raise ValueError("local_max_iterations must be a positive integer")
        if minimum_jacobian <= 0.0:
            raise ValueError("minimum_jacobian must be positive")
        self.young_modulus = E
        self.poisson_ratio = nu
        self.initial_yield_stress = sigma_y0
        self.linear_hardening = Hlin
        self.saturation_increment = Q
        self.saturation_rate = b
        self.yield_tolerance = float(yield_tolerance)
        self.local_tolerance = float(local_tolerance)
        self.local_max_iterations = int(local_max_iterations)
        self.minimum_jacobian = float(minimum_jacobian)

    @property
    def shear_modulus(self) -> float:
        return self.young_modulus/(2.0*(1.0+self.poisson_ratio))

    @property
    def bulk_modulus(self) -> float:
        return self.young_modulus/(3.0*(1.0-2.0*self.poisson_ratio))

    def yield_stress(self, equivalent_plastic_strain: float) -> float:
        alpha = float(equivalent_plastic_strain)
        if alpha < 0.0 or not np.isfinite(alpha):
            raise ValueError("equivalent_plastic_strain must be non-negative")
        z = min(self.saturation_rate*alpha, 700.0)
        return (self.initial_yield_stress + self.linear_hardening*alpha
                + self.saturation_increment*(-np.expm1(-z)))

    def hardening_modulus(self, equivalent_plastic_strain: float) -> float:
        alpha = float(equivalent_plastic_strain)
        z = min(self.saturation_rate*alpha, 700.0)
        return self.linear_hardening + (
            self.saturation_increment*self.saturation_rate*np.exp(-z))

    def initial_state(self, point_count: int) -> FiniteStrainJ2State:
        return FiniteStrainJ2State.virgin(point_count)

    def _validate_state(self, state: FiniteStrainJ2State, count: int) -> None:
        if not isinstance(state, FiniteStrainJ2State):
            raise TypeError("state_n must be a FiniteStrainJ2State")
        if state.point_count != count:
            raise ValueError("state_n point count does not match F")
        # FiniteStrainJ2State validates these invariants on construction.  A
        # second check keeps manually mutated NumPy arrays from crossing the
        # material boundary.
        for index, cp_inv in enumerate(state.plastic_metric_inverse):
            eigenvalues = np.linalg.eigvalsh(0.5*(cp_inv+cp_inv.T))
            determinant = float(np.linalg.det(cp_inv))
            if (np.any(eigenvalues <= 0.0)
                    or not np.isclose(determinant, 1.0,
                                      atol=2.0e-10, rtol=2.0e-10)):
                raise InvalidMaterialStateError(
                    f"invalid C_p^-1 at integration point {index}")

    def _hardening_root(
            self, q_trial: float, eqp_n: float) -> tuple[float, int]:
        lower = 0.0
        upper = q_trial/(3.0*self.shear_modulus)
        residual_scale = max(q_trial, self.yield_stress(eqp_n), 1.0)
        gamma = min(max((q_trial-self.yield_stress(eqp_n))
                        /(3.0*self.shear_modulus
                          + self.hardening_modulus(eqp_n)), lower), upper)
        residual = np.inf
        for iteration in range(1, self.local_max_iterations+1):
            alpha = eqp_n+gamma
            residual = (q_trial-3.0*self.shear_modulus*gamma
                        -self.yield_stress(alpha))
            if abs(residual) <= self.local_tolerance*residual_scale:
                return gamma, iteration
            derivative = -3.0*self.shear_modulus-self.hardening_modulus(alpha)
            candidate = gamma-residual/derivative
            if residual > 0.0:
                lower = gamma
            else:
                upper = gamma
            if candidate <= lower or candidate >= upper or not np.isfinite(candidate):
                candidate = 0.5*(lower+upper)
            gamma = candidate
        raise FiniteStrainMaterialIntegrationError(
            "plastic multiplier did not converge: "
            f"q_trial={q_trial:.6e}, eqp_n={eqp_n:.6e}, "
            f"residual={residual:.6e}, tolerance="
            f"{self.local_tolerance*residual_scale:.6e}")

    def _point_response(
            self, F: np.ndarray, cp_inv_n: np.ndarray, eqp_n: float,
            *, need_tangent: bool) -> _PointResponse:
        J = float(np.linalg.det(F))
        if not np.isfinite(J) or J <= self.minimum_jacobian:
            raise InvalidDeformationError(
                f"deformation gradient has inadmissible J={J:.6e}")
        cp_inv_n = 0.5*(cp_inv_n+cp_inv_n.T)
        try:
            be_trial = 0.5*(F@cp_inv_n@F.T + (F@cp_inv_n@F.T).T)
            ee_trial = symmetric_log(be_trial)/2.0
        except ValueError as error:
            raise InvalidMaterialStateError(
                "elastic trial tensor is not positive definite") from error
        G = self.shear_modulus
        K = self.bulk_modulus
        s_trial = 2.0*G*_deviatoric(ee_trial)
        q_trial = float(np.sqrt(max(0.0, 1.5*np.sum(s_trial*s_trial))))
        pressure = K*float(np.trace(ee_trial))
        f_trial = q_trial-self.yield_stress(eqp_n)
        yielded = f_trial > self.yield_tolerance*max(
            self.yield_stress(eqp_n), self.initial_yield_stress)
        gamma = 0.0
        local_iterations = 0
        if yielded:
            if q_trial <= 0.0:
                raise FiniteStrainMaterialIntegrationError(
                    "plastic trial has zero deviatoric Kirchhoff stress")
            gamma, local_iterations = self._hardening_root(q_trial, eqp_n)
        alpha = eqp_n+gamma
        if gamma:
            n = 1.5*s_trial/q_trial
            ee = ee_trial-gamma*n
            beta = 1.0-3.0*G*gamma/q_trial
            s = beta*s_trial
            try:
                be = symmetric_exp(2.0*ee)
                F_inv = np.linalg.inv(F)
                cp_inv = 0.5*(F_inv@be@F_inv.T + (F_inv@be@F_inv.T).T)
            except (np.linalg.LinAlgError, ValueError) as error:
                raise FiniteStrainMaterialIntegrationError(
                    "plastic update produced an invalid elastic tensor") from error
        else:
            ee = ee_trial
            s = s_trial
            cp_inv = cp_inv_n.copy()
        tau = pressure*_IDENTITY+s
        F_inv = np.linalg.inv(F)
        P = tau@F_inv.T
        cauchy = tau/J
        energy = G*float(np.sum(_deviatoric(ee)*_deviatoric(ee))) + (
            0.5*K*float(np.trace(ee))**2)
        tangent = None
        if need_tangent:
            tangent = self._directional_tangent(
                F, cp_inv_n, s_trial, q_trial, gamma, alpha, tau)
        if not np.isfinite(np.linalg.det(cp_inv)) or np.linalg.det(cp_inv) <= 0.0:
            raise FiniteStrainMaterialIntegrationError(
                "plastic metric update is not positive definite")
        if not np.isclose(np.linalg.det(cp_inv), 1.0,
                          atol=2.0e-8, rtol=2.0e-8):
            raise FiniteStrainMaterialIntegrationError(
                "plastic metric update changed plastic volume")
        return _PointResponse(
            P, tau, cauchy, cp_inv, alpha, J, energy, gamma, yielded,
            local_iterations, tangent)

    def _directional_tangent(
            self, F: np.ndarray, cp_inv_n: np.ndarray,
            s_trial: np.ndarray, q_trial: float, gamma: float,
            alpha: float, tau: np.ndarray) -> np.ndarray:
        tangent = np.empty((3, 3, 3, 3))
        G = self.shear_modulus
        K = self.bulk_modulus
        beta = 1.0 if gamma == 0.0 else 1.0-3.0*G*gamma/q_trial
        n = None if gamma == 0.0 else 1.5*s_trial/q_trial
        coefficient = (0.0 if gamma == 0.0 else
                       1.0/(3.0*G+self.hardening_modulus(alpha))-gamma/q_trial)
        F_inv = np.linalg.inv(F)
        be_trial = F@cp_inv_n@F.T
        for j in range(3):
            for B in range(3):
                dF = np.zeros((3, 3))
                dF[j, B] = 1.0
                dbe = dF@cp_inv_n@F.T+F@cp_inv_n@dF.T
                dee = 0.5*symmetric_log_frechet(be_trial, dbe)
                dtau = K*np.trace(dee)*_IDENTITY+2.0*G*beta*_deviatoric(dee)
                if gamma != 0.0:
                    dtau -= (4.0*G*G*coefficient
                             *float(np.sum(n*dee))*n)
                dP = dtau@F_inv.T-tau@F_inv.T@dF.T@F_inv.T
                tangent[:, :, j, B] = dP
        return tangent

    def integrate(
            self, deformation_gradients: np.ndarray,
            state_n: FiniteStrainJ2State, *,
            need_tangent: bool = True) -> FiniteStrainMaterialResponse:
        F = _as_batch_F(deformation_gradients)
        self._validate_state(state_n, F.shape[0])
        responses: list[_PointResponse] = []
        for index in range(F.shape[0]):
            try:
                responses.append(self._point_response(
                    F[index], state_n.plastic_metric_inverse[index],
                    float(state_n.equivalent_plastic_strain[index]),
                    need_tangent=need_tangent))
            except (InvalidDeformationError, InvalidMaterialStateError,
                    FiniteStrainMaterialIntegrationError) as error:
                if isinstance(error, (InvalidDeformationError,
                                      InvalidMaterialStateError)):
                    if isinstance(error, InvalidDeformationError):
                        raise InvalidDeformationError(
                            f"material integration failed at point {index}: {error}") from error
                    raise
                raise FiniteStrainMaterialIntegrationError(
                    f"material integration failed at point {index}: {error}") from error
        state_trial = FiniteStrainJ2State(
            np.asarray([item.cp_inv for item in responses]),
            np.asarray([item.eqp for item in responses]))
        return FiniteStrainMaterialResponse(
            first_piola=np.asarray([item.first_piola for item in responses]),
            kirchhoff=np.asarray([item.kirchhoff for item in responses]),
            cauchy=np.asarray([item.cauchy for item in responses]),
            dP_dF=(None if not need_tangent else
                    np.asarray([item.tangent for item in responses])),
            state_trial=state_trial,
            jacobian=np.asarray([item.jacobian for item in responses]),
            elastic_energy_density=np.asarray([item.energy for item in responses]),
            plastic_increment=np.asarray([item.plastic_increment for item in responses]),
            yielded_this_update=np.asarray([item.yielded for item in responses]),
            local_iterations=np.asarray([item.local_iterations for item in responses]),
        )

    def observe(
            self, deformation_gradients: np.ndarray,
            state: FiniteStrainJ2State) -> FiniteStrainObservedFields:
        F = _as_batch_F(deformation_gradients)
        self._validate_state(state, F.shape[0])
        be_values = []
        ee_values = []
        P_values = []
        tau_values = []
        sigma_values = []
        J_values = []
        energy_values = []
        q_tau_values = []
        q_sigma_values = []
        for index, gradient in enumerate(F):
            J = float(np.linalg.det(gradient))
            if J <= self.minimum_jacobian:
                raise InvalidDeformationError(f"inadmissible J={J:.6e}")
            cp_inv = state.plastic_metric_inverse[index]
            be = 0.5*(gradient@cp_inv@gradient.T
                      +(gradient@cp_inv@gradient.T).T)
            ee = symmetric_log(be)/2.0
            tau = (self.bulk_modulus*np.trace(ee)*_IDENTITY
                   +2.0*self.shear_modulus*_deviatoric(ee))
            P = tau@np.linalg.inv(gradient).T
            sigma = tau/J
            q_tau = float(np.sqrt(1.5*np.sum(_deviatoric(tau)**2)))
            be_values.append(be); ee_values.append(ee); P_values.append(P)
            tau_values.append(tau); sigma_values.append(sigma)
            J_values.append(J); energy_values.append(
                self.shear_modulus*np.sum(_deviatoric(ee)**2)
                +0.5*self.bulk_modulus*np.trace(ee)**2)
            q_tau_values.append(q_tau); q_sigma_values.append(q_tau/J)
        return FiniteStrainObservedFields(
            np.asarray(be_values), np.asarray(ee_values), np.asarray(P_values),
            np.asarray(tau_values), np.asarray(sigma_values), np.asarray(J_values),
            np.asarray(energy_values), np.asarray(q_tau_values),
            np.asarray(q_sigma_values))


__all__ = ["FiniteStrainJ2Hencky"]
