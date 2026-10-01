"""Numba implementation of the finite-strain Hencky J2 material point map.

The compiled kernel deliberately has an array-only contract. Python retains
validation, exception translation, and immutable public response objects.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
    AVAILABLE = True
except ImportError:  # pragma: no cover
    AVAILABLE = False

    def njit(*args, **kwargs):
        del kwargs
        if args and callable(args[0]):
            return args[0]
        return lambda function: function

from .finite_strain_contracts import (
    FiniteStrainJ2State,
    FiniteStrainMaterialIntegrationError,
    FiniteStrainMaterialResponse,
    InvalidDeformationError,
)
from .finite_strain_j2 import FiniteStrainJ2Hencky, _as_batch_F


@njit(cache=True)
def _symmetrize(value):
    return 0.5*(value+value.T)


@njit(cache=True)
def _deviatoric_numba(value):
    result = value.copy()
    trace = value[0, 0]+value[1, 1]+value[2, 2]
    result[0, 0] -= trace/3.0
    result[1, 1] -= trace/3.0
    result[2, 2] -= trace/3.0
    return result


@njit(cache=True)
def _symmetric_log_numba(value):
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetrize(value))
    if np.any(eigenvalues <= 0.0) or not np.all(np.isfinite(eigenvalues)):
        return np.zeros((3, 3)), False
    diagonal = np.zeros((3, 3))
    for index in range(3):
        diagonal[index, index] = np.log(eigenvalues[index])
    return _symmetrize(eigenvectors@diagonal@eigenvectors.T), True


@njit(cache=True)
def _symmetric_exp_numba(value):
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetrize(value))
    if not np.all(np.isfinite(eigenvalues)):
        return np.zeros((3, 3)), False
    diagonal = np.zeros((3, 3))
    for index in range(3):
        diagonal[index, index] = np.exp(eigenvalues[index])
    return _symmetrize(eigenvectors@diagonal@eigenvectors.T), True


@njit(cache=True)
def _symmetric_log_frechet_numba(value, direction):
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetrize(value))
    if np.any(eigenvalues <= 0.0) or not np.all(np.isfinite(eigenvalues)):
        return np.zeros((3, 3)), False
    projected = eigenvectors.T@_symmetrize(direction)@eigenvectors
    divided = np.zeros((3, 3))
    for a in range(3):
        divided[a, a] = 1.0/eigenvalues[a]
        for b in range(a):
            left = eigenvalues[a]
            right = eigenvalues[b]
            gap = left-right
            pair_scale = max(abs(left), abs(right), np.finfo(np.float64).tiny)
            if abs(gap) <= 1.0e-8*pair_scale:
                mean = 0.5*(left+right)
                value_ab = 1.0/mean+gap*gap/(12.0*mean**3)
            else:
                value_ab = (np.log(left)-np.log(right))/gap
            divided[a, b] = value_ab
            divided[b, a] = value_ab
    return _symmetrize(eigenvectors@(divided*projected)@eigenvectors.T), True


@njit(cache=True)
def _yield_stress_numba(alpha, sigma_y0, hlin, saturation, rate):
    z = min(rate*alpha, 700.0)
    return sigma_y0+hlin*alpha+saturation*(-np.expm1(-z))


@njit(cache=True)
def _hardening_numba(alpha, hlin, saturation, rate):
    return hlin+saturation*rate*np.exp(-min(rate*alpha, 700.0))


@njit(cache=True)
def _hardening_root_numba(
        q_trial, eqp_n, shear, sigma_y0, hlin, saturation, rate,
        local_tolerance, local_max_iterations):
    lower = 0.0
    upper = q_trial/(3.0*shear)
    initial_yield = _yield_stress_numba(
        eqp_n, sigma_y0, hlin, saturation, rate)
    residual_scale = max(q_trial, initial_yield, 1.0)
    gamma = min(max(
        (q_trial-initial_yield)/(3.0*shear
         +_hardening_numba(eqp_n, hlin, saturation, rate)),
        lower), upper)
    residual = np.inf
    for iteration in range(1, local_max_iterations+1):
        alpha = eqp_n+gamma
        residual = (q_trial-3.0*shear*gamma
                    -_yield_stress_numba(
                        alpha, sigma_y0, hlin, saturation, rate))
        if abs(residual) <= local_tolerance*residual_scale:
            return gamma, iteration, True
        derivative = (-3.0*shear
                      -_hardening_numba(alpha, hlin, saturation, rate))
        candidate = gamma-residual/derivative
        if residual > 0.0:
            lower = gamma
        else:
            upper = gamma
        if (candidate <= lower or candidate >= upper
                or not np.isfinite(candidate)):
            candidate = 0.5*(lower+upper)
        gamma = candidate
    return gamma, local_max_iterations, False


@njit(cache=True)
def finite_strain_j2_numba_kernel(
        deformation_gradients, cp_inv_n, eqp_n,
        young_modulus, poisson_ratio, sigma_y0, hlin, saturation, rate,
        yield_tolerance, local_tolerance, local_max_iterations,
        minimum_jacobian, need_tangent):
    """Integrate a batch and return array-only response buffers."""
    count = deformation_gradients.shape[0]
    first_piola = np.zeros((count, 3, 3))
    kirchhoff = np.zeros((count, 3, 3))
    cauchy = np.zeros((count, 3, 3))
    cp_trial = np.zeros((count, 3, 3))
    eqp_trial = np.zeros(count)
    jacobian = np.zeros(count)
    energy = np.zeros(count)
    plastic_increment = np.zeros(count)
    yielded = np.zeros(count, dtype=np.bool_)
    local_iterations = np.zeros(count, dtype=np.int64)
    tangent = np.zeros((count, 3, 3, 3, 3))
    status = np.zeros(count, dtype=np.int64)
    shear = young_modulus/(2.0*(1.0+poisson_ratio))
    bulk = young_modulus/(3.0*(1.0-2.0*poisson_ratio))
    identity = np.eye(3)
    for point in range(count):
        F = deformation_gradients[point]
        J = np.linalg.det(F)
        jacobian[point] = J
        if not np.isfinite(J) or J <= minimum_jacobian:
            status[point] = 1
            continue
        cp_n = _symmetrize(cp_inv_n[point])
        be_trial = _symmetrize(F@cp_n@F.T)
        ee_trial, valid = _symmetric_log_numba(be_trial)
        if not valid:
            status[point] = 1
            continue
        ee_trial = 0.5*ee_trial
        s_trial = 2.0*shear*_deviatoric_numba(ee_trial)
        q_trial = np.sqrt(max(0.0, 1.5*np.sum(s_trial*s_trial)))
        pressure = bulk*(ee_trial[0, 0]+ee_trial[1, 1]+ee_trial[2, 2])
        eqp_value = eqp_n[point]
        f_trial = q_trial-_yield_stress_numba(
            eqp_value, sigma_y0, hlin, saturation, rate)
        yielded_value = f_trial > yield_tolerance*max(
            _yield_stress_numba(eqp_value, sigma_y0, hlin, saturation, rate),
            sigma_y0)
        gamma = 0.0
        iterations = 0
        if yielded_value:
            if q_trial <= 0.0:
                status[point] = 2
                continue
            gamma, iterations, converged = _hardening_root_numba(
                q_trial, eqp_value, shear, sigma_y0, hlin, saturation, rate,
                local_tolerance, local_max_iterations)
            if not converged:
                status[point] = 2
                continue
        alpha = eqp_value+gamma
        if gamma != 0.0:
            n = 1.5*s_trial/q_trial
            ee = ee_trial-gamma*n
            beta = 1.0-3.0*shear*gamma/q_trial
            s = beta*s_trial
            be, valid = _symmetric_exp_numba(2.0*ee)
            if not valid:
                status[point] = 3
                continue
            F_inv = np.linalg.inv(F)
            cp_value = _symmetrize(F_inv@be@F_inv.T)
        else:
            ee = ee_trial
            s = s_trial
            cp_value = cp_n.copy()
        tau = pressure*identity+s
        F_inv = np.linalg.inv(F)
        P = tau@F_inv.T
        sigma = tau/J
        cp_determinant = np.linalg.det(cp_value)
        if (not np.isfinite(cp_determinant) or cp_determinant <= 0.0
                or abs(cp_determinant-1.0) > 2.0e-8
                +2.0e-8*abs(cp_determinant)):
            status[point] = 3
            continue
        first_piola[point] = P
        kirchhoff[point] = tau
        cauchy[point] = sigma
        cp_trial[point] = cp_value
        eqp_trial[point] = alpha
        energy[point] = (shear*np.sum(
            _deviatoric_numba(ee)*_deviatoric_numba(ee))
            +0.5*bulk*(ee[0, 0]+ee[1, 1]+ee[2, 2])**2)
        plastic_increment[point] = gamma
        yielded[point] = yielded_value
        local_iterations[point] = iterations
        if need_tangent:
            beta = 1.0 if gamma == 0.0 else 1.0-3.0*shear*gamma/q_trial
            coefficient = (0.0 if gamma == 0.0 else
                           1.0/(3.0*shear
                                +_hardening_numba(
                                    alpha, hlin, saturation, rate))
                           -gamma/q_trial)
            n = np.zeros((3, 3))
            if gamma != 0.0:
                n = 1.5*s_trial/q_trial
            be_trial = F@cp_n@F.T
            for j in range(3):
                for B in range(3):
                    dF = np.zeros((3, 3))
                    dF[j, B] = 1.0
                    dbe = dF@cp_n@F.T+F@cp_n@dF.T
                    dee, valid = _symmetric_log_frechet_numba(be_trial, dbe)
                    dee = 0.5*dee
                    if not valid:
                        status[point] = 1
                        continue
                    dtau = (bulk*(dee[0, 0]+dee[1, 1]+dee[2, 2])*identity
                            +2.0*shear*beta*_deviatoric_numba(dee))
                    if gamma != 0.0:
                        dtau -= (4.0*shear*shear*coefficient
                                 *np.sum(n*dee)*n)
                    dP = dtau@F_inv.T-tau@F_inv.T@dF.T@F_inv.T
                    tangent[point, :, :, j, B] = dP
    return (first_piola, kirchhoff, cauchy, tangent, cp_trial, eqp_trial,
            jacobian, energy, plastic_increment, yielded, local_iterations,
            status)


class NumbaFiniteStrainJ2Hencky(FiniteStrainJ2Hencky):
    """Drop-in finite-strain J2 material backed by a Numba kernel."""

    backend_name = "numba-cpu"

    def __init__(self, *args, **kwargs):
        if not AVAILABLE:
            raise ImportError("the Numba backend requires the 'numba' package")
        super().__init__(*args, **kwargs)

    def integrate(self, deformation_gradients, state_n, *, need_tangent=True):
        F = _as_batch_F(deformation_gradients)
        self._validate_state(state_n, F.shape[0])
        output = finite_strain_j2_numba_kernel(
            np.ascontiguousarray(F), state_n.plastic_metric_inverse,
            state_n.equivalent_plastic_strain, self.young_modulus,
            self.poisson_ratio, self.initial_yield_stress,
            self.linear_hardening, self.saturation_increment,
            self.saturation_rate, self.yield_tolerance, self.local_tolerance,
            self.local_max_iterations, self.minimum_jacobian, bool(need_tangent))
        (first_piola, kirchhoff, cauchy, tangent, cp_trial, eqp_trial,
         jacobian, energy, plastic_increment, yielded, local_iterations,
         status) = output
        failed = np.flatnonzero(status)
        if failed.size:
            point = int(failed[0])
            if status[point] == 1:
                raise InvalidDeformationError(
                    f"material integration failed at point {point}")
            if status[point] == 2:
                raise FiniteStrainMaterialIntegrationError(
                    f"material integration failed at point {point}: "
                    "plastic multiplier did not converge")
            raise FiniteStrainMaterialIntegrationError(
                f"material integration failed at point {point}: "
                "plastic metric update is invalid")
        state_trial = FiniteStrainJ2State(cp_trial, eqp_trial)
        return FiniteStrainMaterialResponse(
            first_piola, kirchhoff, cauchy,
            tangent if need_tangent else None, state_trial, jacobian, energy,
            plastic_increment, yielded, local_iterations)


def warmup_numba_material(material: NumbaFiniteStrainJ2Hencky) -> None:
    """Compile both response signatures used by the assemblers."""
    state = material.initial_state(1)
    F = np.eye(3)[None]
    material.integrate(F, state, need_tangent=False)
    material.integrate(F, state, need_tangent=True)


__all__ = [
    "AVAILABLE",
    "NumbaFiniteStrainJ2Hencky",
    "finite_strain_j2_numba_kernel",
    "warmup_numba_material",
]
