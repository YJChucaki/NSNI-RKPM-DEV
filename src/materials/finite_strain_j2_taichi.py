"""Optional Taichi material-point backend for finite-strain J2 plasticity.

The kernel mirrors the array contract of the Numba backend.  The public
adapter keeps Python-side state validation and immutable response objects.
"""

import os

import numpy as np

from .finite_strain_contracts import (
    FiniteStrainJ2State,
    FiniteStrainMaterialIntegrationError,
    FiniteStrainMaterialResponse,
    InvalidDeformationError,
)
from .finite_strain_j2 import FiniteStrainJ2Hencky, _as_batch_F

try:
    import taichi as ti
except ImportError:  # pragma: no cover
    ti = None


AVAILABLE = ti is not None
_INITIALIZED_ARCH = None


if AVAILABLE:
    @ti.data_oriented
    class _TaichiJ2Kernel:
        def __init__(self, count, material):
            self.count = int(count)
            self.young_modulus = float(material.young_modulus)
            self.poisson_ratio = float(material.poisson_ratio)
            self.shear = self.young_modulus/(2.0*(1.0+self.poisson_ratio))
            self.bulk = self.young_modulus/(3.0*(1.0-2.0*self.poisson_ratio))
            self.sigma_y0 = float(material.initial_yield_stress)
            self.hlin = float(material.linear_hardening)
            self.saturation = float(material.saturation_increment)
            self.rate = float(material.saturation_rate)
            self.yield_tolerance = float(material.yield_tolerance)
            self.local_tolerance = float(material.local_tolerance)
            self.local_max_iterations = int(material.local_max_iterations)
            self.minimum_jacobian = float(material.minimum_jacobian)
            self.F = ti.field(ti.f64, shape=(count, 3, 3))
            self.cp_n = ti.field(ti.f64, shape=(count, 3, 3))
            self.eqp_n = ti.field(ti.f64, shape=count)
            self.first_piola = ti.field(ti.f64, shape=(count, 3, 3))
            self.kirchhoff = ti.field(ti.f64, shape=(count, 3, 3))
            self.cauchy = ti.field(ti.f64, shape=(count, 3, 3))
            self.tangent = ti.field(ti.f64, shape=(count, 3, 3, 3, 3))
            self.cp_trial = ti.field(ti.f64, shape=(count, 3, 3))
            self.eqp_trial = ti.field(ti.f64, shape=count)
            self.jacobian = ti.field(ti.f64, shape=count)
            self.energy = ti.field(ti.f64, shape=count)
            self.plastic_increment = ti.field(ti.f64, shape=count)
            self.yielded = ti.field(ti.i32, shape=count)
            self.local_iterations = ti.field(ti.i32, shape=count)
            self.status = ti.field(ti.i32, shape=count)

        @ti.func
        def _sym(self, A):
            return 0.5*(A+A.transpose())

        @ti.func
        def _dev(self, A):
            result = A
            trace = A.trace()/3.0
            for i in ti.static(range(3)):
                result[i, i] -= trace
            return result

        @ti.func
        def _log_spd(self, A):
            values, vectors = ti.sym_eig(self._sym(A))
            result = ti.Matrix.zero(ti.f64, 3, 3)
            valid = 1
            for i in ti.static(range(3)):
                if values[i] <= 0.0 or ti.abs(values[i]) > 1.0e300:
                    valid = 0
                for j in ti.static(range(3)):
                    result[i, j] = result[i, j] + vectors[i, 0] * ti.log(values[0]) * vectors[j, 0]
                    result[i, j] = result[i, j] + vectors[i, 1] * ti.log(values[1]) * vectors[j, 1]
                    result[i, j] = result[i, j] + vectors[i, 2] * ti.log(values[2]) * vectors[j, 2]
            return self._sym(result), valid

        @ti.func
        def _exp_sym(self, A):
            values, vectors = ti.sym_eig(self._sym(A))
            result = ti.Matrix.zero(ti.f64, 3, 3)
            valid = 1
            for i in ti.static(range(3)):
                if ti.abs(values[i]) > 1.0e300:
                    valid = 0
                for j in ti.static(range(3)):
                    result[i, j] = result[i, j] + vectors[i, 0] * ti.exp(values[0]) * vectors[j, 0]
                    result[i, j] = result[i, j] + vectors[i, 1] * ti.exp(values[1]) * vectors[j, 1]
                    result[i, j] = result[i, j] + vectors[i, 2] * ti.exp(values[2]) * vectors[j, 2]
            return self._sym(result), valid

        @ti.func
        def _log_frechet(self, A, H):
            values, vectors = ti.sym_eig(self._sym(A))
            projected = vectors.transpose()@self._sym(H)@vectors
            divided = ti.Matrix.zero(ti.f64, 3, 3)
            valid = 1
            for a in ti.static(range(3)):
                if values[a] <= 0.0 or ti.abs(values[a]) > 1.0e300:
                    valid = 0
                divided[a, a] = 1.0/values[a]
                for b in ti.static(range(3)):
                    if b < a:
                        gap = values[a]-values[b]
                        scale = ti.max(ti.max(ti.abs(values[a]), ti.abs(values[b])), 1.0e-300)
                        value = 0.0
                        if ti.abs(gap) <= 1.0e-8*scale:
                            mean = 0.5*(values[a]+values[b])
                            value = 1.0/mean+gap*gap/(12.0*mean*mean*mean)
                        else:
                            value = (ti.log(values[a])-ti.log(values[b]))/gap
                        divided[a, b] = value
                        divided[b, a] = value
            return self._sym(vectors@(divided*projected)@vectors.transpose()), valid

        @ti.func
        def _yield_stress(self, alpha):
            return (self.sigma_y0+self.hlin*alpha
                    +self.saturation*(1.0-ti.exp(-ti.min(self.rate*alpha, 700.0))))

        @ti.func
        def _hardening(self, alpha):
            return self.hlin+self.saturation*self.rate*ti.exp(
                -ti.min(self.rate*alpha, 700.0))

        @ti.func
        def _root(self, q_trial, eqp_n):
            lower = 0.0
            upper = q_trial/(3.0*self.shear)
            initial = self._yield_stress(eqp_n)
            scale = ti.max(ti.max(q_trial, initial), 1.0)
            gamma = ti.min(ti.max(
                (q_trial-initial)/(3.0*self.shear+self._hardening(eqp_n)),
                lower), upper)
            iterations = 0
            converged = 0
            for it in ti.static(range(30)):
                if it < self.local_max_iterations and converged == 0:
                    alpha = eqp_n+gamma
                    residual = q_trial-3.0*self.shear*gamma-self._yield_stress(alpha)
                    iterations = it+1
                    if ti.abs(residual) <= self.local_tolerance*scale:
                        converged = 1
                    else:
                        derivative = -3.0*self.shear-self._hardening(alpha)
                        candidate = gamma-residual/derivative
                        if residual > 0.0:
                            lower = gamma
                        else:
                            upper = gamma
                        if candidate <= lower or candidate >= upper or ti.abs(candidate) > 1.0e300:
                            candidate = 0.5*(lower+upper)
                        gamma = candidate
            return gamma, iterations, converged

        @ti.kernel
        def integrate(self, need_tangent: ti.i32):
            for point in range(self.count):
                I = ti.Matrix.identity(ti.f64, 3)
                F = ti.Matrix.zero(ti.f64, 3, 3)
                cp_n = ti.Matrix.zero(ti.f64, 3, 3)
                for i, j in ti.ndrange(3, 3):
                    F[i, j] = self.F[point, i, j]
                    cp_n[i, j] = self.cp_n[point, i, j]
                cp_n = self._sym(cp_n)
                J = F.determinant()
                self.jacobian[point] = J
                self.status[point] = 0
                if ti.abs(J) > 1.0e300 or J <= self.minimum_jacobian:
                    self.status[point] = 1
                    continue
                be_trial = self._sym(F@cp_n@F.transpose())
                ee_trial, valid = self._log_spd(be_trial)
                if valid == 0:
                    self.status[point] = 1
                    continue
                G = self.shear
                K = self.bulk
                s_trial = 2.0*G*self._dev(0.5*ee_trial)
                ee_trial = 0.5*ee_trial
                q_trial = ti.sqrt(ti.max(0.0, 1.5*(s_trial*s_trial).sum()))
                pressure = K*ee_trial.trace()
                eqp_old = self.eqp_n[point]
                f_trial = q_trial-self._yield_stress(eqp_old)
                yielded = f_trial > self.yield_tolerance*ti.max(
                    self._yield_stress(eqp_old), self.sigma_y0)
                gamma = 0.0
                iterations = 0
                if yielded:
                    if q_trial <= 0.0:
                        self.status[point] = 2
                        continue
                    gamma, iterations, converged = self._root(q_trial, eqp_old)
                    if converged == 0:
                        self.status[point] = 2
                        continue
                alpha = eqp_old+gamma
                ee = ee_trial
                s = s_trial
                cp_value = ti.Matrix.zero(ti.f64, 3, 3)
                for i, j in ti.ndrange(3, 3):
                    cp_value[i, j] = cp_n[i, j]
                if gamma != 0.0:
                    normal = 1.5*s_trial/q_trial
                    ee = ee_trial-gamma*normal
                    beta = 1.0-3.0*G*gamma/q_trial
                    s = beta*s_trial
                    be, valid = self._exp_sym(2.0*ee)
                    if valid == 0:
                        self.status[point] = 3
                        continue
                    F_inv = F.inverse()
                    cp_value = self._sym(F_inv@be@F_inv.transpose())
                tau = pressure*I+s
                F_inv = F.inverse()
                P = tau@F_inv.transpose()
                det_cp = cp_value.determinant()
                if det_cp <= 0.0 or ti.abs(det_cp-1.0) > 1.0e-5:
                    self.status[point] = 3
                    continue
                # Remove only the last-bit volume drift introduced by the
                # device eigensolver before handing state to the strict
                # Python state contract.
                cp_value = cp_value/(det_cp**(1.0/3.0))
                for i, j in ti.ndrange(3, 3):
                    self.first_piola[point, i, j] = P[i, j]
                    self.kirchhoff[point, i, j] = tau[i, j]
                    self.cauchy[point, i, j] = tau[i, j]/J
                    self.cp_trial[point, i, j] = cp_value[i, j]
                self.eqp_trial[point] = alpha
                self.energy[point] = G*(self._dev(ee)*self._dev(ee)).sum() + 0.5*K*ee.trace()*ee.trace()
                self.plastic_increment[point] = gamma
                self.yielded[point] = ti.cast(yielded, ti.i32)
                self.local_iterations[point] = iterations
                if need_tangent != 0:
                    beta = 1.0 if gamma == 0.0 else 1.0-3.0*G*gamma/q_trial
                    coefficient = (0.0 if gamma == 0.0 else
                        1.0/(3.0*G+self._hardening(alpha))-gamma/q_trial)
                    normal = ti.Matrix.zero(ti.f64, 3, 3)
                    if gamma != 0.0:
                        normal = 1.5*s_trial/q_trial
                    for j, B in ti.ndrange(3, 3):
                        dF = ti.Matrix.zero(ti.f64, 3, 3)
                        dF[j, B] = 1.0
                        dbe = dF@cp_n@F.transpose()+F@cp_n@dF.transpose()
                        dee, valid = self._log_frechet(be_trial, dbe)
                        dee = 0.5*dee
                        if valid == 0:
                            self.status[point] = 1
                            continue
                        dtau = K*dee.trace()*I+2.0*G*beta*self._dev(dee)
                        if gamma != 0.0:
                            dtau -= 4.0*G*G*coefficient*(normal*dee).sum()*normal
                        dP = dtau@F_inv.transpose()-tau@F_inv.transpose()@dF.transpose()@F_inv.transpose()
                        for i, A in ti.ndrange(3, 3):
                            self.tangent[point, i, A, j, B] = dP[i, A]


def _ensure_taichi(arch: str, threads: int | None):
    global _INITIALIZED_ARCH
    requested = str(arch).lower()
    if requested not in ("cpu", "cuda"):
        raise ValueError("Taichi arch must be 'cpu' or 'cuda'")
    if _INITIALIZED_ARCH is None:
        options = {
            "arch": ti.cpu if requested == "cpu" else ti.cuda,
            "default_fp": ti.f64,
            "offline_cache": True,
        }
        if requested == "cpu" and threads is not None:
            options["cpu_max_num_threads"] = int(threads)
        os.environ.setdefault("TI_OFFLINE_CACHE_FILE_PATH", "/tmp/nsni_taichi_cache")
        ti.init(**options)
        _INITIALIZED_ARCH = requested
    elif _INITIALIZED_ARCH != requested:
        raise RuntimeError(
            f"Taichi is already initialized for {_INITIALIZED_ARCH}; "
            f"requested {requested}")


class TaichiFiniteStrainJ2Hencky(FiniteStrainJ2Hencky):
    """Taichi CPU/CUDA material point backend."""

    backend_name = "taichi"

    def __init__(self, *args, arch="cpu", threads=None, **kwargs):
        if not AVAILABLE:
            raise ImportError("the Taichi backend requires the 'taichi' package")
        super().__init__(*args, **kwargs)
        if self.local_max_iterations > 30:
            raise ValueError("Taichi backend supports at most 30 local iterations")
        self.arch = str(arch).lower()
        self.threads = threads
        self._kernels = {}

    def integrate(self, deformation_gradients, state_n, *, need_tangent=True):
        F = _as_batch_F(deformation_gradients)
        self._validate_state(state_n, F.shape[0])
        _ensure_taichi(self.arch, self.threads)
        count = F.shape[0]
        kernel = self._kernels.get(count)
        if kernel is None:
            kernel = _TaichiJ2Kernel(count, self)
            self._kernels[count] = kernel
        kernel.F.from_numpy(np.ascontiguousarray(F))
        kernel.cp_n.from_numpy(np.ascontiguousarray(state_n.plastic_metric_inverse))
        kernel.eqp_n.from_numpy(np.ascontiguousarray(state_n.equivalent_plastic_strain))
        kernel.integrate(bool(need_tangent))
        status = kernel.status.to_numpy()
        failed = np.flatnonzero(status)
        if failed.size:
            point = int(failed[0])
            if status[point] == 1:
                raise InvalidDeformationError(
                    f"material integration failed at point {point}")
            raise FiniteStrainMaterialIntegrationError(
                f"material integration failed at point {point}")
        tangent = kernel.tangent.to_numpy() if need_tangent else None
        state_trial = FiniteStrainJ2State(
            kernel.cp_trial.to_numpy(), kernel.eqp_trial.to_numpy())
        return FiniteStrainMaterialResponse(
            kernel.first_piola.to_numpy(), kernel.kirchhoff.to_numpy(),
            kernel.cauchy.to_numpy(), tangent, state_trial,
            kernel.jacobian.to_numpy(), kernel.energy.to_numpy(),
            kernel.plastic_increment.to_numpy(),
            kernel.yielded.to_numpy().astype(bool),
            kernel.local_iterations.to_numpy())


__all__ = ["AVAILABLE", "TaichiFiniteStrainJ2Hencky"]
