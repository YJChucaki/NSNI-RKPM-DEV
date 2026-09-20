r"""Taichi backend for three-dimensional updated-Lagrangian assembly.

The spatial integration point calculation (deformation gradient, Neo-Hookean
response, consistent tangent and 3-by-3 BSR scatter) is executed in Taichi.
Both the punch material and the decoupled Neo-Hookean law used by the
finite-torsion benchmark are supported.  The analytic NSRKPM/NSRKPMDEV
stabilization tangent is compiled for both materials.

The compiled kernels implement the same cell operators as the Python reference:

``f_int,I = V_I J_I (A_I:sigma_I)``
``          + gamma V_I J_I M_I,ab (A_stab,I,a:sigma_stab,I,b)``,

``K_I = partial(f_int,I)/partial(d_I)``.  Here ``A`` is built from spatial
RKPM gradients and ``A_stab`` is the full or deviatoric derivative of that test
operator.  The detailed tangent identities are documented in the reference
implementation next to ``_point_directional_tangent``.
"""

import os
import numpy as np

from materials.updated_lagrangian import (
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianPunchNeoHookean,
)

try:
    import taichi as ti
except ImportError:  # pragma: no cover
    ti = None

AVAILABLE = ti is not None
_INITIALIZED_ARCH = None
MATERIAL_DECOUPLED_NEO_HOOKEAN = 0
MATERIAL_PUNCH_NEO_HOOKEAN = 1

if AVAILABLE:
    @ti.data_oriented
    class TaichiUpdatedLagrangianBackend:
        @ti.func
        def _contract(self, a, b):
            value = 0.0
            for i, j in ti.ndrange(3, 3):
                value += a[i, j] * b[i, j]
            return value

        @ti.func
        def _trace(self, value):
            return value[0, 0] + value[1, 1] + value[2, 2]

        @ti.func
        def _sym(self, value):
            return 0.5 * (value + value.transpose())

        @ti.func
        def _total_tangent_action(self, Cinv, g, dE):
            contraction = self._contract(Cinv, dE)
            return (self.lam * contraction * Cinv
                    - 2.0 * g * (Cinv @ dE @ Cinv))

        @ti.func
        def _iso_tangent_action(self, Cinv, I1, dE):
            return self.mu * (
                -(2.0 / 3.0) * self._trace(dE) * Cinv
                +(2.0 * I1 / 3.0) * (Cinv @ dE @ Cinv))

        @ti.func
        def _tangent_variation_action(
                self, Cinv, I1, g, channel, dE_var, dE):
            """Return ``delta(D_channel):dE`` along ``dE_var``."""
            aya = Cinv @ dE_var @ Cinv
            axa = Cinv @ dE @ Cinv
            cross = aya @ dE @ Cinv + Cinv @ dE @ aya
            result = ti.Matrix.zero(ti.f64, 3, 3)
            if channel == 1:
                q_increment = self._contract(Cinv, dE)
                q_variation = self._contract(Cinv, dE_var)
                pair = self._contract(aya, dE)
                result = (
                    -2.0 * self.lam * pair * Cinv
                    -2.0 * self.lam * q_increment * aya
                    -2.0 * self.lam * q_variation * axa
                    +4.0 * g * cross)
            else:
                result = self.mu * (
                    (4.0 / 3.0) * self._trace(dE) * aya
                    +(4.0 / 3.0) * self._trace(dE_var) * axa
                    -(4.0 * I1 / 3.0) * cross)
            return result

        @ti.func
        def _decoupled_iso_tangent_action(self, Cinv, I1, Jm23, dE):
            contraction = self._contract(Cinv, dE)
            inverse_increment_inverse = Cinv @ dE @ Cinv
            identity = ti.Matrix.identity(ti.f64, 3)
            return self.mu * Jm23 * (
                -(2.0 / 3.0) * contraction
                * (identity - I1 * Cinv / 3.0)
                -(2.0 / 3.0) * self._trace(dE) * Cinv
                +(2.0 * I1 / 3.0) * inverse_increment_inverse)

        @ti.func
        def _decoupled_vol_tangent_action(self, Cinv, J2, dE):
            contraction = self._contract(Cinv, dE)
            return self.kappa * (
                J2 * contraction * Cinv
                -(J2 - 1.0) * (Cinv @ dE @ Cinv))

        @ti.func
        def _decoupled_tangent_action(
                self, Cinv, I1, Jm23, J2, channel, dE):
            result = self._decoupled_iso_tangent_action(
                Cinv, I1, Jm23, dE)
            if channel == 1:
                result += self._decoupled_vol_tangent_action(Cinv, J2, dE)
            return result

        @ti.func
        def _decoupled_tangent_variation_action(
                self, Cinv, I1, Jm23, J2, channel, dE_var, dE):
            """Return the analytic decoupled ``delta(D):dE`` action."""
            identity = ti.Matrix.identity(ti.f64, 3)
            q_var = self._contract(Cinv, dE_var)
            q_inc = self._contract(Cinv, dE)
            trace_var = self._trace(dE_var)
            trace_inc = self._trace(dE)
            inverse_var_inverse = Cinv @ dE_var @ Cinv
            delta_Cinv = -2.0 * inverse_var_inverse
            inverse_inc_inverse = Cinv @ dE @ Cinv
            delta_q_inc = self._contract(delta_Cinv, dE)
            projector = identity - I1 * Cinv / 3.0
            delta_projector = (
                -(2.0 / 3.0) * trace_var * Cinv
                -(I1 / 3.0) * delta_Cinv)
            delta_inverse_inc_inverse = (
                delta_Cinv @ dE @ Cinv
                + Cinv @ dE @ delta_Cinv)
            iso_bracket = (
                -(2.0 / 3.0) * q_inc * projector
                -(2.0 / 3.0) * trace_inc * Cinv
                +(2.0 * I1 / 3.0) * inverse_inc_inverse)
            delta_iso_bracket = (
                -(2.0 / 3.0) * (
                    delta_q_inc * projector + q_inc * delta_projector)
                -(2.0 / 3.0) * trace_inc * delta_Cinv
                +(4.0 / 3.0) * trace_var * inverse_inc_inverse
                +(2.0 * I1 / 3.0) * delta_inverse_inc_inverse)
            result = self.mu * Jm23 * (
                delta_iso_bracket -(2.0 / 3.0) * q_var * iso_bracket)
            if channel == 1:
                delta_J2 = 2.0 * J2 * q_var
                result += self.kappa * (
                    delta_J2 * q_inc * Cinv
                    + J2 * delta_q_inc * Cinv
                    + J2 * q_inc * delta_Cinv
                    - delta_J2 * inverse_inc_inverse
                    - (J2 - 1.0) * delta_inverse_inc_inverse)
            return result

        @ti.func
        def _stack_matrix(self, stack, block):
            """Extract one 3-by-3 block from a direction-stacked matrix."""
            result = ti.Matrix.zero(ti.f64, 3, 3)
            for row, column in ti.ndrange(3, 3):
                result[row, column] = stack[3 * block + row, column]
            return result

        def __init__(self, arch, assembler):
            global _INITIALIZED_ARCH
            if arch not in ("cpu", "cuda"):
                raise ValueError("Taichi arch must be 'cpu' or 'cuda'")
            # Taichi reinitialization finalizes the previous program. Keep one
            # process-wide runtime so multiple assemblers can coexist.
            if _INITIALIZED_ARCH is None:
                runtime = ti.lang.impl.get_runtime()
                if runtime.prog is not None:
                    initialized_arch = (
                        "cpu" if runtime.prog.config().arch == ti.cpu
                        else "cuda")
                    if initialized_arch != arch:
                        raise RuntimeError(
                            "Taichi is already initialized for "
                            f"{initialized_arch}; requested {arch}")
                    _INITIALIZED_ARCH = initialized_arch
                else:
                    os.environ.setdefault(
                        "TI_OFFLINE_CACHE_FILE_PATH", "/tmp/nsni_taichi_cache")
                    init_options = {
                        "arch": ti.cpu if arch == "cpu" else ti.cuda,
                        "default_fp": ti.f64,
                        "offline_cache": True,
                    }
                    if arch == "cpu":
                        # Taichi fixes its CPU worker pool at runtime startup.
                        # The first CPU backend therefore determines its size.
                        init_options["cpu_max_num_threads"] = int(
                            assembler.assembly_threads)
                    ti.init(**init_options)
                    _INITIALIZED_ARCH = arch
            elif _INITIALIZED_ARCH != arch:
                raise RuntimeError(
                    "Taichi is already initialized for "
                    f"{_INITIALIZED_ARCH}; create all backends with the same arch")
            self.assembler = assembler
            self.n = assembler.num_nodes
            self.m = assembler.maximum_support
            self.support_entry_count = int(assembler.support_offsets[-1])
            self.u = ti.field(ti.f64, shape=(self.n, 3))
            self.support_offsets = ti.field(ti.i64, shape=self.n+1)
            self.supports = ti.field(ti.i32, shape=self.support_entry_count)
            self.grad = ti.field(
                ti.f64, shape=(self.support_entry_count, 3))
            self.hess = ti.field(
                ti.f64, shape=(self.support_entry_count, 3, 3))
            self.vol = ti.field(ti.f64, shape=self.n)
            self.moment = ti.field(ti.f64, shape=(self.n, 3, 3))
            self.force = ti.field(ti.f64, shape=assembler.num_dofs)
            self.jac = ti.field(ti.f64, shape=self.n)
            self.energy = ti.field(ti.f64, shape=self.n)
            self.block_offsets = ti.field(ti.i64, shape=self.n + 1)
            self.block_positions = ti.field(
                ti.i32, shape=assembler.local_block_positions.size)
            self.spatial_grad = ti.field(
                ti.f64, shape=(self.support_entry_count, 3))
            self.tangent_data = ti.field(ti.f64, shape=(assembler.block_indices.size, 3, 3))
            self.mu = float(assembler.material.shear_modulus)
            self.kappa = float(assembler.material.bulk_modulus)
            self.lam = float(getattr(assembler.material, "lame_lambda", 0.0))
            if isinstance(
                    assembler.material, UpdatedLagrangianPunchNeoHookean):
                self.material_kind = MATERIAL_PUNCH_NEO_HOOKEAN
            elif isinstance(
                    assembler.material, UpdatedLagrangianNeoHookean):
                self.material_kind = MATERIAL_DECOUPLED_NEO_HOOKEAN
            else:  # The public assembler validates this before construction.
                raise TypeError("unsupported material for Taichi backend")
            self._load_geometry(assembler)

        def _load_geometry(self, a):
            self.support_offsets.from_numpy(np.asarray(
                a.support_offsets, dtype=np.int64))
            self.supports.from_numpy(np.asarray(a.flat_supports, dtype=np.int32))
            self.grad.from_numpy(np.asarray(a.flat_gradients, dtype=np.float64))
            self.hess.from_numpy(np.asarray(a.flat_hessians, dtype=np.float64))
            self.vol.from_numpy(np.asarray(a.integration_volume, dtype=np.float64))
            self.moment.from_numpy(np.asarray(a.centered_second_moment, dtype=np.float64))
            self.block_offsets.from_numpy(np.asarray(
                a.local_block_offsets, dtype=np.int64))
            self.block_positions.from_numpy(np.asarray(
                a.local_block_positions, dtype=np.int32))

        @ti.kernel
        def _assemble_standard(self, material_kind: ti.i32):
            for ip in range(self.n):
                support_start = ti.cast(self.support_offsets[ip], ti.i32)
                size = ti.cast(
                    self.support_offsets[ip+1]-self.support_offsets[ip], ti.i32)
                F = ti.Matrix.identity(ti.f64, 3)
                for p in range(self.m):
                    if p < size:
                        entry = support_start+p
                        node = self.supports[entry]
                        for r, c in ti.ndrange(3, 3):
                            F[r, c] += self.u[node, r] * self.grad[entry, c]
                J = F.determinant()
                self.jac[ip] = J
                if J > 0.0:
                    C = F.transpose() @ F
                    Cinv = C.inverse()
                    I1 = C[0, 0] + C[1, 1] + C[2, 2]
                    mu = self.mu
                    I = ti.Matrix.identity(ti.f64, 3)
                    S = ti.Matrix.zero(ti.f64, 3, 3)
                    energy = 0.0
                    if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                        lnJ = ti.log(J)
                        g = self.lam * lnJ - mu
                        S = mu * I + g * Cinv
                        energy = (0.5 * self.lam * lnJ * lnJ - mu * lnJ
                                  + 0.5 * mu * (I1 - 3.0))
                    else:
                        Jm23 = J ** (-2.0 / 3.0)
                        Siso = mu * Jm23 * (I - I1 * Cinv / 3.0)
                        Svol = 0.5 * self.kappa * (J * J - 1.0) * Cinv
                        S = Siso + Svol
                        energy = (0.5 * mu * (Jm23 * I1 - 3.0)
                                  + 0.5 * self.kappa
                                  * (0.5 * (J * J - 1.0) - ti.log(J)))
                    sigma = F @ S @ F.transpose() / J
                    self.energy[ip] = self.vol[ip] * energy
                    Finv = F.inverse()
                    for p in range(self.m):
                        if p < size:
                            entry = support_start+p
                            node = self.supports[entry]
                            for component in ti.static(range(3)):
                                value = 0.0
                                for a, b in ti.ndrange(3, 3):
                                    value += (self.grad[entry, b]
                                              * Finv[b, a] * sigma[component, a])
                                ti.atomic_add(
                                    self.force[node * 3 + component],
                                    self.vol[ip] * J * value)
                else:
                    self.energy[ip] = 0.0

        @ti.kernel
        def _assemble_standard_with_tangent(self, material_kind: ti.i32):
            for ip in range(self.n):
                support_start = ti.cast(self.support_offsets[ip], ti.i32)
                size = ti.cast(
                    self.support_offsets[ip+1]-self.support_offsets[ip], ti.i32)
                F = ti.Matrix.identity(ti.f64, 3)
                for p in range(self.m):
                    if p < size:
                        entry = support_start+p
                        node = self.supports[entry]
                        for r, c in ti.ndrange(3, 3):
                            F[r, c] += self.u[node, r] * self.grad[entry, c]
                J = F.determinant()
                self.jac[ip] = J
                if J <= 0.0:
                    self.energy[ip] = 0.0
                    continue
                C = F.transpose() @ F
                Cinv = C.inverse()
                I = ti.Matrix.identity(ti.f64, 3)
                I1 = C[0, 0] + C[1, 1] + C[2, 2]
                S = ti.Matrix.zero(ti.f64, 3, 3)
                energy = 0.0
                if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                    lnJ = ti.log(J)
                    g = self.lam * lnJ - self.mu
                    S = self.mu * I + g * Cinv
                    energy = (0.5 * self.lam * lnJ * lnJ
                              - self.mu * lnJ
                              + 0.5 * self.mu * (I1 - 3.0))
                else:
                    Jm23 = J ** (-2.0 / 3.0)
                    Siso = self.mu * Jm23 * (I - I1 * Cinv / 3.0)
                    Svol = 0.5 * self.kappa * (J * J - 1.0) * Cinv
                    S = Siso + Svol
                    energy = (0.5 * self.mu * (Jm23 * I1 - 3.0)
                              + 0.5 * self.kappa
                              * (0.5 * (J * J - 1.0) - ti.log(J)))
                sigma = F @ S @ F.transpose() / J
                Finv = F.inverse()
                self.energy[ip] = self.vol[ip] * energy

                for p in range(self.m):
                    if p < size:
                        entry = support_start+p
                        node = self.supports[entry]
                        gp = ti.Vector.zero(ti.f64, 3)
                        for q in ti.static(range(3)):
                            for c in ti.static(range(3)):
                                gp[c] += self.grad[entry, q] * Finv[q, c]
                        for c in ti.static(range(3)):
                            self.spatial_grad[entry, c] = gp[c]
                        for component in ti.static(range(3)):
                            value = 0.0
                            for a, b in ti.ndrange(3, 3):
                                if a == component:
                                    value += gp[b] * sigma[a, b]
                            ti.atomic_add(
                                self.force[node * 3 + component],
                                self.vol[ip] * J * value)

                for col_particle in range(self.m):
                    if col_particle >= size:
                        continue
                    for col_component in range(3):
                        dF = ti.Matrix.zero(ti.f64, 3, 3)
                        for c in range(3):
                            dF[col_component, c] = self.grad[
                                support_start+col_particle, c]
                        L = dF @ Finv
                        trL = L[0, 0] + L[1, 1] + L[2, 2]
                        dE = (F.transpose() @ dF + dF.transpose() @ F) * 0.5
                        contraction = 0.0
                        for a, b in ti.ndrange(3, 3):
                            contraction += Cinv[a, b] * dE[a, b]
                        inverse_increment_inverse = Cinv @ dE @ Cinv
                        dS = ti.Matrix.zero(ti.f64, 3, 3)
                        if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                            g = self.lam * ti.log(J) - self.mu
                            dS = (self.lam * contraction * Cinv
                                  - 2.0 * g * inverse_increment_inverse)
                        else:
                            Jm23 = J ** (-2.0 / 3.0)
                            trace_dE = dE[0, 0] + dE[1, 1] + dE[2, 2]
                            dSiso = self.mu * Jm23 * (
                                -2.0 * contraction * (I - I1 * Cinv / 3.0) / 3.0
                                -2.0 * trace_dE * Cinv / 3.0
                                +2.0 * I1 * inverse_increment_inverse / 3.0)
                            dSvol = self.kappa * (
                                J * J * contraction * Cinv
                                -(J * J - 1.0) * inverse_increment_inverse)
                            dS = dSiso + dSvol
                        dsigma = (-trL * sigma + L @ sigma + sigma @ L.transpose()
                                  + F @ dS @ F.transpose() / J)
                        for row_particle in range(self.m):
                            if row_particle >= size:
                                continue
                            gp = ti.Vector([
                                self.spatial_grad[
                                    support_start+row_particle, component]
                                for component in ti.static(range(3))])
                            dpos = self.block_positions[
                                ti.cast(self.block_offsets[ip], ti.i32)
                                + row_particle * size + col_particle]
                            for row_component in range(3):
                                q0 = 0.0
                                dA_sigma = 0.0
                                A_dsigma = 0.0
                                for b in ti.static(range(3)):
                                    q0 += gp[b] * sigma[row_component, b]
                                for k, b in ti.ndrange(3, 3):
                                    dA_sigma += (-gp[k] * L[k, b]) * sigma[row_component, b]
                                for b in ti.static(range(3)):
                                    A_dsigma += gp[b] * dsigma[row_component, b]
                                value = self.vol[ip] * J * (
                                    trL * q0 + dA_sigma + A_dsigma)
                                ti.atomic_add(
                                    self.tangent_data[dpos, row_component, col_component],
                                    value)

        @ti.kernel
        def _assemble_stabilized(
                self, channel: ti.i32, gamma: ti.f64,
                material_kind: ti.i32):
            """Assemble residual including the NSRKPM stabilization channel."""
            for ip in range(self.n):
                support_start = ti.cast(self.support_offsets[ip], ti.i32)
                size = ti.cast(
                    self.support_offsets[ip+1]-self.support_offsets[ip], ti.i32)
                F = ti.Matrix.identity(ti.f64, 3)
                for p in range(self.m):
                    if p < size:
                        entry = support_start+p
                        node = self.supports[entry]
                        for r, c in ti.ndrange(3, 3):
                            F[r, c] += self.u[node, r] * self.grad[entry, c]
                J = F.determinant()
                self.jac[ip] = J
                if J <= 0.0:
                    self.energy[ip] = 0.0
                else:
                    C = F.transpose() @ F
                    Cinv = C.inverse()
                    I1 = C[0, 0] + C[1, 1] + C[2, 2]
                    I = ti.Matrix.identity(ti.f64, 3)
                    S = ti.Matrix.zero(ti.f64, 3, 3)
                    Siso = ti.Matrix.zero(ti.f64, 3, 3)
                    energy = 0.0
                    if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                        lnJ = ti.log(J)
                        g = self.lam * lnJ - self.mu
                        S = self.mu * I + g * Cinv
                        Siso = self.mu * (I - I1 * Cinv / 3.0)
                        energy = (0.5 * self.lam * lnJ * lnJ
                                  - self.mu * lnJ
                                  + 0.5 * self.mu * (I1 - 3.0))
                    else:
                        Jm23 = J ** (-2.0 / 3.0)
                        Siso = self.mu * Jm23 * (I - I1 * Cinv / 3.0)
                        Svol = 0.5 * self.kappa * (J * J - 1.0) * Cinv
                        S = Siso + Svol
                        energy = (0.5 * self.mu * (Jm23 * I1 - 3.0)
                                  + 0.5 * self.kappa
                                  * (0.5 * (J * J - 1.0) - ti.log(J)))
                    sigma = F @ S @ F.transpose() / J
                    sigma_iso = F @ Siso @ F.transpose() / J
                    self.energy[ip] = self.vol[ip] * energy

                    dF0 = ti.Matrix.zero(ti.f64, 3, 3)
                    dF1 = ti.Matrix.zero(ti.f64, 3, 3)
                    dF2 = ti.Matrix.zero(ti.f64, 3, 3)
                    for p in range(self.m):
                        if p < size:
                            entry = support_start+p
                            node = self.supports[entry]
                            for r, c in ti.ndrange(3, 3):
                                value = self.u[node, r]
                                dF0[r, c] += value * self.hess[entry, c, 0]
                                dF1[r, c] += value * self.hess[entry, c, 1]
                                dF2[r, c] += value * self.hess[entry, c, 2]

                    # sigma_,a = -alpha_a sigma + Q_a/J
                    grad_sigma0 = ti.Matrix.zero(ti.f64, 3, 3)
                    grad_sigma1 = ti.Matrix.zero(ti.f64, 3, 3)
                    grad_sigma2 = ti.Matrix.zero(ti.f64, 3, 3)
                    for a in ti.static(range(3)):
                        gFa = dF0 if a == 0 else (dF1 if a == 1 else dF2)
                        e = (F.transpose() @ gFa + gFa.transpose() @ F) * 0.5
                        tr_e = e[0, 0] + e[1, 1] + e[2, 2]
                        contraction = 0.0
                        for r, c in ti.ndrange(3, 3):
                            contraction += Cinv[r, c] * e[r, c]
                        inv_e = Cinv @ e @ Cinv
                        dS = ti.Matrix.zero(ti.f64, 3, 3)
                        Sstab = S
                        sigstab = sigma
                        if (channel == 1
                                and material_kind == MATERIAL_PUNCH_NEO_HOOKEAN):
                            g = self.lam * ti.log(J) - self.mu
                            dS = self.lam * contraction * Cinv - 2.0 * g * inv_e
                            Sstab = S
                            sigstab = sigma
                        elif channel == 1:
                            Jm23 = J ** (-2.0 / 3.0)
                            dSiso = self.mu * Jm23 * (
                                -2.0 * contraction * (I - I1 * Cinv / 3.0) / 3.0
                                -2.0 * tr_e * Cinv / 3.0
                                +2.0 * I1 * inv_e / 3.0)
                            dSvol = self.kappa * (
                                J * J * contraction * Cinv
                                -(J * J - 1.0) * inv_e)
                            dS = dSiso + dSvol
                            Sstab = S
                            sigstab = sigma
                        elif material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                            dS = self.mu * (-2.0 * tr_e * Cinv / 3.0 + 2.0 * I1 * inv_e / 3.0)
                            Sstab = Siso
                            sigstab = sigma_iso
                        else:
                            Jm23 = J ** (-2.0 / 3.0)
                            dS = self.mu * Jm23 * (
                                -2.0 * contraction * (I - I1 * Cinv / 3.0) / 3.0
                                -2.0 * tr_e * Cinv / 3.0
                                +2.0 * I1 * inv_e / 3.0)
                            Sstab = Siso
                            sigstab = sigma_iso
                        alpha = 0.0
                        Finv = F.inverse()
                        for r, c in ti.ndrange(3, 3):
                            alpha += Finv[r, c] * gFa[c, r]
                        Q = (
                            gFa @ Sstab @ F.transpose()
                            + F @ dS @ F.transpose()
                            + F @ Sstab @ gFa.transpose())
                        gs = -alpha * sigstab + Q / J
                        if a == 0:
                            grad_sigma0 = gs
                        elif a == 1:
                            grad_sigma1 = gs
                        else:
                            grad_sigma2 = gs

                    Finv = F.inverse()
                    for p in range(self.m):
                        if p < size:
                            entry = support_start+p
                            node = self.supports[entry]
                            gp = ti.Vector.zero(ti.f64, 3)
                            for q, c in ti.ndrange(3, 3):
                                gp[c] += self.grad[entry, q] * Finv[q, c]
                            for c in ti.static(range(3)):
                                self.spatial_grad[entry, c] = gp[c]
                            hs0 = (
                                Finv.transpose() @ ti.Vector([
                                    self.hess[entry, q, 0]
                                    for q in ti.static(range(3))])
                                - Finv.transpose() @ dF0.transpose() @ gp)
                            hs1 = (
                                Finv.transpose() @ ti.Vector([
                                    self.hess[entry, q, 1]
                                    for q in ti.static(range(3))])
                                - Finv.transpose() @ dF1.transpose() @ gp)
                            hs2 = (
                                Finv.transpose() @ ti.Vector([
                                    self.hess[entry, q, 2]
                                    for q in ti.static(range(3))])
                                - Finv.transpose() @ dF2.transpose() @ gp)
                            for component in ti.static(range(3)):
                                value = 0.0
                                for a, b in ti.ndrange(3, 3):
                                    hsa = hs0 if a == 0 else (hs1 if a == 1 else hs2)
                                    gsb = (
                                        grad_sigma0 if b == 0 else
                                        (grad_sigma1 if b == 1 else grad_sigma2))
                                    contraction_A_sigma = 0.0
                                    for j in ti.static(range(3)):
                                        contraction_A_sigma += hsa[j] * gsb[component, j]
                                    if channel == 2:
                                        contraction_A_sigma -= hsa[component] * (
                                            gsb[0, 0] + gsb[1, 1] + gsb[2, 2]) / 3.0
                                    value += self.moment[ip, a, b] * contraction_A_sigma
                                # Standard term plus stabilization term.
                                Astd = ti.Matrix.zero(ti.f64, 3, 3)
                                for b in ti.static(range(3)):
                                    Astd[component, b] = gp[b]
                                standard = self.vol[ip] * J * self._contract(Astd, sigma)
                                ti.atomic_add(
                                    self.force[node * 3 + component],
                                    standard + gamma * self.vol[ip] * J * value)

        @ti.kernel
        def _assemble_stabilized_tangent_compact(
                self, channel: ti.i32, gamma: ti.f64,
                material_kind: ti.i32):
            """Analytic stabilized tangent with compact direction loops."""
            for ip in range(self.n):
                support_start = ti.cast(self.support_offsets[ip], ti.i32)
                size = ti.cast(
                    self.support_offsets[ip+1]-self.support_offsets[ip], ti.i32)
                F = ti.Matrix.identity(ti.f64, 3)
                gradF = ti.Matrix.zero(ti.f64, 9, 3)
                for particle in range(self.m):
                    if particle < size:
                        entry = support_start+particle
                        node = self.supports[entry]
                        for row, column in ti.ndrange(3, 3):
                            value = self.u[node, row]
                            F[row, column] += (
                                value * self.grad[entry, column])
                            for direction in range(3):
                                gradF[3 * direction + row, column] += (
                                    value * self.hess[
                                        entry, column, direction])
                J = F.determinant()
                if J <= 0.0:
                    continue

                C = F.transpose() @ F
                Cinv = C.inverse()
                Finv = F.inverse()
                identity = ti.Matrix.identity(ti.f64, 3)
                I1 = self._trace(C)
                g = 0.0
                Jm23 = J ** (-2.0 / 3.0)
                J2 = J * J
                S = ti.Matrix.zero(ti.f64, 3, 3)
                Siso = ti.Matrix.zero(ti.f64, 3, 3)
                if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                    g = self.lam * ti.log(J) - self.mu
                    S = self.mu * identity + g * Cinv
                    Siso = self.mu * (identity - I1 * Cinv / 3.0)
                else:
                    Siso = self.mu * Jm23 * (
                        identity - I1 * Cinv / 3.0)
                    Svol = 0.5 * self.kappa * (J2 - 1.0) * Cinv
                    S = Siso + Svol
                sigma = F @ S @ F.transpose() / J
                sigma_iso = F @ Siso @ F.transpose() / J
                Sstab = S if channel == 1 else Siso
                sigma_stab = sigma if channel == 1 else sigma_iso

                gradE = ti.Matrix.zero(ti.f64, 9, 3)
                gradS = ti.Matrix.zero(ti.f64, 9, 3)
                Q = ti.Matrix.zero(ti.f64, 9, 3)
                grad_sigma = ti.Matrix.zero(ti.f64, 9, 3)
                alpha = ti.Vector.zero(ti.f64, 3)
                for direction in range(3):
                    gradF_a = self._stack_matrix(gradF, direction)
                    gradE_a = self._sym(F.transpose() @ gradF_a)
                    gradS_a = ti.Matrix.zero(ti.f64, 3, 3)
                    if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                        gradS_a = self._total_tangent_action(
                            Cinv, g, gradE_a)
                        if channel == 2:
                            gradS_a = self._iso_tangent_action(
                                Cinv, I1, gradE_a)
                    else:
                        gradS_a = self._decoupled_tangent_action(
                            Cinv, I1, Jm23, J2, channel, gradE_a)
                    alpha_a = self._trace(Finv @ gradF_a)
                    Q_a = (
                        gradF_a @ Sstab @ F.transpose()
                        + F @ gradS_a @ F.transpose()
                        + F @ Sstab @ gradF_a.transpose())
                    grad_sigma_a = -alpha_a * sigma_stab + Q_a / J
                    alpha[direction] = alpha_a
                    for row, column in ti.ndrange(3, 3):
                        index = 3 * direction + row
                        gradE[index, column] = gradE_a[row, column]
                        gradS[index, column] = gradS_a[row, column]
                        Q[index, column] = Q_a[row, column]
                        grad_sigma[index, column] = grad_sigma_a[row, column]

                for col_particle in range(self.m):
                    if col_particle >= size:
                        continue
                    for col_component in range(3):
                        dF = ti.Matrix.zero(ti.f64, 3, 3)
                        grad_dF = ti.Matrix.zero(ti.f64, 9, 3)
                        col_entry = support_start+col_particle
                        for column in range(3):
                            dF[col_component, column] = self.grad[
                                col_entry, column]
                            for direction in range(3):
                                grad_dF[
                                    3 * direction + col_component, column
                                ] = self.hess[
                                    col_entry, column, direction]

                        L = dF @ Finv
                        trL = self._trace(L)
                        dE = self._sym(F.transpose() @ dF)
                        dS = ti.Matrix.zero(ti.f64, 3, 3)
                        if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                            dS = self._total_tangent_action(Cinv, g, dE)
                        else:
                            dS = self._decoupled_tangent_action(
                                Cinv, I1, Jm23, J2, 1, dE)
                        dsigma = (
                            -trL * sigma + L @ sigma + sigma @ L.transpose()
                            + F @ dS @ F.transpose() / J)
                        dSstab = dS
                        if channel == 2:
                            if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                                dSstab = self._iso_tangent_action(
                                    Cinv, I1, dE)
                            else:
                                dSstab = self._decoupled_tangent_action(
                                    Cinv, I1, Jm23, J2, 2, dE)
                        dsigma_stab = (
                            -trL * sigma_stab
                            + L @ sigma_stab + sigma_stab @ L.transpose()
                            + F @ dSstab @ F.transpose() / J)

                        gradL = ti.Matrix.zero(ti.f64, 9, 3)
                        grad_dsigma = ti.Matrix.zero(ti.f64, 9, 3)
                        for direction in range(3):
                            gradF_a = self._stack_matrix(gradF, direction)
                            grad_dF_a = self._stack_matrix(
                                grad_dF, direction)
                            gradE_a = self._stack_matrix(gradE, direction)
                            gradS_a = self._stack_matrix(gradS, direction)
                            Q_a = self._stack_matrix(Q, direction)
                            gradL_a = (
                                grad_dF_a @ Finv
                                - dF @ Finv @ gradF_a @ Finv)
                            dalpha = self._trace(
                                -Finv @ dF @ Finv @ gradF_a
                                + Finv @ grad_dF_a)
                            grad_dE = self._sym(
                                dF.transpose() @ gradF_a
                                + F.transpose() @ grad_dF_a)
                            grad_dS = ti.Matrix.zero(ti.f64, 3, 3)
                            if material_kind == MATERIAL_PUNCH_NEO_HOOKEAN:
                                grad_dS = (
                                    self._tangent_variation_action(
                                        Cinv, I1, g, channel, dE, gradE_a)
                                    + self._total_tangent_action(
                                        Cinv, g, grad_dE))
                                if channel == 2:
                                    grad_dS = (
                                        self._tangent_variation_action(
                                            Cinv, I1, g, channel,
                                            dE, gradE_a)
                                        + self._iso_tangent_action(
                                            Cinv, I1, grad_dE))
                            else:
                                grad_dS = (
                                    self._decoupled_tangent_variation_action(
                                        Cinv, I1, Jm23, J2, channel,
                                        dE, gradE_a)
                                    + self._decoupled_tangent_action(
                                        Cinv, I1, Jm23, J2, channel,
                                        grad_dE))
                            dQ = (
                                grad_dF_a @ Sstab @ F.transpose()
                                + gradF_a @ dSstab @ F.transpose()
                                + gradF_a @ Sstab @ dF.transpose()
                                + dF @ gradS_a @ F.transpose()
                                + F @ grad_dS @ F.transpose()
                                + F @ gradS_a @ dF.transpose()
                                + dF @ Sstab @ gradF_a.transpose()
                                + F @ dSstab @ gradF_a.transpose()
                                + F @ Sstab @ grad_dF_a.transpose())
                            grad_dsigma_a = (
                                -dalpha * sigma_stab
                                - alpha[direction] * dsigma_stab
                                - trL * Q_a / J + dQ / J)
                            for row, column in ti.ndrange(3, 3):
                                index = 3 * direction + row
                                gradL[index, column] = gradL_a[row, column]
                                grad_dsigma[index, column] = (
                                    grad_dsigma_a[row, column])

                        for row_particle in range(self.m):
                            if row_particle >= size:
                                continue
                            gp = ti.Vector([
                                self.spatial_grad[
                                    support_start+row_particle, component]
                                for component in ti.static(range(3))])
                            grad2_phi = ti.Matrix.zero(ti.f64, 3, 3)
                            for direction in range(3):
                                gradF_a = self._stack_matrix(
                                    gradF, direction)
                                reference_hessian = ti.Vector.zero(ti.f64, 3)
                                for source in range(3):
                                    reference_hessian[source] = self.hess[
                                        support_start+row_particle,
                                        source, direction]
                                hs = (
                                    Finv.transpose() @ reference_hessian
                                    - Finv.transpose()
                                    @ gradF_a.transpose() @ gp)
                                for current in range(3):
                                    grad2_phi[direction, current] = hs[current]

                            position = self.block_positions[
                                ti.cast(self.block_offsets[ip], ti.i32)
                                + row_particle * size + col_particle]
                            for row_component in range(3):
                                q0 = 0.0
                                dA_sigma = 0.0
                                A_dsigma = 0.0
                                for column in range(3):
                                    q0 += gp[column] * sigma[
                                        row_component, column]
                                    A_dsigma += gp[column] * dsigma[
                                        row_component, column]
                                    for source in range(3):
                                        dA_sigma -= (
                                            gp[source] * L[source, column]
                                            * sigma[row_component, column])
                                tangent = self.vol[ip] * J * (
                                    trL * q0 + dA_sigma + A_dsigma)

                                q_stab = 0.0
                                q_grad = 0.0
                                q_mat = 0.0
                                for first, second in ti.ndrange(3, 3):
                                    grad_sigma_b = self._stack_matrix(
                                        grad_sigma, second)
                                    grad_dsigma_b = self._stack_matrix(
                                        grad_dsigma, second)
                                    gradL_a = self._stack_matrix(
                                        gradL, first)
                                    trace_grad_sigma = self._trace(
                                        grad_sigma_b)
                                    trace_grad_dsigma = self._trace(
                                        grad_dsigma_b)
                                    stab = 0.0
                                    stab_material = 0.0
                                    dstab = 0.0
                                    drow_component = 0.0
                                    for column in range(3):
                                        hs = grad2_phi[first, column]
                                        stab += hs * grad_sigma_b[
                                            row_component, column]
                                        stab_material += hs * grad_dsigma_b[
                                            row_component, column]
                                        drow = 0.0
                                        for source in range(3):
                                            drow -= (
                                                grad2_phi[first, source]
                                                * L[source, column]
                                                + gp[source]
                                                * gradL_a[source, column])
                                        dstab += drow * grad_sigma_b[
                                            row_component, column]
                                        if column == row_component:
                                            drow_component = drow
                                    if channel == 2:
                                        diagonal_hessian = grad2_phi[
                                            first, row_component]
                                        stab -= (
                                            diagonal_hessian
                                            * trace_grad_sigma / 3.0)
                                        stab_material -= (
                                            diagonal_hessian
                                            * trace_grad_dsigma / 3.0)
                                        dstab -= (
                                            drow_component
                                            * trace_grad_sigma / 3.0)
                                    weight = self.moment[ip, first, second]
                                    q_stab += weight * stab
                                    q_grad += weight * dstab
                                    q_mat += weight * stab_material
                                tangent += gamma * self.vol[ip] * J * (
                                    trL * q_stab + q_grad + q_mat)
                                ti.atomic_add(
                                    self.tangent_data[
                                        position, row_component, col_component],
                                    tangent)

        def assemble(self, displacement, external_force, need_tangent):
            u = np.ascontiguousarray(displacement, dtype=np.float64)
            f_ext = np.asarray(external_force, dtype=float)
            self.u.from_numpy(u)
            self.force.fill(0.0)
            if self.assembler.stabilization_mode == "none" and need_tangent:
                self.tangent_data.fill(0.0)
                self._assemble_standard_with_tangent(self.material_kind)
            elif self.assembler.stabilization_mode == "none":
                self._assemble_standard(self.material_kind)
            else:
                channel = 1 if self.assembler.stabilization_mode == "full" else 2
                self._assemble_stabilized(
                    channel, self.assembler.stabilization_scale,
                    self.material_kind)
                if need_tangent:
                    self.tangent_data.fill(0.0)
                    self._assemble_stabilized_tangent_compact(
                        channel, self.assembler.stabilization_scale,
                        self.material_kind)
            f_int = self.force.to_numpy()
            jac = self.jac.to_numpy()
            invalid = np.flatnonzero(~np.isfinite(jac) | (jac <= 0.0))
            if invalid.size:
                point = int(invalid[0])
                raise ValueError(
                    f"integration point {point} has non-positive "
                    f"deformation Jacobian; J={jac[point]}")
            if need_tangent:
                if self.assembler.stabilization_mode == "none":
                    self.assembler._tangent_data[...] = self.tangent_data.to_numpy()
                    tangent = self.assembler._tangent_bsr
                else:
                    self.assembler._tangent_data[...] = self.tangent_data.to_numpy()
                    tangent = self.assembler._tangent_bsr
                from .updated_lagrangian import SpatialAssemblyResult
                return SpatialAssemblyResult(
                    residual=f_int - f_ext,
                    internal_force=f_int,
                    tangent=tangent,
                    minimum_jacobian=float(np.min(jac)),
                    strain_energy=float(np.sum(self.energy.to_numpy())),
                )
            from .updated_lagrangian import SpatialAssemblyResult
            return SpatialAssemblyResult(
                residual=f_int - f_ext,
                internal_force=f_int,
                tangent=None,
                minimum_jacobian=float(np.min(jac)),
                strain_energy=float(np.sum(self.energy.to_numpy())),
            )

        def _result(self, f_int, external_force, jac):
            from .updated_lagrangian import SpatialAssemblyResult
            return SpatialAssemblyResult(
                residual=f_int - np.asarray(external_force, dtype=float),
                internal_force=f_int,
                tangent=None,
                minimum_jacobian=float(np.min(jac)),
                strain_energy=float(np.sum(self.energy.to_numpy())),
            )
else:
    class TaichiUpdatedLagrangianBackend:  # pragma: no cover
        def __init__(self, arch, assembler):
            raise ImportError("the Taichi backend requires the 'taichi' package")
