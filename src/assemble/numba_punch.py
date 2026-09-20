r"""Numba-parallel integration-ip kernel for 3-D UL hyperelastic assembly.

The kernel deliberately targets ``UpdatedLagrangianPunchNeoHookean`` and
three-dimensional kinematics.  Geometry is supplied in padded contiguous
arrays; integration points are evaluated independently with ``prange`` into
chunk-local buffers, then a compiled serial reduction scatters those buffers
into the reusable global f_I and BSR K_I arrays without races.

The kernel implements the same spatial weak form as the Python reference:

``f_int,I = V_I J_I (A_I:sigma_I)``
``          + gamma V_I J_I M_I,ab (A_stab,I,a:sigma_stab,I,b)``,

with ``K_I=partial(f_int,I)/partial(d_I)``.  Detailed linearization identities
remain in :mod:`assemble.updated_lagrangian` to keep one derivation authoritative.
"""

from __future__ import annotations

import numpy as np

try:
    import numba
    from numba import njit, prange
except ImportError:  # pragma: no cover - exercised by the Python fallback
    numba = None
    njit = None
    prange = range


AVAILABLE = numba is not None


if AVAILABLE:
    @njit(cache=True, inline="always")
    def _sym(value):
        return 0.5*(value+value.T)


    @njit(cache=True, inline="always")
    def _dev(value):
        result = value.copy()
        trace = value[0, 0]+value[1, 1]+value[2, 2]
        for index in range(3):
            result[index, index] -= trace/3.0
        return result


    @njit(cache=True, inline="always")
    def _total_tangent_action(C_inv, λ, g, dE):
        contraction = np.sum(C_inv*dE)
        return (
            λ*contraction*C_inv
            - 2.0*g*(C_inv @ dE @ C_inv))


    @njit(cache=True, inline="always")
    def _iso_tangent_action(C_inv, I1, μ, dE):
        return μ*(
            -(2.0/3.0)*np.trace(dE)*C_inv
            +(2.0*I1/3.0)
            *(C_inv @ dE @ C_inv))


    @njit(cache=True, inline="always")
    def _tangent_variation_action(
            C_inv, I1, μ, λ, g,
            channel, dE_var, dE):
        """Return ``delta(D_channel):dE`` along ``dE_var``."""
        aya = C_inv @ dE_var @ C_inv
        axa = C_inv @ dE @ C_inv
        cross = aya @ dE @ C_inv + C_inv @ dE @ aya
        if channel == 1:  # total material channel
            q_increment = np.sum(C_inv*dE)
            q_variation = np.sum(C_inv*dE_var)
            pair = np.sum(aya*dE)
            return (
                -2.0*λ*pair*C_inv
                -2.0*λ*q_increment*aya
                -2.0*λ*q_variation*axa
                +4.0*g*cross)
        # Deviatoric-Cauchy pull-back channel used by NSRKPMDEV.
        return μ*(
            (4.0/3.0)*np.trace(dE)*aya
            +(4.0/3.0)*np.trace(dE_var)*axa
            -(4.0*I1/3.0)*cross)


    @njit(cache=True)
    def _point_response(
            u, grad_φ_I, hess_φ_I, V_I, M_I,
            μ, λ, stabilization_scale,
            stabilization_channel, need_tangent):
        support_size = u.shape[0]
        n_dof = 3*support_size
        f_I = np.zeros(n_dof)
        K_I = (
            np.zeros((n_dof, n_dof))
            if need_tangent else np.zeros((1, 1)))

        F = np.eye(3)+u.T @ grad_φ_I
        J = np.linalg.det(F)
        if not np.isfinite(J) or J <= 0.0:
            return f_I, K_I, J, 0.0, False
        F_inv = np.linalg.inv(F)
        C = F.T @ F
        C_inv = np.linalg.inv(C)
        I1 = np.trace(C)
        lnJ = np.log(J)
        g = λ*lnJ-μ
        identity = np.eye(3)
        S = μ*identity+g*C_inv
        S_iso = μ*(
            identity-(I1/3.0)*C_inv)
        σ = F @ S @ F.T/J
        σ_iso = (
            F @ S_iso @ F.T/J)
        W_I = (
            0.5*λ*lnJ*lnJ-μ*lnJ
            +0.5*μ*(I1-3.0))

        grad_F = np.zeros((3, 3, 3))
        for direction in range(3):
            for particle in range(support_size):
                for row in range(3):
                    for column in range(3):
                        grad_F[direction, row, column] += (
                            u[particle, row]
                            * hess_φ_I[particle, column, direction])

        grad_φ = grad_φ_I @ F_inv
        F_inv_T = F_inv.T
        grad2_φ = np.zeros((support_size, 3, 3))
        for particle in range(support_size):
            for direction in range(3):
                reference_hessian = hess_φ_I[particle, :, direction]
                grad2_φ[particle, direction] = (
                    F_inv_T @ reference_hessian
                    - F_inv_T @ grad_F[direction].T
                    @ grad_φ[particle])

        A = np.zeros((n_dof, 3, 3))
        grad_A = np.zeros((n_dof, 3, 3, 3))
        A_stab = np.zeros((n_dof, 3, 3, 3))
        for particle in range(support_size):
            for component in range(3):
                dof = 3*particle+component
                A[dof, component] = grad_φ[particle]
                for direction in range(3):
                    grad_A[dof, direction, component] = (
                        grad2_φ[particle, direction])
                    if stabilization_channel == 1:
                        A_stab[dof, direction] = (
                            grad_A[dof, direction])
                    elif stabilization_channel == 2:
                        A_stab[dof, direction] = _dev(
                            grad_A[dof, direction])

        # Standard spatial force: f_q = V_I J (A_q:sigma).
        q0 = np.zeros(n_dof)
        for dof in range(n_dof):
            q0[dof] = np.sum(A[dof]*σ)
            f_I[dof] = V_I*J*q0[dof]

        use_stab = (
            stabilization_channel != 0 and stabilization_scale > 0.0)
        grad_E_GL = np.zeros((3, 3, 3))
        grad_S_stab = np.zeros((3, 3, 3))
        α = np.zeros(3)
        Q = np.zeros((3, 3, 3))
        grad_σ_stab = np.zeros((3, 3, 3))
        if use_stab:
            if stabilization_channel == 1:
                S_stab = S
                σ_stab = σ
            else:
                S_stab = S_iso
                σ_stab = σ_iso
            for direction in range(3):
                grad_E_GL[direction] = _sym(
                    F.T @ grad_F[direction])
                if stabilization_channel == 1:
                    grad_S_stab[direction] = (
                        _total_tangent_action(
                            C_inv, λ, g,
                            grad_E_GL[direction]))
                else:
                    grad_S_stab[direction] = (
                        _iso_tangent_action(
                            C_inv, I1, μ,
                            grad_E_GL[direction]))
                α[direction] = np.trace(
                    F_inv @ grad_F[direction])
                Q[direction] = (
                    grad_F[direction]
                    @ S_stab @ F.T
                    + F @ grad_S_stab[direction]
                    @ F.T
                    + F @ S_stab
                    @ grad_F[direction].T)
                grad_σ_stab[direction] = (
                    -α[direction]*σ_stab
                    +Q[direction]/J)
            for dof in range(n_dof):
                contraction = 0.0
                for first in range(3):
                    for second in range(3):
                        contraction += (
                            M_I[first, second]
                            * np.sum(A_stab[dof, first]
                                     * grad_σ_stab[second]))
                # Taylor force: gamma V_I J M_ab(A_stab,q,a:sigma_stab,b).
                f_I[dof] += (
                    stabilization_scale*V_I*J*contraction)

        if not need_tangent:
            return f_I, K_I, J, W_I, True

        for column_dof in range(n_dof):
            particle = column_dof//3
            component = column_dof-3*particle
            dF = np.zeros((3, 3))
            dF[component] = grad_φ_I[particle]
            grad_dF = np.zeros((3, 3, 3))
            for direction in range(3):
                grad_dF[direction, component] = (
                    hess_φ_I[particle, :, direction])

            L = dF @ F_inv
            tr_L = np.trace(L)
            dE = _sym(F.T @ dF)
            dS = _total_tangent_action(
                C_inv, λ, g, dE)
            dσ = (
                -tr_L*σ
                +L @ σ
                +σ @ L.T
                +F @ dS @ F.T/J)
            dA = np.empty_like(A)
            for dof in range(n_dof):
                dA[dof] = -A[dof] @ L
                # delta[V J(A:sigma)] = V J[
                # tr(L)(A:sigma) + delta(A):sigma + A:delta(sigma)].
                K_I[dof, column_dof] = V_I*J*(
                    tr_L*q0[dof]
                    +np.sum(dA[dof]*σ)
                    +np.sum(A[dof]*dσ))
            if not use_stab:
                continue

            if stabilization_channel == 1:
                S_stab = S
                σ_stab = σ
                dS_stab = dS
            else:
                S_stab = S_iso
                σ_stab = σ_iso
                dS_stab = _iso_tangent_action(
                    C_inv, I1, μ, dE)
            dσ_stab = (
                -tr_L*σ_stab
                +L @ σ_stab
                +σ_stab @ L.T
                +F @ dS_stab
                @ F.T/J)
            grad_L = np.zeros((3, 3, 3))
            grad_dσ_stab = np.zeros((3, 3, 3))
            dA_stab = np.zeros((n_dof, 3, 3, 3))
            for direction in range(3):
                grad_L[direction] = (
                    grad_dF[direction] @ F_inv
                    - dF @ F_inv
                    @ grad_F[direction] @ F_inv)
                dα = np.trace(
                    -F_inv @ dF
                    @ F_inv @ grad_F[direction]
                    + F_inv
                    @ grad_dF[direction])
                grad_dE = _sym(
                    dF.T @ grad_F[direction]
                    +F.T @ grad_dF[direction])
                grad_dS_stab = (
                    _tangent_variation_action(
                        C_inv, I1, μ, λ,
                        g, stabilization_channel, dE,
                        grad_E_GL[direction])
                    + (_total_tangent_action(
                        C_inv, λ, g,
                        grad_dE)
                       if stabilization_channel == 1 else
                       _iso_tangent_action(
                        C_inv, I1, μ,
                        grad_dE)))
                dQ = (
                    grad_dF[direction]
                    @ S_stab @ F.T
                    + grad_F[direction]
                    @ dS_stab @ F.T
                    + grad_F[direction]
                    @ S_stab @ dF.T
                    + dF
                    @ grad_S_stab[direction] @ F.T
                    + F @ grad_dS_stab
                    @ F.T
                    + F @ grad_S_stab[direction]
                    @ dF.T
                    + dF @ S_stab
                    @ grad_F[direction].T
                    + F @ dS_stab
                    @ grad_F[direction].T
                    + F @ S_stab
                    @ grad_dF[direction].T)
                grad_dσ_stab[direction] = (
                    -dα*σ_stab
                    -α[direction]*dσ_stab
                    -tr_L*Q[direction]/J
                    +dQ/J)
                for dof in range(n_dof):
                    dA_raw = (
                        grad_A[dof, direction] @ L
                        + A[dof]
                        @ grad_L[direction])
                    if stabilization_channel == 1:
                        dA_stab[dof, direction] = -dA_raw
                    else:
                        dA_stab[dof, direction] = -_dev(dA_raw)

            for dof in range(n_dof):
                q_stab = 0.0
                q_grad = 0.0
                q_mat = 0.0
                for first in range(3):
                    for second in range(3):
                        w_ab = M_I[first, second]
                        q_stab += w_ab*np.sum(
                            A_stab[dof, first]
                            *grad_σ_stab[second])
                        q_grad += w_ab*np.sum(
                            dA_stab[dof, first]
                            *grad_σ_stab[second])
                        q_mat += w_ab*np.sum(
                            A_stab[dof, first]
                            *grad_dσ_stab[second])
                K_I[dof, column_dof] += (
                    stabilization_scale*V_I*J*(
                        tr_L*q_stab
                        +q_grad+q_mat))

        return f_I, K_I, J, W_I, True


    @njit(cache=True, parallel=True)
    def assemble_residual_chunk(
            u, support_offsets, flat_supports, flat_gradients, flat_hessians,
            max_support,
            V, M, μ, λ,
            stabilization_scale, stabilization_channel, start, stop):
        count = stop-start
        max_dofs = 3*max_support
        f_pts = np.zeros((count, max_dofs))
        J_pts = np.empty(count)
        W_pts = np.empty(count)
        valid = np.ones(count, dtype=np.bool_)
        for ip_local in prange(count):
            ip = start+ip_local
            support_start = support_offsets[ip]
            support_stop = support_offsets[ip+1]
            size = support_stop-support_start
            u_I = np.empty((size, 3))
            for particle in range(size):
                u_I[particle] = u[
                    flat_supports[support_start+particle]]
            f_I, _, J, W_I, ok = _point_response(
                u_I, flat_gradients[support_start:support_stop],
                flat_hessians[support_start:support_stop], V[ip], M[ip],
                μ, λ, stabilization_scale,
                stabilization_channel, False)
            f_pts[ip_local, :3*size] = f_I
            J_pts[ip_local] = J
            W_pts[ip_local] = W_I
            valid[ip_local] = ok
        return f_pts, J_pts, W_pts, valid


    @njit(cache=True, parallel=True)
    def assemble_tangent_chunk(
            u, support_offsets, flat_supports, flat_gradients, flat_hessians,
            max_support,
            V, M, μ, λ,
            stabilization_scale, stabilization_channel, start, stop):
        count = stop-start
        max_dofs = 3*max_support
        f_pts = np.zeros((count, max_dofs))
        K_pts = np.zeros((count, max_dofs, max_dofs))
        J_pts = np.empty(count)
        W_pts = np.empty(count)
        valid = np.ones(count, dtype=np.bool_)
        for ip_local in prange(count):
            ip = start+ip_local
            support_start = support_offsets[ip]
            support_stop = support_offsets[ip+1]
            size = support_stop-support_start
            u_I = np.empty((size, 3))
            for particle in range(size):
                u_I[particle] = u[
                    flat_supports[support_start+particle]]
            f_I, K_I, J, W_I, ok = _point_response(
                u_I, flat_gradients[support_start:support_stop],
                flat_hessians[support_start:support_stop], V[ip], M[ip],
                μ, λ, stabilization_scale,
                stabilization_channel, True)
            f_pts[ip_local, :3*size] = f_I
            K_pts[ip_local, :3*size, :3*size] = K_I
            J_pts[ip_local] = J
            W_pts[ip_local] = W_I
            valid[ip_local] = ok
        return f_pts, K_pts, J_pts, W_pts, valid


    @njit(cache=True)
    def reduce_chunk(
            start, stop, support_offsets, flat_supports, local_block_offsets,
            local_block_positions, f_pts, K_pts, need_tangent,
            f_int, K_data):
        for ip_local in range(stop-start):
            ip = start+ip_local
            support_start = support_offsets[ip]
            size = support_offsets[ip+1]-support_start
            for particle in range(size):
                node = flat_supports[support_start+particle]
                for component in range(3):
                    f_int[3*node+component] += (
                        f_pts[ip_local, 3*particle+component])
            if not need_tangent:
                continue
            cursor = local_block_offsets[ip]
            for row_particle in range(size):
                for column_particle in range(size):
                    position = local_block_positions[cursor]
                    cursor += 1
                    for row_component in range(3):
                        for column_component in range(3):
                            K_data[
                                position, row_component, column_component] += (
                                K_pts[
                                    ip_local,
                                    3*row_particle+row_component,
                                    3*column_particle+column_component])


def set_num_threads(count: int) -> int:
    if not AVAILABLE:
        raise RuntimeError("Numba is not installed")
    if int(count) == 0:
        count = numba.config.NUMBA_NUM_THREADS
    actual = min(int(count), int(numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(actual)
    return actual
