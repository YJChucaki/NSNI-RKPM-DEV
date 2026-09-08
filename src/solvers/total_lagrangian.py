"""Load-stepped Newton solver for Total-Lagrangian RKPM equilibrium.

The equilibrium path is traced by scaling the reference external force with
a load factor ``lambda``.  At each load step the residual

.. math::

   R(u, \\lambda) = f_{\\mathrm{int}}(u) - \\lambda f_{\\mathrm{ext}}

is driven to zero by Newton--Raphson iterations with the consistent tangent
``K = df_int/du``:

.. math::

   K\\,\\Delta u = -R, \\qquad u \\leftarrow u + \\alpha\\,\\Delta u,

where ``alpha`` is the Armijo backtracking step.  Essential boundary
conditions are either eliminated (``fixed_dofs``), enforced with Lagrange
multipliers in a saddle-point system

.. math::

   \\begin{bmatrix} K & C^T \\\\ C & 0 \\end{bmatrix}
   \\begin{bmatrix} \\Delta u \\\\ \\Delta \\lambda \\end{bmatrix}
   = -\\begin{bmatrix} R \\\\ C u - \\lambda \\bar{u} \\end{bmatrix},

or enforced with a quadratic penalty

.. math::

   \\Pi_{\\mathrm{pen}} = \\frac{\\alpha_p}{2}\\|C u - \\lambda \\bar{u}\\|^2,
   \\qquad
   R_{\\mathrm{pen}} = \\alpha_p C^T (C u - \\lambda \\bar{u}),
   \\qquad
   K_{\\mathrm{pen}} = \\alpha_p C^T C.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import bmat, csr_matrix, diags
from scipy.sparse.linalg import spsolve

from assemble.hyperelastic import TotalLagrangianRKPMAssembler
from .constraints import LinearConstraints, PenaltyConstraints


@dataclass(frozen=True)
class NewtonOptions:
    """Tunable parameters of the load-stepped Newton solver.

    ``load_step_exponent`` biases the load factor schedule
    ``lambda_k = (k/n)^p``; ``p > 1`` clusters small steps near the start
    (useful for strongly nonlinear early response).
    """

    load_steps: int = 10
    load_step_exponent: float = 1.0
    use_secant_predictor: bool = False
    maximum_iterations: int = 30
    residual_tolerance: float = 1.0e-8
    increment_tolerance: float = 1.0e-10
    line_search_reduction: float = 0.5
    minimum_step_length: float = 1.0e-6
    armijo_coefficient: float = 1.0e-4

    def __post_init__(self):
        if self.load_steps < 1 or self.maximum_iterations < 1:
            raise ValueError("load_steps and maximum_iterations must be positive")
        if not np.isfinite(self.load_step_exponent) or self.load_step_exponent <= 0:
            raise ValueError("load_step_exponent must be positive and finite")
        if self.residual_tolerance <= 0 or self.increment_tolerance <= 0:
            raise ValueError("Newton tolerances must be positive")
        if not 0 < self.line_search_reduction < 1:
            raise ValueError("line_search_reduction must lie in (0, 1)")
        if not 0 < self.minimum_step_length <= 1:
            raise ValueError("minimum_step_length must lie in (0, 1]")
        if not 0 < self.armijo_coefficient < 1:
            raise ValueError("armijo_coefficient must lie in (0, 1)")


@dataclass(frozen=True)
class NewtonIteration:
    """One recorded Newton iterate (for convergence-history output)."""

    load_step: int
    load_factor: float
    iteration: int
    residual_norm: float
    relative_residual: float
    increment_norm: float
    step_length: float
    minimum_jacobian: float


@dataclass(frozen=True)
class NewtonResult:
    """Converged solution of the load-stepped solve."""

    displacement_coefficients: np.ndarray
    multipliers: np.ndarray
    iterations: tuple[NewtonIteration, ...]


class LoadSteppedNewtonSolver:
    """Newton--Raphson solver with constant linear RKPM constraints.

    Ghost coefficient values are handled by ``fixed_dofs``.  Non-interpolatory
    physical boundary values should normally be supplied through
    ``LinearConstraints`` and are solved with Lagrange multipliers.
    """

    def __init__(
            self,
            assembler: TotalLagrangianRKPMAssembler,
            reference_external_force: np.ndarray,
            fixed_dofs: np.ndarray | None = None,
            fixed_values: np.ndarray | None = None,
            constraints: LinearConstraints | None = None,
            penalty_constraints: PenaltyConstraints | None = None,
            options: NewtonOptions | None = None):
        self.assembler = assembler
        self.reference_external_force = np.asarray(
            reference_external_force, dtype=float)
        if self.reference_external_force.shape != (assembler.num_dofs,):
            raise ValueError("reference_external_force has an invalid shape")
        self.fixed_dofs = np.asarray(
            [] if fixed_dofs is None else fixed_dofs, dtype=int)
        if np.any(self.fixed_dofs < 0) or np.any(self.fixed_dofs >= assembler.num_dofs):
            raise ValueError("fixed_dofs contain invalid indices")
        if np.unique(self.fixed_dofs).size != self.fixed_dofs.size:
            raise ValueError("fixed_dofs must be unique")
        self.fixed_values = np.asarray(
            np.zeros(self.fixed_dofs.size) if fixed_values is None else fixed_values,
            dtype=float)
        if self.fixed_values.shape != (self.fixed_dofs.size,):
            raise ValueError("fixed_values must match fixed_dofs")
        all_dofs = np.arange(assembler.num_dofs)
        self.free_dofs = np.setdiff1d(all_dofs, self.fixed_dofs, assume_unique=True)
        self.constraints = constraints
        self.penalty_constraints = penalty_constraints
        if constraints is not None and penalty_constraints is not None:
            raise ValueError("use either multiplier or penalty constraints, not both")
        if constraints is not None and constraints.matrix.shape[1] != assembler.num_dofs:
            raise ValueError("constraint matrix has the wrong column count")
        if (penalty_constraints is not None
                and penalty_constraints.matrix.shape[1] != assembler.num_dofs):
            raise ValueError("penalty constraint matrix has the wrong column count")
        self.options = NewtonOptions() if options is None else options

    def solve(self, initial_coefficients: np.ndarray | None = None) -> NewtonResult:
        """Run the load-stepped Newton--Raphson procedure.

        Load factors ``lambda_k = (k/n)^p`` for ``k = 1..n``.  If a secant
        predictor is enabled, each new load step starts from the extrapolation
        of the previous two converged states (or a proportional scaling when
        only one state exists).  Convergence is measured on the relative
        residual ``||R|| / max(1, ||lambda f_ext||)``.
        """
        if initial_coefficients is None:
            u = np.zeros((
                self.assembler.num_nodes, self.assembler.dimension))
        else:
            u = np.asarray(initial_coefficients, dtype=float).copy()
            if u.shape != (
                    self.assembler.num_nodes, self.assembler.dimension):
                raise ValueError("initial coefficients have an invalid shape")
        n_c = 0 if self.constraints is None else self.constraints.matrix.shape[0]
        η = np.zeros(n_c)
        hist: list[NewtonIteration] = []
        u_hist: list[np.ndarray] = []
        η_hist: list[np.ndarray] = []
        λ_hist: list[float] = []

        for load_step in range(1, self.options.load_steps+1):
            λ = (
                load_step/self.options.load_steps
            )**self.options.load_step_exponent
            if self.options.use_secant_predictor and λ_hist:
                λ_prev = λ_hist[-1]
                if len(λ_hist) >= 2:
                    λ_old = λ_hist[-2]
                    β = (λ-λ_prev)/(λ_prev-λ_old)
                    u = u_hist[-1]+β*(u_hist[-1]-u_hist[-2])
                    η = η_hist[-1]+β*(η_hist[-1]-η_hist[-2])
                else:
                    β = λ/λ_prev
                    u = β*u_hist[-1]
                    η = β*η_hist[-1]
            u_vec = u.ravel()
            u_vec[self.fixed_dofs] = λ*self.fixed_values
            u = u_vec.reshape(u.shape)
            converged = False

            for iteration in range(self.options.maximum_iterations+1):
                state = self.assembler.assemble(
                    u,
                    external_force=λ*self.reference_external_force,
                    need_tangent=True)
                K_T = state.tangent
                R = state.residual
                if self.penalty_constraints is not None:
                    R_p, K_p = self._penalty_terms(u.ravel(), λ)
                    R = R+R_p
                    K_T = K_T+K_p
                R_f, R_c = self._reduced_residual(R, u.ravel(), η, λ)
                R_aug = np.concatenate([R_f, R_c])
                norm_R = float(np.linalg.norm(R_aug))
                scale_f = max(
                    1.0,
                    float(np.linalg.norm(
                        λ*self.reference_external_force[self.free_dofs])))
                rel_R = norm_R/scale_f
                if rel_R <= self.options.residual_tolerance:
                    hist.append(NewtonIteration(
                        load_step, λ, iteration, norm_R,
                        rel_R, 0.0, 0.0, state.minimum_jacobian))
                    converged = True
                    break
                if iteration == self.options.maximum_iterations:
                    break

                Δu, Δη = self._linear_increment(K_T, R_aug)
                norm_Δu = float(np.linalg.norm(Δu))
                scale_u = max(
                    1.0, float(np.linalg.norm(u.ravel()[self.free_dofs])))
                rel_Δu = norm_Δu/scale_u
                try:
                    α = self._line_search(u, η, Δu, Δη, λ, norm_R)
                except RuntimeError as error:
                    raise RuntimeError(
                        f"Newton line search failed at load step {load_step} "
                        f"(factor={λ:.12g}), iteration {iteration}, "
                        f"residual={norm_R:.6e}") from error
                u_vec = u.ravel()
                u_vec[self.free_dofs] += α*Δu
                u_vec[self.fixed_dofs] = λ*self.fixed_values
                u = u_vec.reshape(u.shape)
                η += α*Δη
                hist.append(NewtonIteration(
                    load_step, λ, iteration, norm_R,
                    rel_R, rel_Δu, α,
                    state.minimum_jacobian))

                if (rel_Δu <= self.options.increment_tolerance
                        and rel_R <= 10.0*self.options.residual_tolerance):
                    # Re-evaluate at the updated state before declaring success.
                    continue

            if not converged:
                raise RuntimeError(
                    f"Newton solve did not converge at load step {load_step} "
                    f"(factor={λ:g}); last residual="
                    f"{norm_R:.6e}, relative={rel_R:.6e}, "
                    f"minimum J={state.minimum_jacobian:.6e}")
            u_hist.append(u.copy())
            η_hist.append(η.copy())
            λ_hist.append(λ)
        return NewtonResult(u, η, tuple(hist))

    def _reduced_residual(self, R, u, η, λ):
        """Residual on the free DOFs, optionally augmented by multipliers.

        Without constraints: ``R_free``.  With ``C u = lambda bar(u)``: the
        equilibrium block gains ``C^T lambda`` and the constraint residual
        ``C u - lambda bar(u)`` is appended, forming the saddle-point
        residual ``[R_free + C^T lambda; C u - lambda bar(u)]``.
        """
        R_f = R[self.free_dofs].copy()
        if self.constraints is None:
            return R_f, np.zeros(0)
        C = self.constraints.matrix
        R_f += C[:, self.free_dofs].T @ η
        R_c = C @ u-λ*self.constraints.values
        return R_f, np.asarray(R_c).ravel()

    def _penalty_terms(self, u, λ):
        """Penalty residual and tangent ``alpha_p C^T C`` (see module docstring)."""
        pen = self.penalty_constraints
        err = pen.matrix @ u-λ*pen.values
        R_p = pen.penalty_parameter*(pen.matrix.T @ err)
        K_p = pen.penalty_parameter*(pen.matrix.T @ pen.matrix)
        return np.asarray(R_p).ravel(), K_p.tocsr()

    def _linear_increment(self, K_T, R_aug):
        """Solve the linearized Newton system for the increment.

        Without constraints the free block is solved after a symmetric Jacobi
        equilibration (``S = diag(|K_ii|^{-1/2})``, ``K_e = S K S``) which
        only rescales the equations and greatly improves conditioning when
        ``kappa/mu`` is large.  With multiplier constraints the saddle-point
        system of the module docstring is solved directly.
        """
        K_ff = K_T[self.free_dofs][:, self.free_dofs]
        if self.constraints is None:
            # Symmetric Jacobi equilibration is essential when the bulk and
            # shear moduli are separated by several orders of magnitude.  It
            # changes only the numerical scaling, not the Newton equation.
            diag_K = np.abs(K_ff.diagonal())
            floor = np.finfo(float).eps*max(1.0, float(diag_K.max()))
            inv_sqrt = 1.0/np.sqrt(np.maximum(diag_K, floor))
            S = diags(inv_sqrt, format="csr")
            K_eq = S @ K_ff @ S
            R_eq = inv_sqrt*R_aug
            Δu_eq = np.asarray(spsolve(K_eq, -R_eq))
            return inv_sqrt*Δu_eq, np.zeros(0)
        C_f = self.constraints.matrix[:, self.free_dofs]
        A = bmat([
            [K_ff, C_f.T],
            [C_f, None],
        ], format="csr")
        x = np.asarray(spsolve(A, -R_aug))
        return x[:self.free_dofs.size], x[self.free_dofs.size:]

    def _line_search(
            self, u, η, Δu, Δη, λ, norm_R0):
        """Armijo backtracking on the residual norm.

        Accept the step ``alpha`` once
        ``||R(u + alpha du, lambda)|| <= (1 - c*alpha) ||R(u, lambda)||``
        with Armijo coefficient ``c``; halve ``alpha`` otherwise.  Trial
        states that produce an invalid configuration (``det(F) <= 0``) are
        also rejected and halved.
        """
        α = 1.0
        u0 = u.ravel()
        while α >= self.options.minimum_step_length:
            u_trial_vec = u0.copy()
            u_trial_vec[self.free_dofs] += α*Δu
            u_trial_vec[self.fixed_dofs] = λ*self.fixed_values
            u_trial = u_trial_vec.reshape(u.shape)
            η_trial = η+α*Δη
            try:
                state = self.assembler.assemble(
                    u_trial,
                    external_force=λ*self.reference_external_force,
                    need_tangent=False)
            except (ValueError, np.linalg.LinAlgError):
                α *= self.options.line_search_reduction
                continue
            R = state.residual
            if self.penalty_constraints is not None:
                R_p, _ = self._penalty_terms(u_trial_vec, λ)
                R = R+R_p
            R_f, R_c = self._reduced_residual(R, u_trial_vec, η_trial, λ)
            norm_R = float(np.linalg.norm(np.concatenate([R_f, R_c])))
            if norm_R <= (1.0-self.options.armijo_coefficient*α)*norm_R0:
                return α
            α *= self.options.line_search_reduction
        raise RuntimeError("Newton line search failed to find an admissible step")
