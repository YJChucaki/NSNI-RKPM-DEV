"""Newton and spherical arc-length solvers for spatial RKPM equations.

This solver is a deliberately separate implementation from
:mod:`hyperelastic.newton`: it supports dead loads and explicit
state-dependent loads with optional penalty constraints.  The fixed-load
solver uses Newton--Raphson with Armijo backtracking; the dead-load
arc-length solver uses a spherical predictor-corrector and two solves with
the same free tangent.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, issparse

from assemble.updated_lagrangian import (
    UpdatedLagrangianRKPMAssembler,
)
from .constraints import (
    PenaltyConstraints,
    NonlinearConstraintHandler,
    ULPenaltyConstraints,
)
from .linear import AlgebraicSolveResult, AlgebraicSystem, LinearSystemSolver


@dataclass(frozen=True)
class ULNewtonOptions:
    """Tunable parameters of the updated-Lagrangian Newton solver."""

    # Values are intentionally required from the application/benchmark layer.
    load_steps: int
    maximum_iterations: int
    residual_tolerance: float
    line_search_reduction: float
    minimum_step_length: float
    armijo_coefficient: float

    def __post_init__(self):
        if self.load_steps < 1 or self.maximum_iterations < 1:
            raise ValueError("load_steps and maximum_iterations must be positive")
        if self.residual_tolerance <= 0.0:
            raise ValueError("residual_tolerance must be positive")
        if not 0.0 < self.line_search_reduction < 1.0:
            raise ValueError("line_search_reduction must lie in (0,1)")
        if not 0.0 < self.minimum_step_length <= 1.0:
            raise ValueError("minimum_step_length must lie in (0,1]")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0,1)")


@dataclass(frozen=True)
class ULNewtonIteration:
    """One recorded iterate of the UL Newton solve."""

    load_step: int
    load_factor: float
    iteration: int
    residual_norm: float
    relative_residual: float
    increment_norm: float
    step_length: float
    minimum_jacobian: float


@dataclass(frozen=True)
class ULNewtonResidual:
    """Residual available before a Newton tangent assembly starts."""

    load_step: int
    load_factor: float
    iteration: int
    residual_norm: float
    relative_residual: float
    minimum_jacobian: float
    converged: bool


@dataclass(frozen=True)
class ULNewtonResult:
    """Converged solution of the UL load-stepped solve."""

    displacement_coefficients: np.ndarray
    iterations: tuple[ULNewtonIteration, ...]


@dataclass(frozen=True)
class ULExternalLoadState:
    """External load evaluated at one Newton trial state.

    ``force`` is the full coefficient-space external force.  ``tangent`` is
    its derivative with respect to the coefficient vector, *not* its
    contribution to the residual tangent.  The Newton solver therefore uses
    ``K_internal + K_penalty - tangent``.  A ``None`` tangent denotes a dead
    load.
    """

    force: np.ndarray
    tangent: csr_matrix | None = None


class ULNewtonConvergenceError(RuntimeError):
    """Newton failure retaining the iterations completed in the attempt."""

    def __init__(self, message: str, iterations: tuple[ULNewtonIteration, ...]):
        super().__init__(message)
        self.iterations = iterations


@dataclass(frozen=True)
class ULArcLengthOptions:
    """Controls for spherical arc-length predictor-corrector steps."""

    arc_steps: int
    arc_length: float
    load_scale: float
    maximum_iterations: int
    residual_tolerance: float
    constraint_tolerance: float

    def __post_init__(self) -> None:
        if self.arc_steps < 1 or self.maximum_iterations < 1:
            raise ValueError("arc_steps and maximum_iterations must be positive")
        if self.arc_length <= 0.0 or self.load_scale <= 0.0:
            raise ValueError("arc_length and load_scale must be positive")
        if self.residual_tolerance <= 0.0:
            raise ValueError("residual_tolerance must be positive")
        if self.constraint_tolerance <= 0.0:
            raise ValueError("constraint_tolerance must be positive")


@dataclass(frozen=True)
class ULArcLengthIteration:
    """One spherical arc-length corrector iteration."""

    arc_step: int
    iteration: int
    load_factor: float
    residual_norm: float
    relative_residual: float
    arc_constraint: float
    relative_arc_constraint: float
    correction_norm: float
    load_correction: float
    minimum_jacobian: float


@dataclass(frozen=True)
class ULArcLengthResult:
    """Converged state after the requested arc-length steps."""

    displacement_coefficients: np.ndarray
    load_factor: float
    iterations: tuple[ULArcLengthIteration, ...]


class UpdatedLagrangianNewtonSolver:
    """Newton--Raphson solver with dead or state-dependent external loads.

    The legacy ``reference_external_force`` interface remains a dead-load
    convenience path.  State-dependent loads use ``external_load`` and must
    return the force evaluated at the *current trial coefficients* plus its
    coefficient derivative when a tangent is requested.
    """

    def __init__(
            self, assembler: UpdatedLagrangianRKPMAssembler,
            reference_external_force: np.ndarray | None = None,
            fixed_dofs: np.ndarray | None = None,
            penalty_constraints: PenaltyConstraints | ULPenaltyConstraints | None = None,
            options: ULNewtonOptions | None = None,
            iteration_callback: Callable[[ULNewtonIteration], None] | None = None,
            prescribed_values: np.ndarray | Callable[[float], np.ndarray] | None = None,
            constraints: NonlinearConstraintHandler | None = None,
            linear_solver: object | None = None,
            residual_callback: Callable[[ULNewtonResidual], None] | None = None,
            external_load: Callable[
                [np.ndarray, float, bool], ULExternalLoadState] | None = None):
        self.assembler = assembler
        if reference_external_force is None and external_load is None:
            raise ValueError(
                "provide reference_external_force or an external_load callback")
        if reference_external_force is not None and external_load is not None:
            raise ValueError(
                "provide reference_external_force or external_load, not both")
        if external_load is not None and not callable(external_load):
            raise TypeError("external_load must be callable")
        self.external_load = external_load
        self.reference_external_force = None
        if reference_external_force is not None:
            self.reference_external_force = np.asarray(
                reference_external_force, dtype=float)
            if (self.reference_external_force.shape != (assembler.num_dofs,)
                    or not np.all(np.isfinite(self.reference_external_force))):
                raise ValueError("reference_external_force has an invalid shape")
        if constraints is not None:
            if not isinstance(constraints, NonlinearConstraintHandler):
                raise TypeError("constraints must be a NonlinearConstraintHandler")
            if any(value is not None for value in (
                    fixed_dofs, prescribed_values, penalty_constraints)):
                raise ValueError(
                    "use constraints or legacy constraint arguments, not both")
            if constraints.size != assembler.num_dofs:
                raise ValueError("constraint handler has the wrong system size")
            self.constraints = constraints
        else:
            self.constraints = NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed_dofs,
                prescribed_values=prescribed_values,
                penalty_constraints=penalty_constraints,
            )
        if linear_solver is None:
            self.linear_solver = LinearSystemSolver(equilibrate=True)
        elif not callable(getattr(linear_solver, "solve", None)):
            raise TypeError("linear_solver must provide a solve method")
        else:
            self.linear_solver = linear_solver
        if options is None:
            raise ValueError(
                "UpdatedLagrangianNewtonSolver requires explicit ULNewtonOptions "
                "from the benchmark or application layer")
        self.options = options
        if iteration_callback is not None and not callable(iteration_callback):
            raise TypeError("iteration_callback must be callable")
        if residual_callback is not None and not callable(residual_callback):
            raise TypeError("residual_callback must be callable")
        self.iteration_callback = iteration_callback
        self.residual_callback = residual_callback

    def _external_load_state(
            self, coefficients: np.ndarray, load_factor: float,
            need_tangent: bool) -> ULExternalLoadState:
        """Evaluate and validate the external load at one trial state."""
        if self.external_load is None:
            return ULExternalLoadState(
                load_factor*self.reference_external_force, None)
        result = self.external_load(coefficients, load_factor, need_tangent)
        if not isinstance(result, ULExternalLoadState):
            raise TypeError("external_load must return ULExternalLoadState")
        force = np.asarray(result.force, dtype=float).reshape(-1)
        if (force.shape != (self.assembler.num_dofs,)
                or not np.all(np.isfinite(force))):
            raise ValueError("external load force has an invalid shape or values")
        tangent = result.tangent
        if need_tangent and tangent is None:
            raise ValueError(
                "state-dependent external_load must supply a tangent when "
                "need_tangent=True")
        if tangent is not None:
            if not issparse(tangent):
                raise TypeError("external load tangent must be a sparse matrix")
            tangent = tangent.tocsr()
            expected = (self.assembler.num_dofs, self.assembler.num_dofs)
            if tangent.shape != expected or not np.all(np.isfinite(tangent.data)):
                raise ValueError("external load tangent has an invalid shape or values")
        return ULExternalLoadState(force, tangent)

    def _residual_state(self, u, load_factor, need_tangent):
        """Assemble one consistent residual and, optionally, its load state."""
        external = self._external_load_state(u, load_factor, need_tangent)
        state = self.assembler.assemble(
            u, external_force=external.force, need_tangent=need_tangent)
        residual = state.residual.copy()
        pen = self.constraints.penalty_constraints
        if pen is not None:
            residual += pen.residual(u.ravel(), load_factor)
        return external, state, residual

    @property
    def fixed_dofs(self):
        """Compatibility view of the handler-owned fixed DOFs."""
        return self.constraints.fixed_dofs

    @property
    def free_dofs(self):
        """Compatibility view of the handler-owned free DOFs."""
        return self.constraints.free_dofs

    @property
    def prescribed_values(self):
        """Compatibility view of the handler-owned prescribed values."""
        return self.constraints.prescribed_values

    @property
    def penalty_constraints(self):
        """Compatibility view of the handler-owned penalty object."""
        return self.constraints.penalty_constraints

    @property
    def _penalty_tangent(self):
        """Compatibility view of the cached penalty tangent."""
        penalty = self.constraints.penalty_constraints
        return None if penalty is None else penalty.tangent

    def _record_iteration(self, history, item):
        history.append(item)
        if self.iteration_callback is not None:
            self.iteration_callback(item)

    def solve(
            self, initial_coefficients: np.ndarray | None = None,
            final_load_factor: float = 1.0,
            initial_load_factor: float = 0.0) -> ULNewtonResult:
        """Run load continuation from ``initial`` to ``final_load_factor``.

        Each load step solves the nonlinear equilibrium
        ``R(u, lambda) = 0`` with Newton--Raphson; the previous step's
        converged displacement is the initial guess of the next one, which
        implements load continuation for strongly nonlinear paths.
        """
        if not 0.0 < final_load_factor <= 1.0:
            raise ValueError("final_load_factor must lie in (0,1]")
        if not 0.0 <= initial_load_factor < final_load_factor:
            raise ValueError(
                "initial_load_factor must satisfy 0 <= initial < final")
        if initial_coefficients is None:
            u = np.zeros((
                self.assembler.num_nodes, self.assembler.dimension))
        else:
            u = np.asarray(initial_coefficients, dtype=float).copy()
            if u.shape != (
                    self.assembler.num_nodes, self.assembler.dimension):
                raise ValueError("initial coefficients have an invalid shape")
        hist: list[ULNewtonIteration] = []
        for load_step in range(1, self.options.load_steps+1):
            λ = initial_load_factor + (
                (final_load_factor-initial_load_factor)
                * load_step/self.options.load_steps)
            u = self._solve_load_factor(u, λ, load_step, hist)
        return ULNewtonResult(u, tuple(hist))

    def _solve_load_factor(self, u, λ, load_step, hist):
        """Newton iterations for one fixed load factor ``lambda``."""
        dof_f = self.constraints.free_dofs
        dof_c = self.constraints.fixed_dofs
        u_c = self.constraints.prescribed.values_at(λ)
        pen = self.constraints.penalty_constraints

        u_vec = u.ravel().copy()
        u_vec[dof_c] = u_c
        u = u_vec.reshape(u.shape)

        for iteration in range(self.options.maximum_iterations+1):
            # R(u_n) = f_int(u_n) + R_penalty - f_ext(u_n, lambda).
            # The same helper is deliberately used by Newton and Armijo so a
            # follower direction is never frozen at an accepted state.
            external, state, R = self._residual_state(u, λ, need_tangent=False)

            # R_f = R_total[free]
            R_f = R[dof_f]
            norm_R = float(np.linalg.norm(R_f))
            scale_f = max(1.0, float(np.linalg.norm(external.force[dof_f])))
            rel_R = norm_R/scale_f

            # ||R_f|| / max(||f_f||, 1) <= residual_tolerance
            if rel_R <= self.options.residual_tolerance:
                if self.residual_callback is not None:
                    self.residual_callback(ULNewtonResidual(
                        load_step, λ, iteration, norm_R, rel_R,
                        state.minimum_jacobian, True))
                self._record_iteration(hist, ULNewtonIteration(
                    load_step, λ, iteration, norm_R,
                    rel_R, 0.0, 0.0, state.minimum_jacobian))
                return u
            if iteration == self.options.maximum_iterations:
                break
            if self.residual_callback is not None:
                self.residual_callback(ULNewtonResidual(
                    load_step, λ, iteration, norm_R, rel_R,
                    state.minimum_jacobian, False))

            # K = K_internal + K_penalty - d f_ext / d c.
            external_K, state_K, _ = self._residual_state(
                u, λ, need_tangent=True)
            # Assemblers are allowed to reuse their tangent buffer between
            # calls; take ownership before adding the load and penalty terms.
            K = state_K.tangent.tocsr().copy()
            if pen is not None:
                K = K + pen.tangent
            if external_K.tangent is not None:
                K = K - external_K.tangent

            # K_ff Delta u_f = -R_f
            K_ff = K.tocsr()[dof_f][:, dof_f]
            sys = AlgebraicSystem(K_ff, -R_f)
            try:
                alg = self.linear_solver.solve(sys)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                raise ULNewtonConvergenceError(
                    f"linearized solve failed at load step {load_step}, "
                    f"iteration {iteration}: {error}", tuple(hist)) from error
            if not isinstance(alg, AlgebraicSolveResult):
                raise TypeError(
                    "linear_solver.solve must return an AlgebraicSolveResult")
            if not alg.converged:
                raise ULNewtonConvergenceError(
                    "linearized system did not converge: relative residual="
                    f"{alg.relative_residual:.6e}", tuple(hist))
            Δu = np.asarray(alg.solution, dtype=float).reshape(-1)
            if Δu.shape != (dof_f.size,) or not np.all(np.isfinite(Δu)):
                raise ULNewtonConvergenceError(
                    "linearized updated-Lagrangian system is singular",
                    tuple(hist))
            # Keep the correction norm in physical coefficient units.  The
            # benchmark may derive a relative diagnostic from this value, but
            # the solver record must retain the raw Newton correction so that
            # line-search scaling is auditable.
            correction_norm = float(np.linalg.norm(Δu))

            # alpha_n = Armijo(u_n, Delta u_f)
            try:
                α = self._line_search(u, Δu, λ, norm_R)
            except RuntimeError as error:
                raise ULNewtonConvergenceError(
                    str(error), tuple(hist)) from error

            # u_{f,n+1} = u_{f,n} + alpha_n Delta u_f; u_c = u_bar
            u_vec = u.ravel().copy()
            u_vec[dof_f] += α*Δu
            u_vec[dof_c] = u_c
            u = u_vec.reshape(u.shape)

            self._record_iteration(hist, ULNewtonIteration(
                load_step, λ, iteration, norm_R,
                rel_R, correction_norm, α,
                state.minimum_jacobian))
        raise ULNewtonConvergenceError(
            f"updated-Lagrangian Newton solve did not converge at load step "
            f"{load_step} (factor={λ:g}); residual={norm_R:.6e}, "
            f"relative={rel_R:.6e}, minimum J={state.minimum_jacobian:.6e}",
            tuple(hist))

    def _line_search(self, u, Δu, λ, norm_R0):
        """Armijo backtracking on the free residual norm.

        Accept ``alpha`` once ``||R_free(u + alpha du)|| <= (1 - c alpha)
        ||R_free(u)||``; trial states that produce an invalid configuration
        (``det(F) <= 0``) are rejected and halved.
        """
        dof_f = self.constraints.free_dofs
        dof_c = self.constraints.fixed_dofs
        u_c = self.constraints.prescribed.values_at(λ)
        pen = self.constraints.penalty_constraints
        α = 1.0
        while α >= self.options.minimum_step_length:
            # u_trial = u_n + alpha Delta u, with u_c = u_bar
            u_trial_vec = u.ravel().copy()
            u_trial_vec[dof_f] += α*Δu
            u_trial_vec[dof_c] = u_c
            u_trial = u_trial_vec.reshape(u.shape)
            try:
                _, state, R = self._residual_state(
                    u_trial, λ, need_tangent=False)
            except (ValueError, np.linalg.LinAlgError):
                α *= self.options.line_search_reduction
                continue
            R_f = R[dof_f]
            norm_R = float(np.linalg.norm(R_f))
            if norm_R <= (
                    1.0-self.options.armijo_coefficient*α)*norm_R0:
                return α
            α *= self.options.line_search_reduction
        raise RuntimeError("updated-Lagrangian line search failed")


class UpdatedLagrangianArcLengthSolver:
    r"""Spherical arc-length solver for ``R(u, lambda) = 0``.

    The augmented corrector is reduced to two solves with the existing
    symmetric free tangent.  Thus direct, Krylov, and Pardiso linear solver
    implementations can be injected without modification.
    """

    def __init__(
            self, assembler: UpdatedLagrangianRKPMAssembler,
            reference_external_force: np.ndarray,
            fixed_dofs: np.ndarray | None = None,
            penalty_constraints: PenaltyConstraints | ULPenaltyConstraints | None = None,
            options: ULArcLengthOptions | None = None,
            iteration_callback: Callable[[ULArcLengthIteration], None] | None = None,
            prescribed_values: np.ndarray | Callable[[float], np.ndarray] | None = None,
            constraints: NonlinearConstraintHandler | None = None,
            linear_solver: object | None = None,
            residual_load_derivative:
                Callable[[np.ndarray, float], np.ndarray] | None = None):
        self.assembler = assembler
        self.reference_external_force = np.asarray(
            reference_external_force, dtype=float)
        if self.reference_external_force.shape != (assembler.num_dofs,):
            raise ValueError("reference_external_force has an invalid shape")
        if constraints is not None:
            if not isinstance(constraints, NonlinearConstraintHandler):
                raise TypeError("constraints must be a NonlinearConstraintHandler")
            if any(value is not None for value in (
                    fixed_dofs, prescribed_values, penalty_constraints)):
                raise ValueError(
                    "use constraints or legacy constraint arguments, not both")
            if constraints.size != assembler.num_dofs:
                raise ValueError("constraint handler has the wrong system size")
            self.constraints = constraints
        else:
            self.constraints = NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed_dofs,
                prescribed_values=prescribed_values,
                penalty_constraints=penalty_constraints,
            )
        if linear_solver is None:
            self.linear_solver = LinearSystemSolver(equilibrate=True)
        elif not callable(getattr(linear_solver, "solve", None)):
            raise TypeError("linear_solver must provide a solve method")
        else:
            self.linear_solver = linear_solver
        if options is None:
            raise ValueError(
                "UpdatedLagrangianArcLengthSolver requires explicit "
                "ULArcLengthOptions")
        self.options = options
        if iteration_callback is not None and not callable(iteration_callback):
            raise TypeError("iteration_callback must be callable")
        if (residual_load_derivative is not None
                and not callable(residual_load_derivative)):
            raise TypeError("residual_load_derivative must be callable")
        self.iteration_callback = iteration_callback
        self.residual_load_derivative = residual_load_derivative

    @property
    def fixed_dofs(self):
        return self.constraints.fixed_dofs

    @property
    def free_dofs(self):
        return self.constraints.free_dofs

    @property
    def penalty_constraints(self):
        return self.constraints.penalty_constraints

    def solve(
            self, initial_coefficients: np.ndarray | None = None,
            initial_load_factor: float = 0.0,
            initial_direction: float = 1.0) -> ULArcLengthResult:
        """Follow the equilibrium path for ``options.arc_steps`` steps."""
        if not np.isfinite(initial_load_factor):
            raise ValueError("initial_load_factor must be finite")
        if initial_direction == 0.0:
            raise ValueError("initial_direction must be nonzero")
        u = self._initial_displacement(initial_coefficients)
        load_factor = float(initial_load_factor)
        self._check_prescribed_values_are_load_independent(load_factor)
        u = self.constraints.apply_prescribed_values(u, load_factor)
        history: list[ULArcLengthIteration] = []
        previous_du = None
        previous_dl = None
        for arc_step in range(1, self.options.arc_steps+1):
            u_base = u.copy()
            load_base = load_factor
            du, dl = self._predictor(
                u_base, load_base, previous_du, previous_dl,
                initial_direction)
            u = self.constraints.update(u_base, du, 1.0, load_base+dl)
            load_factor = load_base+dl
            u, load_factor = self._correct(
                u, load_factor, u_base, load_base, arc_step, history)
            previous_du = (
                u.ravel()[self.free_dofs]-u_base.ravel()[self.free_dofs])
            previous_dl = load_factor-load_base
        return ULArcLengthResult(u, load_factor, tuple(history))

    def arc_length_for_load_increment(
            self, displacement: np.ndarray, load_factor: float,
            load_increment: float) -> float:
        """Return the radius whose tangent predictor has the requested d-lambda."""
        u = self._initial_displacement(displacement)
        _, tangent, q, _ = self._assemble(u, load_factor)
        free = self.free_dofs
        K_ff = tangent.tocsr()[free][:, free]
        u_hat = self._solve_linear(K_ff, -q[free])
        metric = np.sqrt(
            float(u_hat@u_hat)+self.options.load_scale**2)
        return abs(float(load_increment))*metric

    def _predictor(self, u, load_factor, previous_du, previous_dl, direction):
        _, tangent, q, _ = self._assemble(u, load_factor)
        free = self.free_dofs
        K_ff = tangent.tocsr()[free][:, free]
        u_hat = self._solve_linear(K_ff, -q[free])
        beta = self.options.load_scale
        dl_abs = self.options.arc_length/np.sqrt(float(u_hat@u_hat)+beta**2)
        du = u_hat*dl_abs
        if previous_du is None:
            sign = 1.0 if direction > 0.0 else -1.0
        else:
            orientation = float(du@previous_du)+beta**2*dl_abs*previous_dl
            sign = 1.0 if orientation >= 0.0 else -1.0
        return sign*du, sign*dl_abs

    def _correct(self, u, load_factor, u_base, load_base, arc_step, history):
        free = self.free_dofs
        arc_length2 = self.options.arc_length**2
        for iteration in range(self.options.maximum_iterations+1):
            try:
                residual, tangent, q, minimum_jacobian = self._assemble(
                    u, load_factor)
            except (ValueError, np.linalg.LinAlgError) as error:
                raise RuntimeError(
                    "arc-length trial produced an invalid configuration") \
                    from error
            R_f = residual[free]
            norm_R = float(np.linalg.norm(R_f))
            force = load_factor*self.reference_external_force[free]
            rel_R = norm_R/max(1.0, float(np.linalg.norm(force)))
            du_total = u.ravel()[free]-u_base.ravel()[free]
            dl_total = load_factor-load_base
            g = self._arc_constraint(du_total, dl_total)
            rel_g = abs(g)/arc_length2
            if (rel_R <= self.options.residual_tolerance
                    and rel_g <= self.options.constraint_tolerance):
                self._record(history, ULArcLengthIteration(
                    arc_step, iteration, load_factor, norm_R, rel_R,
                    g, rel_g, 0.0, 0.0, minimum_jacobian))
                return u, load_factor
            if iteration == self.options.maximum_iterations:
                break
            K_ff = tangent.tocsr()[free][:, free]
            a = self._solve_linear(K_ff, -R_f)
            b = self._solve_linear(K_ff, -q[free])
            beta = self.options.load_scale
            c = 2.0*du_total
            d = 2.0*beta**2*dl_total
            denominator = float(c@b+d)
            scale = max(1.0, abs(float(c@b)), abs(d))
            if abs(denominator) <= 1.0e-14*scale:
                raise RuntimeError(
                    "arc-length corrector denominator is nearly zero")
            dl = float((-g-c@a)/denominator)
            du = a+b*dl
            u = self.constraints.update(u, du, 1.0, load_factor+dl)
            load_factor += dl
            self._record(history, ULArcLengthIteration(
                arc_step, iteration, load_factor, norm_R, rel_R, g, rel_g,
                float(np.linalg.norm(du)), dl, minimum_jacobian))
        raise RuntimeError(
            "updated-Lagrangian arc-length solve did not converge at "
            f"arc step {arc_step}; lambda={load_factor:.6e}, "
            f"residual={norm_R:.6e}, relative residual={rel_R:.6e}, "
            f"relative arc constraint={rel_g:.6e}, "
            f"minimum J={minimum_jacobian:.6e}")

    def _assemble(self, u, load_factor):
        state = self.assembler.assemble(
            u, external_force=load_factor*self.reference_external_force,
            need_tangent=True)
        residual = self.constraints.apply_residual(
            state.residual, u.ravel(), load_factor)
        tangent = self.constraints.apply_tangent(state.tangent)
        if self.residual_load_derivative is not None:
            q = np.asarray(
                self.residual_load_derivative(u, load_factor), dtype=float)
            if q.shape != (self.assembler.num_dofs,):
                raise ValueError(
                    "residual_load_derivative returned an invalid shape")
        else:
            q = -self.reference_external_force.copy()
            penalty = self.penalty_constraints
            if penalty is not None:
                step = 1.0e-7*max(1.0, abs(load_factor))
                rp = penalty.residual(u.ravel(), load_factor+step)
                rm = penalty.residual(u.ravel(), load_factor-step)
                q += (rp-rm)/(2.0*step)
        if not np.all(np.isfinite(q)):
            raise ValueError("residual load derivative must be finite")
        return residual, tangent, q, state.minimum_jacobian

    def _arc_constraint(self, du, dl):
        return float(du@du)+self.options.load_scale**2*float(dl)**2 \
            - self.options.arc_length**2

    def _solve_linear(self, matrix, rhs):
        result = self.linear_solver.solve(AlgebraicSystem(matrix, rhs))
        if not isinstance(result, AlgebraicSolveResult):
            raise TypeError(
                "linear_solver.solve must return an AlgebraicSolveResult")
        if not result.converged:
            raise RuntimeError(
                "linearized system did not converge: relative residual="
                f"{result.relative_residual:.6e}")
        solution = np.asarray(result.solution, dtype=float).reshape(-1)
        if solution.shape != (rhs.size,) or not np.all(np.isfinite(solution)):
            raise RuntimeError(
                "linearized updated-Lagrangian system is singular")
        return solution

    def _initial_displacement(self, initial_coefficients):
        shape = (self.assembler.num_nodes, self.assembler.dimension)
        if initial_coefficients is None:
            return np.zeros(shape)
        u = np.asarray(initial_coefficients, dtype=float).copy()
        if u.shape != shape:
            raise ValueError("initial coefficients have an invalid shape")
        return u

    def _check_prescribed_values_are_load_independent(self, load_factor):
        values = self.constraints.prescribed.values_at(load_factor)
        step = 1.0e-7*max(1.0, abs(load_factor))
        shifted = self.constraints.prescribed.values_at(load_factor+step)
        if not np.allclose(values, shifted, rtol=1.0e-9, atol=1.0e-12):
            raise NotImplementedError(
                "arc-length solving requires load-independent directly "
                "prescribed values")

    def _record(self, history, item):
        history.append(item)
        if self.iteration_callback is not None:
            self.iteration_callback(item)
