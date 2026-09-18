r"""Load-stepped Newton solver for small-strain J2 elastoplastic RKPM equilibrium.

Global equilibrium
------------------
At every load step the residual

.. math::

   R(u,\lambda) = f_{\mathrm{int}}(u,\mathcal S_n) - f_{\mathrm{ext}}(\lambda)

is driven to zero, and the consistent algorithmic tangent of the material
supplies the Jacobian

.. math::

   K_T\,\Delta u = -R_f, \qquad u \leftarrow u + \alpha\,\Delta u .

Committed versus trial state
----------------------------
Each load step snapshots the converged state (``state_n``, ``u_n``).  Every
global Newton iterate is re-integrated from that snapshot with the **total**
step increment

.. math::

   \Delta u^{(k)}_{\mathrm{step}} = u^{(k)} - u_n,
   \qquad
   \Delta\varepsilon^{(k)}_q = B_q \left(u^{(k)} - u_n\right),

so evaluating the same iterate twice gives exactly the same material state and
the local plastic history can never be accumulated twice.  The trial material
state of an iterate stays provisional while that step is in progress; the
solver promotes it to the committed state only after the residual test passes:

.. code-block:: text

   step k:  state_n = state_trial(k-1)      # commit of the previous step
            iterate:  (f_int, K_T, state_trial) = assemble(u - u_n, state_n)
            converged ->  u_n = u ;  state_n = state_trial

A diverging iteration or a rejected line-search trial simply raises before the
commit, so the committed state is never polluted.  Plasticity is rate
independent, so refining the load-step schedule must converge to the same
equilibrium path; the structural tests check exactly that.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from assemble.small_strain_plasticity import (
    SmallStrainAssemblyResult,
    SmallStrainPlasticityRKPMAssembler,
)
from materials.j2_saturation import J2State

from .constraints import NonlinearConstraintHandler, PenaltyConstraints, ULPenaltyConstraints
from .linear import AlgebraicSolveResult, AlgebraicSystem, LinearSystemSolver


def resolve_load_factors(
        load_steps: int, load_step_exponent: float = 1.0) -> np.ndarray:
    r"""Return the load-factor schedule :math:`\lambda_k = (k/n)^p`.

    ``p > 1`` clusters small steps near the start of the path, which helps a
    strongly nonlinear elastic-to-plastic transition.
    """
    steps = int(load_steps)
    exponent = float(load_step_exponent)
    if steps < 1:
        raise ValueError("load_steps must be positive")
    if not np.isfinite(exponent) or exponent <= 0.0:
        raise ValueError("load_step_exponent must be positive and finite")
    return (np.arange(1, steps+1)/steps)**exponent


@dataclass(frozen=True)
class SmallStrainNewtonOptions:
    """Tunable parameters of the small-strain elastoplastic Newton solve."""

    load_steps: int = 10
    load_step_exponent: float = 1.0
    maximum_iterations: int = 30
    residual_tolerance: float = 1.0e-9
    line_search_reduction: float = 0.5
    minimum_step_length: float = 1.0e-6
    armijo_coefficient: float = 1.0e-4

    def __post_init__(self) -> None:
        if self.load_steps < 1 or self.maximum_iterations < 1:
            raise ValueError("load_steps and maximum_iterations must be positive")
        if not np.isfinite(self.load_step_exponent) or self.load_step_exponent <= 0.0:
            raise ValueError("load_step_exponent must be positive and finite")
        if not np.isfinite(self.residual_tolerance) or self.residual_tolerance <= 0.0:
            raise ValueError("residual_tolerance must be positive and finite")
        if not 0.0 < self.line_search_reduction < 1.0:
            raise ValueError("line_search_reduction must lie in (0, 1)")
        if not 0.0 < self.minimum_step_length <= 1.0:
            raise ValueError("minimum_step_length must lie in (0, 1]")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0, 1)")


@dataclass(frozen=True)
class SmallStrainNewtonIteration:
    """One recorded Newton iterate (residual history and diagnostics)."""

    load_step: int
    load_factor: float
    iteration: int
    residual_norm: float
    relative_residual: float
    increment_norm: float
    relative_increment: float
    step_length: float
    plastic_point_count: int
    maximum_local_iterations: int


@dataclass(frozen=True)
class SmallStrainNewtonResidual:
    """Residual of a converged or yet-to-be-linearized trial state."""

    load_step: int
    load_factor: float
    iteration: int
    residual_norm: float
    relative_residual: float
    converged: bool
    plastic_point_count: int


@dataclass(frozen=True)
class SmallStrainNewtonResult:
    """Converged equilibrium path of the load-stepped solve.

    ``committed_states[k]`` and ``committed_displacements[k]`` are the
    committed state and displacement at the end of load step ``k+1``; together
    with ``load_factors`` they are the equilibrium path, not just the final
    point.
    """

    displacement_coefficients: np.ndarray
    state: J2State
    load_factors: tuple[float, ...]
    iterations: tuple[SmallStrainNewtonIteration, ...]
    committed_states: tuple[J2State, ...]
    committed_displacements: tuple[np.ndarray, ...]


class SmallStrainNewtonConvergenceError(RuntimeError):
    """Newton failure retaining the iterates and the last trial state.

    ``state`` is the *trial* state of the failed iterate; it was never
    committed.  ``committed_states`` holds the states of the load steps that
    did converge before the failure, so a caller can restart from the last
    good state without any reconstructed bookkeeping.
    """

    def __init__(
            self,
            message: str,
            iterations: tuple[SmallStrainNewtonIteration, ...],
            displacement: np.ndarray,
            state: J2State,
            load_factors: tuple[float, ...],
            committed_states: tuple[J2State, ...] = (),
            committed_displacements: tuple[np.ndarray, ...] = ()):
        super().__init__(message)
        self.iterations = iterations
        self.displacement = displacement
        self.state = state
        self.load_factors = load_factors
        self.committed_states = committed_states
        self.committed_displacements = committed_displacements


class SmallStrainNewtonSolver:
    """Newton--Raphson solver for small-strain J2 plasticity.

    ``reference_external_force`` is the dead load at ``lambda = 1``; the load
    actually applied at each step is ``lambda * reference_external_force``.
    Direct (fixed) DOFs are prescribed as ``lambda * fixed_values``, so a
    displacement-controlled step is expressed with the same load factor as a
    force-controlled one.
    """

    def __init__(
            self,
            assembler: SmallStrainPlasticityRKPMAssembler,
            reference_external_force: np.ndarray | None = None,
            fixed_dofs: np.ndarray | None = None,
            fixed_values: np.ndarray | None = None,
            penalty_constraints: PenaltyConstraints | ULPenaltyConstraints | None = None,
            constraints: NonlinearConstraintHandler | None = None,
            options: SmallStrainNewtonOptions | None = None,
            linear_solver: object | None = None,
            iteration_callback: Callable[[SmallStrainNewtonIteration], None] | None = None,
            residual_callback: Callable[[SmallStrainNewtonResidual], None] | None = None):
        if not isinstance(assembler, SmallStrainPlasticityRKPMAssembler):
            raise TypeError(
                "assembler must be a SmallStrainPlasticityRKPMAssembler")
        self.assembler = assembler
        if reference_external_force is None:
            self.reference_external_force = np.zeros(assembler.num_dofs)
        else:
            self.reference_external_force = np.asarray(
                reference_external_force, dtype=float).reshape(-1)
            if self.reference_external_force.shape != (assembler.num_dofs,):
                raise ValueError(
                    "reference_external_force must have one entry per DOF")
        if constraints is not None:
            if not isinstance(constraints, NonlinearConstraintHandler):
                raise TypeError("constraints must be a NonlinearConstraintHandler")
            if any(value is not None for value in (
                    fixed_dofs, fixed_values, penalty_constraints)):
                raise ValueError(
                    "use constraints or legacy constraint arguments, not both")
            if constraints.size != assembler.num_dofs:
                raise ValueError("constraint handler has the wrong system size")
            self.constraints = constraints
        else:
            if fixed_values is None:
                prescribed_values = None
            else:
                values = np.asarray(fixed_values, dtype=float).reshape(-1)
                if fixed_dofs is None:
                    raise ValueError(
                        "fixed_values requires the matching fixed_dofs")
                if values.shape != np.asarray(fixed_dofs).reshape(-1).shape:
                    raise ValueError("fixed_values must match fixed_dofs")
                prescribed_values = values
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
                "SmallStrainNewtonSolver requires explicit "
                "SmallStrainNewtonOptions from the application layer")
        self.options = options
        self.prescribed_values = None
        if self.constraints.prescribed.values is not None:
            # ``PrescribedDofConstraints.values_at`` returns the raw values,
            # not the load-scaled ones, so the solver keeps its own copy of
            # the prescribed amplitude and applies ``lambda * value``.
            self.prescribed_values = np.asarray(
                self.constraints.prescribed.values, dtype=float).copy()
        for name, callback in (
                ("iteration_callback", iteration_callback),
                ("residual_callback", residual_callback)):
            if callback is not None and not callable(callback):
                raise TypeError(f"{name} must be callable")
        self.iteration_callback = iteration_callback
        self.residual_callback = residual_callback

    # ------------------------------------------------------------------
    # Compatibility views
    # ------------------------------------------------------------------
    @property
    def fixed_dofs(self) -> np.ndarray:
        """Handler-owned fixed DOFs."""
        return self.constraints.fixed_dofs

    @property
    def free_dofs(self) -> np.ndarray:
        """Handler-owned free DOFs."""
        return self.constraints.free_dofs

    @property
    def penalty_constraints(self):
        """Handler-owned penalty object, if any."""
        return self.constraints.penalty_constraints

    # ------------------------------------------------------------------
    # Assembly helpers
    # ------------------------------------------------------------------
    def _reference_force(self, load_factor: float) -> np.ndarray:
        return float(load_factor)*self.reference_external_force

    def _apply_constraints(
            self, displacement: np.ndarray, load_factor: float) -> np.ndarray:
        """Set the fixed DOFs to ``load_factor * prescribed amplitude``."""
        vector = np.asarray(displacement, dtype=float).reshape(-1).copy()
        if self.prescribed_values is not None:
            vector[self.constraints.fixed_dofs] = (
                float(load_factor)*self.prescribed_values)
        return vector.reshape(np.shape(displacement))

    def _update(
            self, displacement: np.ndarray, increment: np.ndarray,
            step_length: float, load_factor: float) -> np.ndarray:
        """Newton update with load-scaled prescribed values."""
        vector = np.asarray(displacement, dtype=float).reshape(-1).copy()
        vector[self.constraints.free_dofs] += (
            float(step_length)*np.asarray(increment, dtype=float).reshape(-1))
        if self.prescribed_values is not None:
            vector[self.constraints.fixed_dofs] = (
                float(load_factor)*self.prescribed_values)
        return vector.reshape(np.shape(displacement))

    def _evaluate(
            self,
            displacement: np.ndarray,
            displacement_n: np.ndarray,
            state_n: J2State,
            load_factor: float) -> tuple[SmallStrainAssemblyResult, np.ndarray]:
        """Assemble the trial state of one iterate and its constraint residual."""
        increment = np.asarray(displacement, dtype=float).reshape(-1) \
            - np.asarray(displacement_n, dtype=float).reshape(-1)
        result = self.assembler.assemble(
            increment,
            state_n,
            external_force=self._reference_force(load_factor),
        )
        residual = self.constraints.apply_residual(
            result.residual, np.asarray(displacement, dtype=float).reshape(-1),
            load_factor)
        return result, residual

    def _record_iteration(self, history, item) -> None:
        history.append(item)
        if self.iteration_callback is not None:
            self.iteration_callback(item)

    # ------------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------------
    def solve(
            self,
            initial_coefficients: np.ndarray | None = None,
            initial_state: J2State | None = None) -> SmallStrainNewtonResult:
        """Trace the equilibrium path over the configured load-step schedule."""
        shape = (self.assembler.num_nodes, self.assembler.dimension)
        if initial_coefficients is None:
            u = np.zeros(shape)
        else:
            u = np.asarray(initial_coefficients, dtype=float).copy()
            if u.shape != shape:
                raise ValueError("initial_coefficients have an invalid shape")
            if not np.all(np.isfinite(u)):
                raise ValueError("initial_coefficients must be finite")
        if initial_state is None:
            state = self.assembler.initial_state()
        else:
            if not isinstance(initial_state, J2State):
                raise TypeError("initial_state must be a J2State")
            if initial_state.point_count != self.assembler.integration_point_count:
                raise ValueError(
                    "initial_state must carry one entry per integration point")
            state = initial_state.copy()

        schedule = resolve_load_factors(
            self.options.load_steps, self.options.load_step_exponent)
        history: list[SmallStrainNewtonIteration] = []
        committed: list[J2State] = []
        displacements: list[np.ndarray] = []
        for load_step, load_factor in enumerate(schedule, start=1):
            u, state = self._solve_load_factor(
                u, state, float(load_factor), load_step, history,
                tuple(committed), tuple(displacements))
            committed.append(state)
            displacements.append(u.copy())
        return SmallStrainNewtonResult(
            displacement_coefficients=u,
            state=state,
            load_factors=tuple(float(value) for value in schedule),
            iterations=tuple(history),
            committed_states=tuple(committed),
            committed_displacements=tuple(displacements),
        )

    def _solve_load_factor(
            self,
            u: np.ndarray,
            state_n: J2State,
            load_factor: float,
            load_step: int,
            history: list[SmallStrainNewtonIteration],
            committed_states: tuple[J2State, ...] = (),
            committed_displacements: tuple[np.ndarray, ...] = ()
            ) -> tuple[np.ndarray, J2State]:
        """Newton iterations for one load factor; commits only on success."""
        dof_f = self.constraints.free_dofs
        u_n = np.asarray(u, dtype=float).copy()
        # Prescribed values of this step are the starting iterate.
        u_trial = self._apply_constraints(u_n, load_factor)
        state_trial = state_n
        residual_norm = float("nan")
        relative_residual = float("nan")
        scale_force = 1.0
        for iteration in range(self.options.maximum_iterations+1):
            result, residual = self._evaluate(
                u_trial, u_n, state_n, load_factor)
            state_trial = result.state_trial
            residual_free = residual[dof_f]
            residual_norm = float(np.linalg.norm(residual_free))
            if iteration == 0:
                # Fix the scale for the whole step: the residual is an
                # out-of-balance force, so it is judged against the largest
                # force of the step -- the external load, or the internal
                # force when the step is displacement controlled (dead load
                # zero).  A per-iteration scale would make the recorded
                # relative residual history meaningless.
                scale_force = max(
                    1.0,
                    float(np.linalg.norm(
                        self._reference_force(load_factor)[dof_f])),
                    float(np.linalg.norm(result.internal_force[dof_f])))
            relative_residual = residual_norm/scale_force
            converged = relative_residual <= self.options.residual_tolerance
            if self.residual_callback is not None:
                self.residual_callback(SmallStrainNewtonResidual(
                    load_step, load_factor, iteration, residual_norm,
                    relative_residual, converged,
                    result.plastic_point_count))
            if converged:
                self._record_iteration(history, SmallStrainNewtonIteration(
                    load_step, load_factor, iteration, residual_norm,
                    relative_residual, 0.0, 0.0, 0.0,
                    result.plastic_point_count,
                    result.maximum_local_iterations))
                # Commit: the tentative state becomes the new committed state.
                return u_trial, state_trial
            if iteration == self.options.maximum_iterations:
                break

            tangent = self.constraints.apply_tangent(result.tangent)
            system = self.constraints.prepare_increment_system(tangent, residual)
            Δu, converged_linear = self._solve_linear(system, load_step, iteration)
            if not converged_linear:
                break
            increment_norm = float(np.linalg.norm(Δu))
            scale_u = max(
                1.0, float(np.linalg.norm(u_trial.ravel()[dof_f])))
            relative_increment = increment_norm/scale_u
            try:
                α = self._line_search(
                    u_trial, u_n, state_n, Δu, load_factor, residual_norm)
            except RuntimeError as error:
                raise SmallStrainNewtonConvergenceError(
                    f"{error} at load step {load_step} "
                    f"(factor={load_factor:g}), iteration {iteration}, "
                    f"residual={residual_norm:.6e}, "
                    f"relative residual={relative_residual:.6e}",
                    tuple(history), u_trial, state_trial,
                    (load_factor,), committed_states,
                    committed_displacements) from error
            u_trial = self._update(u_trial, Δu, α, load_factor)
            self._record_iteration(history, SmallStrainNewtonIteration(
                load_step, load_factor, iteration, residual_norm,
                relative_residual, increment_norm, relative_increment, α,
                result.plastic_point_count,
                result.maximum_local_iterations))
        raise SmallStrainNewtonConvergenceError(
            "small-strain elastoplastic Newton solve did not converge at "
            f"load step {load_step} (factor={load_factor:g}); "
            f"residual={residual_norm:.6e}, "
            f"relative residual={relative_residual:.6e}",
            tuple(history), u_trial, state_trial, (load_factor,),
            committed_states, committed_displacements)

    def _solve_linear(
            self, system: AlgebraicSystem, load_step: int,
            iteration: int) -> tuple[np.ndarray | None, bool]:
        """Solve the reduced Newton system and validate the increment."""
        try:
            algebraic = self.linear_solver.solve(system)
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            raise SmallStrainNewtonConvergenceError(
                "linearized solve failed at load step "
                f"{load_step}, iteration {iteration}: {error}",
                (), np.zeros(self.assembler.num_dofs),
                self.assembler.initial_state(), ()) from error
        if not isinstance(algebraic, AlgebraicSolveResult):
            raise TypeError(
                "linear_solver.solve must return an AlgebraicSolveResult")
        if not algebraic.converged:
            return None, False
        Δu = np.asarray(algebraic.solution, dtype=float).reshape(-1)
        if Δu.shape != (self.constraints.free_dofs.size,) \
                or not np.all(np.isfinite(Δu)):
            return None, False
        return Δu, True

    def _line_search(
            self,
            u: np.ndarray,
            u_n: np.ndarray,
            state_n: J2State,
            Δu: np.ndarray,
            load_factor: float,
            residual_norm: float) -> float:
        """Armijo backtracking on the free residual norm.

        Every trial state is re-integrated from the committed ``state_n``, so
        rejected trials leave no trace in the material history.
        """
        dof_f = self.constraints.free_dofs
        α = 1.0
        while α >= self.options.minimum_step_length:
            trial = self._update(u, Δu, α, load_factor)
            _, residual = self._evaluate(trial, u_n, state_n, load_factor)
            norm_trial = float(np.linalg.norm(residual[dof_f]))
            if norm_trial <= (1.0-self.options.armijo_coefficient*α)*residual_norm:
                return α
            α *= self.options.line_search_reduction
        raise RuntimeError("small-strain elastoplastic line search failed")


__all__ = [
    "SmallStrainNewtonConvergenceError",
    "SmallStrainNewtonIteration",
    "SmallStrainNewtonOptions",
    "SmallStrainNewtonResidual",
    "SmallStrainNewtonResult",
    "SmallStrainNewtonSolver",
    "resolve_load_factors",
]
