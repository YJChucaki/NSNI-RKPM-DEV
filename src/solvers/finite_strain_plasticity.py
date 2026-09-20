"""Load continuation Newton solver for finite-strain plastic RKPM."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from assemble.finite_strain_plasticity import FiniteStrainAssemblyResult
from materials.finite_strain_contracts import (
    FiniteStrainJ2State,
    FiniteStrainMaterialIntegrationError,
    FiniteStrainNewtonConvergenceError,
    InvalidDeformationError,
)
from .constraints import NonlinearConstraintHandler
from .linear import AlgebraicSolveResult, LinearSystemSolver


@dataclass(frozen=True)
class FiniteStrainExternalLoad:
    force: np.ndarray
    tangent: csr_matrix | None

    def __post_init__(self) -> None:
        force = np.asarray(self.force, dtype=float).reshape(-1)
        if not np.all(np.isfinite(force)):
            raise ValueError("external force must be finite")
        object.__setattr__(self, "force", force.copy())
        if self.tangent is not None:
            tangent = csr_matrix(self.tangent)
            if tangent.shape != (force.size, force.size):
                raise ValueError("external tangent has the wrong shape")
            if tangent.data.size and not np.all(np.isfinite(tangent.data)):
                raise ValueError("external tangent must be finite")
            object.__setattr__(self, "tangent", tangent)


ExternalLoad = Callable[
    [np.ndarray, float, bool], FiniteStrainExternalLoad]


def _readonly(value, *, dtype=float):
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


def dead_external_load(reference_force: np.ndarray) -> ExternalLoad:
    """Build the V1 load callback ``f_ext(s)=s*f_reference``."""
    force = np.asarray(reference_force, dtype=float).reshape(-1).copy()
    if not np.all(np.isfinite(force)):
        raise ValueError("reference_force must be finite")
    zero_tangent = csr_matrix((force.size, force.size))

    def callback(coefficients: np.ndarray, path_parameter: float,
                 need_tangent: bool) -> FiniteStrainExternalLoad:
        del coefficients
        return FiniteStrainExternalLoad(
            float(path_parameter)*force,
            zero_tangent if need_tangent else None)

    return callback


@dataclass(frozen=True)
class FiniteStrainNewtonOptions:
    maximum_iterations: int = 30
    residual_relative_tolerance: float = 1.0e-8
    residual_absolute_tolerance: float = 1.0e-10
    force_scale: float = 1.0
    line_search_reduction: float = 0.5
    armijo_coefficient: float = 1.0e-4
    minimum_line_search_length: float = 1.0e-6
    cutback_factor: float = 0.5
    minimum_path_increment: float = 1.0e-6
    maximum_cutbacks: int = 12

    def __post_init__(self) -> None:
        if (not isinstance(self.maximum_iterations, (int, np.integer))
                or self.maximum_iterations < 1):
            raise ValueError("maximum_iterations must be a positive integer")
        if (not isinstance(self.maximum_cutbacks, (int, np.integer))
                or self.maximum_cutbacks < 0):
            raise ValueError("maximum_cutbacks must be a non-negative integer")
        scalar_values = (
            self.residual_relative_tolerance,
            self.residual_absolute_tolerance,
            self.force_scale,
            self.line_search_reduction,
            self.armijo_coefficient,
            self.minimum_line_search_length,
            self.cutback_factor,
            self.minimum_path_increment,
        )
        if not np.all(np.isfinite(scalar_values)):
            raise ValueError("Newton options must be finite")
        if (self.residual_relative_tolerance <= 0.0
                or self.residual_absolute_tolerance <= 0.0
                or self.force_scale <= 0.0):
            raise ValueError("residual tolerances and force_scale must be positive")
        if not 0.0 < self.line_search_reduction < 1.0:
            raise ValueError("line_search_reduction must lie in (0,1)")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0,1)")
        if not 0.0 < self.minimum_line_search_length <= 1.0:
            raise ValueError("minimum_line_search_length must lie in (0,1]")
        if not 0.0 < self.cutback_factor < 1.0:
            raise ValueError("cutback_factor must lie in (0,1)")
        if self.minimum_path_increment <= 0.0:
            raise ValueError("minimum_path_increment must be positive")


@dataclass(frozen=True)
class FiniteStrainNewtonIteration:
    attempt_id: int
    accepted_step_index: int
    path_parameter: float
    iteration: int
    residual_norm: float
    relative_residual: float
    increment_norm: float
    line_search_length: float
    minimum_jacobian: float
    plastic_point_count: int
    maximum_local_iterations: int


@dataclass(frozen=True)
class FiniteStrainFailureAttempt:
    attempt_id: int
    base_path_parameter: float
    attempted_path_parameter: float
    cutback_count: int
    reason: str


@dataclass(frozen=True)
class FiniteStrainCommittedStep:
    path_parameter: float
    coefficients: np.ndarray
    state: FiniteStrainJ2State
    active_point_ids: np.ndarray
    deformation_gradients: np.ndarray
    cauchy: np.ndarray
    plastic_increment: np.ndarray
    physical_residual: np.ndarray
    constraint_residual: np.ndarray

    def __post_init__(self) -> None:
        if not np.isfinite(self.path_parameter) or not 0.0 <= self.path_parameter <= 1.0:
            raise ValueError("path_parameter must be finite and lie in [0,1]")
        if not isinstance(self.state, FiniteStrainJ2State):
            raise TypeError("state must be a FiniteStrainJ2State")
        coefficients = np.asarray(self.coefficients, dtype=float)
        active = np.asarray(self.active_point_ids, dtype=int).reshape(-1)
        gradients = np.asarray(self.deformation_gradients, dtype=float)
        cauchy = np.asarray(self.cauchy, dtype=float)
        plastic = np.asarray(self.plastic_increment, dtype=float).reshape(-1)
        physical = np.asarray(self.physical_residual, dtype=float).reshape(-1)
        constraint = np.asarray(self.constraint_residual, dtype=float).reshape(-1)
        if coefficients.ndim != 2 or not np.all(np.isfinite(coefficients)):
            raise ValueError("coefficients must be a finite two-dimensional array")
        if (np.unique(active).size != active.size or np.any(active < 0)
                or np.any(active >= self.state.point_count)):
            raise ValueError("active_point_ids are invalid for the material state")
        if gradients.shape != (active.size, 3, 3):
            raise ValueError("deformation_gradients have the wrong shape")
        if cauchy.shape != gradients.shape or plastic.shape != (active.size,):
            raise ValueError("committed material fields have the wrong shape")
        if physical.shape != (coefficients.size,) or constraint.shape != physical.shape:
            raise ValueError("committed residual vectors have the wrong shape")
        if not all(np.all(np.isfinite(value)) for value in (
                gradients, cauchy, plastic, physical, constraint)):
            raise ValueError("committed step arrays must be finite")
        object.__setattr__(self, "coefficients", _readonly(coefficients))
        object.__setattr__(self, "active_point_ids",
                           _readonly(active, dtype=int))
        object.__setattr__(self, "deformation_gradients",
                           _readonly(gradients))
        object.__setattr__(self, "cauchy", _readonly(cauchy))
        object.__setattr__(self, "plastic_increment",
                           _readonly(plastic))
        object.__setattr__(self, "physical_residual",
                           _readonly(physical))
        object.__setattr__(self, "constraint_residual",
                           _readonly(constraint))


@dataclass(frozen=True)
class FiniteStrainNewtonResult:
    committed_step: FiniteStrainCommittedStep
    accepted_steps: tuple[FiniteStrainCommittedStep, ...]
    iterations: tuple[FiniteStrainNewtonIteration, ...]
    rejected_attempts: tuple[FiniteStrainFailureAttempt, ...]


class FiniteStrainPlasticityNewtonSolver:
    """State-safe Newton load continuation for a finite-strain assembler."""

    def __init__(
            self, assembler, *,
            constraints: NonlinearConstraintHandler,
            external_load: ExternalLoad,
            options: FiniteStrainNewtonOptions,
            linear_solver: object | None = None,
            iteration_callback: Callable[[FiniteStrainNewtonIteration], None] | None = None,
            accepted_step_callback: Callable[[FiniteStrainCommittedStep], None] | None = None):
        if not all(callable(getattr(assembler, name, None))
                   for name in ("assemble", "initial_state")):
            raise TypeError("assembler must implement the finite-strain assembler contract")
        if not isinstance(constraints, NonlinearConstraintHandler):
            raise TypeError("constraints must be a NonlinearConstraintHandler")
        if constraints.size != assembler.num_dofs:
            raise ValueError("constraints have the wrong system size")
        if not callable(external_load):
            raise TypeError("external_load must be callable")
        if not isinstance(options, FiniteStrainNewtonOptions):
            raise TypeError("options must be FiniteStrainNewtonOptions")
        if linear_solver is None:
            linear_solver = LinearSystemSolver(equilibrate=True)
        if not callable(getattr(linear_solver, "solve", None)):
            raise TypeError("linear_solver must provide solve")
        self.assembler = assembler
        self.constraints = constraints
        self.external_load = external_load
        self.options = options
        self.linear_solver = linear_solver
        self.iteration_callback = iteration_callback
        self.accepted_step_callback = accepted_step_callback

    def _external(
            self, coefficients: np.ndarray, path_parameter: float,
            need_tangent: bool) -> FiniteStrainExternalLoad:
        result = self.external_load(coefficients, path_parameter, need_tangent)
        if not isinstance(result, FiniteStrainExternalLoad):
            raise TypeError("external_load must return FiniteStrainExternalLoad")
        if result.force.size != self.assembler.num_dofs:
            raise ValueError("external force has the wrong size")
        if need_tangent and result.tangent is None:
            raise ValueError("external load must return tangent when requested")
        return result

    def _evaluate(
            self, coefficients: np.ndarray, state_n: FiniteStrainJ2State,
            path_parameter: float, *, need_tangent: bool
            ) -> tuple[FiniteStrainAssemblyResult, FiniteStrainExternalLoad, np.ndarray]:
        assembly = self.assembler.assemble(
            coefficients, state_n, need_tangent=need_tangent)
        external = self._external(coefficients, path_parameter, need_tangent)
        residual = assembly.internal_force-external.force
        residual = self.constraints.apply_residual(
            residual, coefficients.reshape(-1), path_parameter)
        return assembly, external, residual

    def _make_step(
            self, coefficients: np.ndarray, assembly: FiniteStrainAssemblyResult,
            external: FiniteStrainExternalLoad,
            path_parameter: float) -> FiniteStrainCommittedStep:
        penalty = self.constraints.penalty_constraints
        penalty_residual = (np.zeros(self.assembler.num_dofs)
                            if penalty is None else penalty.residual(
                                coefficients.reshape(-1), path_parameter))
        return FiniteStrainCommittedStep(
            path_parameter=path_parameter,
            coefficients=coefficients,
            state=assembly.state_trial,
            active_point_ids=assembly.active_point_ids,
            deformation_gradients=assembly.deformation_gradients,
            cauchy=assembly.material_response.cauchy,
            plastic_increment=assembly.material_response.plastic_increment,
            physical_residual=assembly.internal_force-external.force,
            constraint_residual=penalty_residual,
        )

    def _initial_step(self) -> FiniteStrainCommittedStep:
        u = np.zeros((self.assembler.num_nodes, self.assembler.dimension))
        u = self.constraints.apply_prescribed_values(u, 0.0)
        if np.any(u != 0.0):
            raise ValueError(
                "non-zero path-zero constraints require a validated initial_step")
        state = self.assembler.initial_state()
        assembly, external, residual = self._evaluate(
            u, state, 0.0, need_tangent=False)
        free = self.constraints.free_dofs
        scale = max(
            self.options.force_scale,
            float(np.linalg.norm(external.force[free])),
            float(np.linalg.norm(assembly.internal_force[free])),
        )
        tolerance = (self.options.residual_absolute_tolerance
                     +self.options.residual_relative_tolerance*scale)
        if float(np.linalg.norm(residual[free])) > tolerance:
            raise ValueError("path-zero state is not in equilibrium")
        if np.any(assembly.material_response.plastic_increment != 0.0):
            raise ValueError("path-zero state must not create plastic history")
        return self._make_step(u, assembly, external, 0.0)

    def solve(
            self, path_points: np.ndarray, *,
            initial_step: FiniteStrainCommittedStep | None = None
            ) -> FiniteStrainNewtonResult:
        points = np.asarray(path_points, dtype=float).reshape(-1)
        if points.size == 0 or not np.all(np.isfinite(points)):
            raise ValueError("path_points must be a non-empty finite vector")
        if np.any(points <= 0.0) or np.any(points > 1.0) or np.any(np.diff(points) <= 0.0):
            raise ValueError("path_points must be strictly increasing in (0,1]")
        base = initial_step if initial_step is not None else self._initial_step()
        expected_shape = (self.assembler.num_nodes, self.assembler.dimension)
        if base.coefficients.shape != expected_shape:
            raise ValueError("initial_step coefficients have the wrong shape")
        if base.state.point_count != self.assembler.num_points:
            raise ValueError("initial_step state has the wrong point count")
        if not 0.0 <= base.path_parameter < points[0]:
            raise ValueError("initial_step path must precede path_points")
        accepted: list[FiniteStrainCommittedStep] = [base]
        iterations: list[FiniteStrainNewtonIteration] = []
        rejected: list[FiniteStrainFailureAttempt] = []
        attempt_id = 0
        accepted_index = 1
        for requested in points:
            target = float(requested)
            cutbacks = 0
            while requested > base.path_parameter + 1.0e-14:
                attempt_id += 1
                try:
                    candidate = self._solve_attempt(
                        base, target, attempt_id, accepted_index, iterations)
                except (InvalidDeformationError,
                        FiniteStrainMaterialIntegrationError,
                        FiniteStrainNewtonConvergenceError,
                        np.linalg.LinAlgError) as error:
                    rejected.append(FiniteStrainFailureAttempt(
                        attempt_id, base.path_parameter, target, cutbacks,
                        str(error)))
                    cutbacks += 1
                    span = target-base.path_parameter
                    if (cutbacks > self.options.maximum_cutbacks
                            or span*self.options.cutback_factor
                            < self.options.minimum_path_increment):
                        failure = FiniteStrainNewtonConvergenceError(
                            f"finite-strain solve failed at path {target:g}: {error}")
                        failure.committed_step = base
                        failure.iterations = tuple(iterations)
                        failure.rejected_attempts = tuple(rejected)
                        raise failure from error
                    target = base.path_parameter+span*self.options.cutback_factor
                    continue
                base = candidate
                accepted.append(base)
                accepted_index += 1
                if self.accepted_step_callback is not None:
                    self.accepted_step_callback(base)
                target = float(requested)
                cutbacks = 0
        return FiniteStrainNewtonResult(
            committed_step=base, accepted_steps=tuple(accepted),
            iterations=tuple(iterations), rejected_attempts=tuple(rejected))

    def _solve_attempt(
            self, base: FiniteStrainCommittedStep, target: float,
            attempt_id: int, accepted_index: int,
            records: list[FiniteStrainNewtonIteration]
            ) -> FiniteStrainCommittedStep:
        u_base = base.coefficients.copy()
        u = self.constraints.apply_prescribed_values(u_base, target)
        free = self.constraints.free_dofs
        scale = None
        for iteration in range(self.options.maximum_iterations+1):
            assembly, external, residual = self._evaluate(
                u, base.state, target, need_tangent=False)
            free_residual = residual[free]
            norm = float(np.linalg.norm(free_residual))
            if scale is None:
                scale = max(
                    self.options.force_scale,
                    float(np.linalg.norm(external.force[free])),
                    float(np.linalg.norm(assembly.internal_force[free])),
                )
            relative = norm/scale
            converged = norm <= (
                self.options.residual_absolute_tolerance
                + self.options.residual_relative_tolerance*scale)
            record = FiniteStrainNewtonIteration(
                attempt_id, accepted_index, target, iteration, norm, relative,
                0.0, 0.0, assembly.minimum_jacobian,
                assembly.plastic_point_count,
                int(np.max(assembly.material_response.local_iterations, initial=0)))
            records.append(record)
            if converged:
                if self.iteration_callback is not None:
                    self.iteration_callback(record)
                return self._make_step(u, assembly, external, target)
            if iteration >= self.options.maximum_iterations:
                raise FiniteStrainNewtonConvergenceError(
                    f"Newton did not converge at path {target:g}; residual={norm:.6e}")
            assembly, external, residual = self._evaluate(
                u, base.state, target, need_tangent=True)
            if assembly.tangent is None or external.tangent is None:
                raise ValueError("tangent was not supplied by the assembly/load")
            tangent = self.constraints.apply_tangent(
                assembly.tangent-external.tangent)
            system = self.constraints.prepare_increment_system(tangent, residual)
            linear = self.linear_solver.solve(system)
            if not isinstance(linear, AlgebraicSolveResult) or not linear.converged:
                raise np.linalg.LinAlgError("linear Newton solve did not converge")
            delta = np.asarray(linear.solution, dtype=float).reshape(-1)
            alpha = 1.0
            accepted_length = None
            while alpha >= self.options.minimum_line_search_length:
                trial = self.constraints.update(u, delta, alpha, target)
                try:
                    _, _, trial_residual = self._evaluate(
                        trial, base.state, target, need_tangent=False)
                except (InvalidDeformationError,
                        FiniteStrainMaterialIntegrationError):
                    alpha *= self.options.line_search_reduction
                    continue
                trial_norm = float(np.linalg.norm(trial_residual[free]))
                if trial_norm <= (1.0-self.options.armijo_coefficient*alpha)*norm:
                    accepted_length = alpha
                    u = trial
                    break
                alpha *= self.options.line_search_reduction
            if accepted_length is None:
                raise FiniteStrainNewtonConvergenceError(
                    "finite-strain line search failed")
            record = FiniteStrainNewtonIteration(
                record.attempt_id, record.accepted_step_index,
                record.path_parameter, record.iteration, record.residual_norm,
                record.relative_residual, float(np.linalg.norm(delta)),
                accepted_length, record.minimum_jacobian,
                record.plastic_point_count, record.maximum_local_iterations)
            records[-1] = record
            if self.iteration_callback is not None:
                self.iteration_callback(record)
        raise AssertionError("unreachable Newton loop")


__all__ = [
    "FiniteStrainCommittedStep",
    "FiniteStrainExternalLoad",
    "FiniteStrainFailureAttempt",
    "FiniteStrainNewtonConvergenceError",
    "FiniteStrainNewtonIteration",
    "FiniteStrainNewtonOptions",
    "FiniteStrainNewtonResult",
    "FiniteStrainPlasticityNewtonSolver",
    "dead_external_load",
]
