"""Independent load-stepped Newton solver for the spatial RKPM equations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve

from .assembly import UpdatedLagrangianRKPMAssembler


@dataclass(frozen=True)
class ULPenaltyConstraints:
    matrix: csr_matrix
    values: np.ndarray
    penalty_parameter: float

    def __post_init__(self):
        matrix = csr_matrix(self.matrix)
        values = np.asarray(self.values, dtype=float)
        if matrix.shape[0] != values.size:
            raise ValueError("penalty row count must equal values size")
        if not np.isfinite(self.penalty_parameter) or self.penalty_parameter <= 0.0:
            raise ValueError("penalty_parameter must be positive and finite")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "penalty_parameter", float(self.penalty_parameter))


@dataclass(frozen=True)
class ULNewtonOptions:
    load_steps: int = 10
    maximum_iterations: int = 35
    residual_tolerance: float = 1.0e-8
    increment_tolerance: float = 1.0e-10
    line_search_reduction: float = 0.5
    minimum_step_length: float = 1.0e-7
    armijo_coefficient: float = 1.0e-4

    def __post_init__(self):
        if self.load_steps < 1 or self.maximum_iterations < 1:
            raise ValueError("load_steps and maximum_iterations must be positive")
        if self.residual_tolerance <= 0.0 or self.increment_tolerance <= 0.0:
            raise ValueError("Newton tolerances must be positive")
        if not 0.0 < self.line_search_reduction < 1.0:
            raise ValueError("line_search_reduction must lie in (0,1)")
        if not 0.0 < self.minimum_step_length <= 1.0:
            raise ValueError("minimum_step_length must lie in (0,1]")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0,1)")


@dataclass(frozen=True)
class ULNewtonIteration:
    load_step: int
    load_factor: float
    iteration: int
    residual_norm: float
    relative_residual: float
    increment_norm: float
    step_length: float
    minimum_jacobian: float


@dataclass(frozen=True)
class ULNewtonResult:
    displacement_coefficients: np.ndarray
    iterations: tuple[ULNewtonIteration, ...]


class UpdatedLagrangianNewtonSolver:
    """Newton--Raphson solver with dead loads and optional clamp penalty."""

    def __init__(
            self, assembler: UpdatedLagrangianRKPMAssembler,
            reference_external_force: np.ndarray,
            fixed_dofs: np.ndarray | None = None,
            penalty_constraints: ULPenaltyConstraints | None = None,
            options: ULNewtonOptions | None = None,
            iteration_callback: Callable[[ULNewtonIteration], None] | None = None):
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
        self.free_dofs = np.setdiff1d(
            np.arange(assembler.num_dofs), self.fixed_dofs, assume_unique=True)
        self.penalty_constraints = penalty_constraints
        if (penalty_constraints is not None
                and penalty_constraints.matrix.shape[1] != assembler.num_dofs):
            raise ValueError("penalty constraint matrix has the wrong column count")
        self._penalty_tangent = None
        if penalty_constraints is not None:
            self._penalty_tangent = (
                penalty_constraints.penalty_parameter
                * (penalty_constraints.matrix.T @ penalty_constraints.matrix)
            ).tocsr()
        self.options = ULNewtonOptions() if options is None else options
        if iteration_callback is not None and not callable(iteration_callback):
            raise TypeError("iteration_callback must be callable")
        self.iteration_callback = iteration_callback

    def _record_iteration(self, history, item):
        history.append(item)
        if self.iteration_callback is not None:
            self.iteration_callback(item)

    def solve(
            self, initial_coefficients: np.ndarray | None = None,
            final_load_factor: float = 1.0) -> ULNewtonResult:
        if not 0.0 < final_load_factor <= 1.0:
            raise ValueError("final_load_factor must lie in (0,1]")
        if initial_coefficients is None:
            displacement = np.zeros((
                self.assembler.num_nodes, self.assembler.dimension))
        else:
            displacement = np.asarray(initial_coefficients, dtype=float).copy()
            if displacement.shape != (
                    self.assembler.num_nodes, self.assembler.dimension):
                raise ValueError("initial coefficients have an invalid shape")
        history: list[ULNewtonIteration] = []
        for load_step in range(1, self.options.load_steps+1):
            load_factor = final_load_factor*load_step/self.options.load_steps
            displacement = self._solve_load_factor(
                displacement, load_factor, load_step, history)
        return ULNewtonResult(displacement, tuple(history))

    def _solve_load_factor(self, displacement, load_factor, load_step, history):
        force = load_factor*self.reference_external_force
        vector = displacement.ravel()
        vector[self.fixed_dofs] = 0.0
        displacement = vector.reshape(displacement.shape)
        for iteration in range(self.options.maximum_iterations+1):
            state = self.assembler.assemble(
                displacement, external_force=force, need_tangent=False)
            residual = state.residual
            if self.penalty_constraints is not None:
                penalty_residual = self._penalty_residual(
                    displacement.ravel(), load_factor)
                residual = residual+penalty_residual
            reduced = residual[self.free_dofs]
            residual_norm = float(np.linalg.norm(reduced))
            force_scale = max(1.0, float(np.linalg.norm(force[self.free_dofs])))
            relative_residual = residual_norm/force_scale
            if relative_residual <= self.options.residual_tolerance:
                self._record_iteration(history, ULNewtonIteration(
                    load_step, load_factor, iteration, residual_norm,
                    relative_residual, 0.0, 0.0, state.minimum_jacobian))
                return displacement
            if iteration == self.options.maximum_iterations:
                break
            tangent_state = self.assembler.assemble(
                displacement, external_force=force, need_tangent=True)
            tangent = tangent_state.tangent
            if self._penalty_tangent is not None:
                tangent = tangent+self._penalty_tangent
            increment = self._linear_increment(tangent, reduced)
            scale = max(1.0, float(np.linalg.norm(displacement.ravel()[self.free_dofs])))
            relative_increment = float(np.linalg.norm(increment))/scale
            step_length = self._line_search(
                displacement, increment, load_factor, residual_norm)
            vector = displacement.ravel()
            vector[self.free_dofs] += step_length*increment
            vector[self.fixed_dofs] = 0.0
            displacement = vector.reshape(displacement.shape)
            self._record_iteration(history, ULNewtonIteration(
                load_step, load_factor, iteration, residual_norm,
                relative_residual, relative_increment, step_length,
                state.minimum_jacobian))
            if (relative_increment <= self.options.increment_tolerance
                    and relative_residual <= 10.0*self.options.residual_tolerance):
                continue
        raise RuntimeError(
            f"updated-Lagrangian Newton solve did not converge at load step "
            f"{load_step} (factor={load_factor:g}); residual={residual_norm:.6e}, "
            f"relative={relative_residual:.6e}, minimum J={state.minimum_jacobian:.6e}")

    def _penalty_residual(self, displacement, load_factor):
        penalty = self.penalty_constraints
        error = penalty.matrix @ displacement-load_factor*penalty.values
        residual = penalty.penalty_parameter*(penalty.matrix.T @ error)
        return np.asarray(residual).ravel()

    def _linear_increment(self, tangent, residual):
        stiffness = tangent[self.free_dofs][:, self.free_dofs]
        diagonal = np.abs(stiffness.diagonal())
        floor = np.finfo(float).eps*max(1.0, float(diagonal.max()))
        inverse_sqrt = 1.0/np.sqrt(np.maximum(diagonal, floor))
        scaling = diags(inverse_sqrt, format="csr")
        equilibrated = scaling @ stiffness @ scaling
        scaled = spsolve(equilibrated, -inverse_sqrt*residual)
        if not np.all(np.isfinite(scaled)):
            raise RuntimeError("linearized updated-Lagrangian system is singular")
        return inverse_sqrt*np.asarray(scaled)

    def _line_search(self, displacement, increment, load_factor, base_norm):
        force = load_factor*self.reference_external_force
        base_vector = displacement.ravel()
        step_length = 1.0
        while step_length >= self.options.minimum_step_length:
            trial_vector = base_vector.copy()
            trial_vector[self.free_dofs] += step_length*increment
            trial_vector[self.fixed_dofs] = 0.0
            trial = trial_vector.reshape(displacement.shape)
            try:
                state = self.assembler.assemble(
                    trial, external_force=force, need_tangent=False)
            except (ValueError, np.linalg.LinAlgError):
                step_length *= self.options.line_search_reduction
                continue
            residual = state.residual
            if self.penalty_constraints is not None:
                penalty_residual = self._penalty_residual(
                    trial_vector, load_factor)
                residual = residual+penalty_residual
            trial_norm = float(np.linalg.norm(residual[self.free_dofs]))
            if trial_norm <= (
                    1.0-self.options.armijo_coefficient*step_length)*base_norm:
                return step_length
            step_length *= self.options.line_search_reduction
        raise RuntimeError("updated-Lagrangian line search failed")
