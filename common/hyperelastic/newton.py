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

from .assembly import TotalLagrangianRKPMAssembler


@dataclass(frozen=True)
class LinearConstraints:
    """Load-proportional constraints ``matrix @ d = load_factor * values``."""

    matrix: csr_matrix
    values: np.ndarray

    def __post_init__(self):
        matrix = csr_matrix(self.matrix)
        values = np.asarray(self.values, dtype=float)
        if matrix.shape[0] != values.size:
            raise ValueError("constraint row count must equal the values size")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class PenaltyConstraints:
    """Load-proportional constraints enforced by a quadratic penalty.

    ``alpha_p = penalty_parameter`` is the penalty stiffness; larger values
    enforce ``C u = lambda bar(u)`` more accurately at the price of a worse
    condition number.
    """

    matrix: csr_matrix
    values: np.ndarray
    penalty_parameter: float

    def __post_init__(self):
        matrix = csr_matrix(self.matrix)
        values = np.asarray(self.values, dtype=float)
        if matrix.shape[0] != values.size:
            raise ValueError("penalty constraint row count must equal values size")
        if not np.isfinite(self.penalty_parameter) or self.penalty_parameter <= 0:
            raise ValueError("penalty_parameter must be positive and finite")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "penalty_parameter", float(self.penalty_parameter))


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
            displacement = np.zeros((
                self.assembler.num_nodes, self.assembler.dimension))
        else:
            displacement = np.asarray(initial_coefficients, dtype=float).copy()
            if displacement.shape != (
                    self.assembler.num_nodes, self.assembler.dimension):
                raise ValueError("initial coefficients have an invalid shape")
        constraint_count = 0 if self.constraints is None else self.constraints.matrix.shape[0]
        multipliers = np.zeros(constraint_count)
        history: list[NewtonIteration] = []
        converged_displacements: list[np.ndarray] = []
        converged_multipliers: list[np.ndarray] = []
        converged_factors: list[float] = []

        for load_step in range(1, self.options.load_steps+1):
            load_factor = (
                load_step/self.options.load_steps
            )**self.options.load_step_exponent
            if self.options.use_secant_predictor and converged_factors:
                previous_factor = converged_factors[-1]
                if len(converged_factors) >= 2:
                    older_factor = converged_factors[-2]
                    ratio = ((load_factor-previous_factor)
                             /(previous_factor-older_factor))
                    displacement = (
                        converged_displacements[-1]
                        + ratio*(converged_displacements[-1]
                                 - converged_displacements[-2]))
                    multipliers = (
                        converged_multipliers[-1]
                        + ratio*(converged_multipliers[-1]
                                 - converged_multipliers[-2]))
                else:
                    ratio = load_factor/previous_factor
                    displacement = ratio*converged_displacements[-1]
                    multipliers = ratio*converged_multipliers[-1]
            vector = displacement.ravel()
            vector[self.fixed_dofs] = load_factor*self.fixed_values
            displacement = vector.reshape(displacement.shape)
            converged = False

            for iteration in range(self.options.maximum_iterations+1):
                state = self.assembler.assemble(
                    displacement,
                    external_force=load_factor*self.reference_external_force,
                    need_tangent=True)
                tangent = state.tangent
                residual = state.residual
                if self.penalty_constraints is not None:
                    penalty_residual, penalty_tangent = self._penalty_terms(
                        displacement.ravel(), load_factor)
                    residual = residual+penalty_residual
                    tangent = tangent+penalty_tangent
                equilibrium, constraint_residual = self._reduced_residual(
                    residual, displacement.ravel(), multipliers, load_factor)
                combined = np.concatenate([equilibrium, constraint_residual])
                residual_norm = float(np.linalg.norm(combined))
                force_scale = max(
                    1.0,
                    float(np.linalg.norm(
                        load_factor*self.reference_external_force[self.free_dofs])))
                relative_residual = residual_norm/force_scale
                if relative_residual <= self.options.residual_tolerance:
                    history.append(NewtonIteration(
                        load_step, load_factor, iteration, residual_norm,
                        relative_residual, 0.0, 0.0, state.minimum_jacobian))
                    converged = True
                    break
                if iteration == self.options.maximum_iterations:
                    break

                increment, multiplier_increment = self._linear_increment(
                    tangent, combined)
                increment_norm = float(np.linalg.norm(increment))
                displacement_scale = max(
                    1.0, float(np.linalg.norm(displacement.ravel()[self.free_dofs])))
                relative_increment = increment_norm/displacement_scale
                try:
                    step_length = self._line_search(
                        displacement, multipliers, increment, multiplier_increment,
                        load_factor, residual_norm)
                except RuntimeError as error:
                    raise RuntimeError(
                        f"Newton line search failed at load step {load_step} "
                        f"(factor={load_factor:.12g}), iteration {iteration}, "
                        f"residual={residual_norm:.6e}") from error
                vector = displacement.ravel()
                vector[self.free_dofs] += step_length*increment
                vector[self.fixed_dofs] = load_factor*self.fixed_values
                displacement = vector.reshape(displacement.shape)
                multipliers += step_length*multiplier_increment
                history.append(NewtonIteration(
                    load_step, load_factor, iteration, residual_norm,
                    relative_residual, relative_increment, step_length,
                    state.minimum_jacobian))

                if (relative_increment <= self.options.increment_tolerance
                        and relative_residual <= 10.0*self.options.residual_tolerance):
                    # Re-evaluate at the updated state before declaring success.
                    continue

            if not converged:
                raise RuntimeError(
                    f"Newton solve did not converge at load step {load_step} "
                    f"(factor={load_factor:g}); last residual="
                    f"{residual_norm:.6e}, relative={relative_residual:.6e}, "
                    f"minimum J={state.minimum_jacobian:.6e}")
            converged_displacements.append(displacement.copy())
            converged_multipliers.append(multipliers.copy())
            converged_factors.append(load_factor)
        return NewtonResult(displacement, multipliers, tuple(history))

    def _reduced_residual(self, residual, displacement, multipliers, load_factor):
        """Residual on the free DOFs, optionally augmented by multipliers.

        Without constraints: ``R_free``.  With ``C u = lambda bar(u)``: the
        equilibrium block gains ``C^T lambda`` and the constraint residual
        ``C u - lambda bar(u)`` is appended, forming the saddle-point
        residual ``[R_free + C^T lambda; C u - lambda bar(u)]``.
        """
        equilibrium = residual[self.free_dofs].copy()
        if self.constraints is None:
            return equilibrium, np.zeros(0)
        constraint = self.constraints.matrix
        equilibrium += constraint[:, self.free_dofs].T @ multipliers
        constraint_residual = constraint @ displacement-load_factor*self.constraints.values
        return equilibrium, np.asarray(constraint_residual).ravel()

    def _penalty_terms(self, displacement, load_factor):
        """Penalty residual and tangent ``alpha_p C^T C`` (see module docstring)."""
        penalty = self.penalty_constraints
        error = penalty.matrix @ displacement-load_factor*penalty.values
        residual = penalty.penalty_parameter*(penalty.matrix.T @ error)
        tangent = penalty.penalty_parameter*(penalty.matrix.T @ penalty.matrix)
        return np.asarray(residual).ravel(), tangent.tocsr()

    def _linear_increment(self, tangent, combined_residual):
        """Solve the linearized Newton system for the increment.

        Without constraints the free block is solved after a symmetric Jacobi
        equilibration (``S = diag(|K_ii|^{-1/2})``, ``K_e = S K S``) which
        only rescales the equations and greatly improves conditioning when
        ``kappa/mu`` is large.  With multiplier constraints the saddle-point
        system of the module docstring is solved directly.
        """
        stiffness = tangent[self.free_dofs][:, self.free_dofs]
        if self.constraints is None:
            # Symmetric Jacobi equilibration is essential when the bulk and
            # shear moduli are separated by several orders of magnitude.  It
            # changes only the numerical scaling, not the Newton equation.
            diagonal = np.abs(stiffness.diagonal())
            floor = np.finfo(float).eps*max(1.0, float(diagonal.max()))
            inverse_sqrt = 1.0/np.sqrt(np.maximum(diagonal, floor))
            scaling = diags(inverse_sqrt, format="csr")
            equilibrated = scaling @ stiffness @ scaling
            scaled_residual = inverse_sqrt*combined_residual
            scaled_increment = np.asarray(
                spsolve(equilibrated, -scaled_residual))
            return inverse_sqrt*scaled_increment, np.zeros(0)
        constraint_free = self.constraints.matrix[:, self.free_dofs]
        saddle = bmat([
            [stiffness, constraint_free.T],
            [constraint_free, None],
        ], format="csr")
        solution = np.asarray(spsolve(saddle, -combined_residual))
        return solution[:self.free_dofs.size], solution[self.free_dofs.size:]

    def _line_search(
            self, displacement, multipliers, increment, multiplier_increment,
            load_factor, base_norm):
        """Armijo backtracking on the residual norm.

        Accept the step ``alpha`` once
        ``||R(u + alpha du, lambda)|| <= (1 - c*alpha) ||R(u, lambda)||``
        with Armijo coefficient ``c``; halve ``alpha`` otherwise.  Trial
        states that produce an invalid configuration (``det(F) <= 0``) are
        also rejected and halved.
        """
        step_length = 1.0
        base_vector = displacement.ravel()
        while step_length >= self.options.minimum_step_length:
            trial_vector = base_vector.copy()
            trial_vector[self.free_dofs] += step_length*increment
            trial_vector[self.fixed_dofs] = load_factor*self.fixed_values
            trial_displacement = trial_vector.reshape(displacement.shape)
            trial_multipliers = multipliers+step_length*multiplier_increment
            try:
                state = self.assembler.assemble(
                    trial_displacement,
                    external_force=load_factor*self.reference_external_force,
                    need_tangent=False)
            except (ValueError, np.linalg.LinAlgError):
                step_length *= self.options.line_search_reduction
                continue
            residual = state.residual
            if self.penalty_constraints is not None:
                penalty_residual, _ = self._penalty_terms(trial_vector, load_factor)
                residual = residual+penalty_residual
            equilibrium, constraint_residual = self._reduced_residual(
                residual, trial_vector, trial_multipliers, load_factor)
            trial_norm = float(np.linalg.norm(
                np.concatenate([equilibrium, constraint_residual])))
            if trial_norm <= (1.0-self.options.armijo_coefficient*step_length)*base_norm:
                return step_length
            step_length *= self.options.line_search_reduction
        raise RuntimeError("Newton line search failed to find an admissible step")
