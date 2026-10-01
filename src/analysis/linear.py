"""Unified orchestration for solver-neutral linear analyses."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from approximation.base import Approximation
from approximation.result import ApproximationEvaluation
from approximation.meshfree.geometry import RkpmApproximationData
from assemble.result import LinearSystem
from core.model import ComputationalModel
from integration.quadrature import resolve_quadrature
from solvers.constraints import (
    FixedDofConstraints,
    LinearSolveResult,
    PenaltyConstraints,
    build_direct_dof_constraints,
    build_rkpm_dirichlet_constraints,
    merge_fixed_dof_constraints,
    prepare_linear_system,
    recover_linear_solution,
)
from solvers.linear import LinearSystemSolver


AssemblyCallable = Callable[
    [ComputationalModel, ApproximationEvaluation], LinearSystem]


@dataclass(frozen=True)
class LinearAnalysisOptions:
    """Field and boundary-enforcement settings for a linear analysis."""

    field_dimension: int | None = None
    boundary_enforcement: str = "lagrange"
    penalty_parameter: float | None = None

    def __post_init__(self) -> None:
        if self.field_dimension is not None and self.field_dimension < 1:
            raise ValueError("field_dimension must be positive")
        if self.boundary_enforcement not in (
                "lagrange", "penalty", "direct", "none"):
            raise ValueError(
                "boundary_enforcement must be lagrange, penalty, direct, or none")
        if self.boundary_enforcement == "penalty":
            if (self.penalty_parameter is None
                    or not np.isfinite(self.penalty_parameter)
                    or self.penalty_parameter <= 0.0):
                raise ValueError(
                    "positive penalty_parameter is required for penalty enforcement")


@dataclass(frozen=True)
class LinearAnalysisResult:
    """All typed products of one approximation/assembly/solve pipeline."""

    model: ComputationalModel
    approximation: ApproximationEvaluation
    system: LinearSystem
    solution: LinearSolveResult
    field_dimension: int
    boundary_approximation: ApproximationEvaluation | None = None

    @property
    def coefficient_field(self) -> np.ndarray:
        """Coefficient field reshaped as ``(model nodes, field components)``."""
        return self.solution.coefficients.reshape(
            self.model.number_of_nodes, self.field_dimension)

    @property
    def field(self) -> np.ndarray:
        """Compatibility alias for coefficient_field, not reconstructed displacement."""
        return self.coefficient_field

    @property
    def reaction_field(self) -> np.ndarray:
        """Return ``K u - f`` by node; free-DOF entries are solver residuals."""
        return self.solution.equilibrium_residual.reshape(
            self.model.number_of_nodes, self.field_dimension)


class LinearAnalysis:
    """Apply boundary constraints and solve a linear discrete system.

    ``solve`` is the explicit entry point for callers that already computed an
    approximation and assembled the system.  ``run`` provides the same typed
    approximation/assembly callback pipeline in one call.
    """

    def __init__(
            self,
            model: ComputationalModel,
            approximation: Approximation | None = None,
            assemble: AssemblyCallable | None = None,
            *,
            solver: LinearSystemSolver | None = None,
            options: LinearAnalysisOptions | None = None,
            fixed: FixedDofConstraints | None = None,
            evaluation_points: np.ndarray | None = None):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if (approximation is None) != (assemble is None):
            raise ValueError(
                "approximation and assemble must be provided together")
        if (approximation is not None
                and not callable(getattr(approximation, "evaluate", None))):
            raise TypeError("approximation must provide evaluate(model, points)")
        if assemble is not None and not callable(assemble):
            raise TypeError("assemble must be callable")
        if solver is not None and not isinstance(solver, LinearSystemSolver):
            raise TypeError("solver must be a LinearSystemSolver")
        if options is not None and not isinstance(options, LinearAnalysisOptions):
            raise TypeError("options must be LinearAnalysisOptions")
        if fixed is not None and not isinstance(fixed, FixedDofConstraints):
            raise TypeError("fixed must be FixedDofConstraints")
        self.model = model
        self.approximation_method = approximation
        self.assemble = assemble
        self.solver = LinearSystemSolver() if solver is None else solver
        self.options = LinearAnalysisOptions() if options is None else options
        self.fixed = fixed
        self.evaluation_points = evaluation_points

    def run(self) -> LinearAnalysisResult:
        """Evaluate the approximation, assemble, constrain, and solve."""
        if self.approximation_method is None or self.assemble is None:
            raise ValueError(
                "run requires both an approximation and an assembly callback; "
                "use solve for an explicitly assembled system")
        evaluation_points = self.evaluation_points
        if evaluation_points is None and self.model.integration_data is not None:
            evaluation_points = resolve_quadrature(
                self.model.nodes, self.model.integration_data).points
        approximation = self.approximation_method.evaluate(
            self.model, evaluation_points)
        if (not hasattr(approximation, "evaluation_points")
                or not hasattr(approximation, "shape_data")):
            raise TypeError(
                "approximation evaluation must provide evaluation_points and shape_data")
        system = self.assemble(self.model, approximation)
        if not isinstance(system, LinearSystem):
            raise TypeError("assembly callable must return a LinearSystem")
        boundary_approximation = None
        if (self.options.boundary_enforcement in ("lagrange", "penalty")
                and self.model.boundary_conditions):
            points = approximation.evaluation_points
            if (points.shape == self.model.nodes.shape
                    and np.allclose(points, self.model.nodes,
                                    rtol=1.0e-12, atol=1.0e-14)):
                boundary_approximation = approximation
            else:
                boundary_approximation = self.approximation_method.evaluate(
                    self.model, self.model.nodes)
        return self.solve(
            approximation, system,
            boundary_approximation=boundary_approximation)

    def solve(
            self,
            approximation: ApproximationEvaluation,
            system: LinearSystem, *,
            boundary_approximation: ApproximationEvaluation | None = None,
            ) -> LinearAnalysisResult:
        """Apply model constraints and solve a preassembled linear system."""
        if (not hasattr(approximation, "evaluation_points")
                or not hasattr(approximation, "shape_data")):
            raise TypeError(
                "approximation evaluation must provide evaluation_points and shape_data")
        if not isinstance(system, LinearSystem):
            raise TypeError("system must be a LinearSystem")
        field_dimension = (
            self.model.dimension
            if self.options.field_dimension is None
            else self.options.field_dimension)
        expected_size = self.model.number_of_nodes*field_dimension
        if system.stiffness.shape != (expected_size, expected_size):
            raise ValueError(
                "linear-system size is incompatible with model and field dimension")

        enforcement = self.options.boundary_enforcement
        fixed = self.fixed
        constraints = None
        penalty = None
        if enforcement == "direct":
            fixed = merge_fixed_dof_constraints(
                fixed,
                build_direct_dof_constraints(self.model, field_dimension),
            )
        elif (enforcement in ("lagrange", "penalty")
              and self.model.boundary_conditions):
            if boundary_approximation is None:
                boundary_approximation = approximation
            if not isinstance(boundary_approximation, RkpmApproximationData):
                raise TypeError(
                    "lagrange and penalty boundary reconstruction currently "
                    "require RkpmApproximationData; use direct enforcement "
                    "for nodal PD coefficients")
            if (boundary_approximation.evaluation_points.shape != self.model.nodes.shape
                    or not np.allclose(
                        boundary_approximation.evaluation_points,
                        self.model.nodes,
                        rtol=1.0e-12,
                        atol=1.0e-14)):
                raise ValueError(
                    "RKPM boundary enforcement requires approximation data "
                    "evaluated at model nodes")
            constraints = build_rkpm_dirichlet_constraints(
                self.model, boundary_approximation, field_dimension)
            if enforcement == "penalty":
                penalty = PenaltyConstraints(
                    constraints.matrix,
                    constraints.values,
                    float(self.options.penalty_parameter),
                )
                constraints = None

        prepared = prepare_linear_system(
            system,
            constraints=constraints,
            fixed=fixed,
            penalty_constraints=penalty,
            consistency_tolerance=self.solver.residual_tolerance,
        )
        algebraic = self.solver.solve(prepared.system)
        solution = recover_linear_solution(prepared, algebraic)
        return LinearAnalysisResult(
            model=self.model,
            approximation=approximation,
            system=system,
            solution=solution,
            field_dimension=field_dimension,
            boundary_approximation=boundary_approximation,
        )
