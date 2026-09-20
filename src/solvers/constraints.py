"""Constraint preparation and boundary enforcement shared by solvers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from assemble.result import LinearSystem
from core.conditions import DirichletCondition
from core.model import ComputationalModel
from .linear import AlgebraicSolveResult, AlgebraicSystem


@dataclass(frozen=True)
class LinearConstraints:
    """Linear conditions ``matrix @ coefficients = values``."""

    matrix: csr_matrix
    values: np.ndarray

    def __post_init__(self) -> None:
        matrix = csr_matrix(self.matrix)
        values = np.asarray(self.values, dtype=float).reshape(-1)
        if matrix.shape[0] != values.size:
            raise ValueError("constraint row count must equal the values size")
        if not np.all(np.isfinite(values)):
            raise ValueError("constraint values must be finite")
        if matrix.data.size and not np.all(np.isfinite(matrix.data)):
            raise ValueError("constraint matrix entries must be finite")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "values", values.copy())


@dataclass(frozen=True)
class PenaltyConstraints:
    """Linear conditions enforced with a quadratic penalty stiffness."""

    matrix: csr_matrix
    values: np.ndarray
    penalty_parameter: float
    tangent: csr_matrix = field(init=False, repr=False)

    def __post_init__(self) -> None:
        linear = LinearConstraints(self.matrix, self.values)
        penalty = float(self.penalty_parameter)
        if not np.isfinite(penalty) or penalty <= 0.0:
            raise ValueError("penalty_parameter must be positive and finite")
        object.__setattr__(self, "matrix", linear.matrix)
        object.__setattr__(self, "values", linear.values)
        object.__setattr__(self, "penalty_parameter", penalty)
        object.__setattr__(
            self, "tangent", (penalty*(linear.matrix.T @ linear.matrix)).tocsr())

    def target(self, λ: float) -> np.ndarray:
        """Return the load-scaled target used by a nonlinear solve."""
        return λ*self.values

    def residual(self, u: np.ndarray, λ: float) -> np.ndarray:
        """Return the penalty residual for a u vector."""
        vector = np.asarray(u, dtype=float).reshape(-1)
        if vector.size != self.matrix.shape[1]:
            raise ValueError("u has an invalid size for penalty constraints")
        error = self.matrix @ vector-self.target(λ)
        return np.asarray(self.penalty_parameter*(self.matrix.T @ error)).ravel()


@dataclass(frozen=True)
class ULPenaltyConstraints:
    """Penalty constraints whose prescribed values may vary with load.

    Updated-Lagrangian solves evaluate ``values`` at each load factor.  A
    callable is expected to return the values for the supplied factor,
    whereas an array is scaled by that factor.  Keeping this state object in
    the constraints module prevents nonlinear solvers from owning boundary
    condition data and penalty assembly details.
    """

    matrix: csr_matrix
    values: np.ndarray | Callable[[float], np.ndarray]
    penalty_parameter: float
    tangent: csr_matrix = field(init=False, repr=False)

    def __post_init__(self) -> None:
        matrix = csr_matrix(self.matrix)
        if matrix.data.size and not np.all(np.isfinite(matrix.data)):
            raise ValueError("constraint matrix entries must be finite")
        if callable(self.values):
            values = self.values
        else:
            values = np.asarray(self.values, dtype=float).reshape(-1)
            if matrix.shape[0] != values.size:
                raise ValueError("penalty row count must equal values size")
            if not np.all(np.isfinite(values)):
                raise ValueError("penalty values must be finite")
        penalty = float(self.penalty_parameter)
        if not np.isfinite(penalty) or penalty <= 0.0:
            raise ValueError("penalty_parameter must be positive and finite")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "penalty_parameter", penalty)
        object.__setattr__(
            self, "tangent", (penalty*(matrix.T @ matrix)).tocsr())

    def target(self, λ: float) -> np.ndarray:
        """Return prescribed values at ``λ``."""
        values = (
            self.values(λ)
            if callable(self.values)
            else λ*self.values
        )
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape != (self.matrix.shape[0],) or not np.all(np.isfinite(values)):
            raise ValueError("penalty values callback returned an invalid array")
        return values

    def residual(self, u: np.ndarray, λ: float) -> np.ndarray:
        """Return ``alpha C.T (C u - target)``."""
        vector = np.asarray(u, dtype=float).reshape(-1)
        if vector.size != self.matrix.shape[1]:
            raise ValueError("u has an invalid size for penalty constraints")
        error = self.matrix @ vector-self.target(λ)
        return np.asarray(self.penalty_parameter*(self.matrix.T @ error)).ravel()


def prepare_fixed_dofs(
        fixed_dofs: np.ndarray | None,
        size: int,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Validate fixed coefficient indices and return ``(fixed, free)`` DOFs."""
    fixed = np.asarray(
        [] if fixed_dofs is None else fixed_dofs, dtype=int).reshape(-1)
    if np.any(fixed < 0) or np.any(fixed >= size):
        raise ValueError("fixed_dofs contain invalid indices")
    if np.unique(fixed).size != fixed.size:
        raise ValueError("fixed_dofs must be unique")
    free = np.setdiff1d(np.arange(size), fixed, assume_unique=True)
    return fixed, free


def load_scaled_displacement(amplitude: np.ndarray) -> Callable[[float], np.ndarray]:
    """Convert a final displacement amplitude to an explicit linear load path.

    Constraint arrays are actual, load-independent values. Use this callback
    when a displacement should instead ramp from zero with the load factor.
    A private copy prevents later changes to input arrays changing the path.
    """
    values = np.array(amplitude, dtype=float, copy=True)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("displacement amplitude must be a finite vector")
    return lambda load_factor: float(load_factor)*values


def evaluate_prescribed_values(
        prescribed_values: np.ndarray | Callable[[float], np.ndarray] | None,
        λ: float,
        count: int,
        ) -> np.ndarray:
    """Evaluate and validate direct prescribed values for a load factor."""
    if prescribed_values is None:
        values = np.zeros(count)
    elif callable(prescribed_values):
        values = np.asarray(prescribed_values(λ), dtype=float)
    else:
        values = np.asarray(prescribed_values, dtype=float)
    if values.shape != (count,) or not np.all(np.isfinite(values)):
        raise ValueError("prescribed_values callback returned an invalid array")
    return values


def prepare_prescribed_values(
        prescribed_values: np.ndarray | Callable[[float], np.ndarray] | None,
        count: int,
        ) -> np.ndarray | Callable[[float], np.ndarray] | None:
    """Normalize static prescribed values while retaining dynamic callbacks."""
    if prescribed_values is None or callable(prescribed_values):
        return prescribed_values
    values = np.asarray(prescribed_values, dtype=float)
    if values.shape != (count,):
        raise ValueError("prescribed_values must match fixed_dofs")
    if not np.all(np.isfinite(values)):
        raise ValueError("prescribed_values must be finite")
    return values.copy()


def apply_fixed_dof_values(
        coefficients: np.ndarray,
        fixed_dofs: np.ndarray,
        values: np.ndarray,
        ) -> np.ndarray:
    """Apply direct values to a coefficient vector and return its flat view."""
    vector = np.asarray(coefficients)
    if vector.ndim != 1:
        raise ValueError("coefficients must be a flat vector")
    dofs = np.asarray(fixed_dofs, dtype=int).reshape(-1)
    values = np.asarray(values, dtype=float).reshape(-1)
    if dofs.size != values.size:
        raise ValueError("fixed DOF and value counts must match")
    if np.any(dofs < 0) or np.any(dofs >= vector.size):
        raise ValueError("fixed DOFs contain invalid indices")
    if not np.all(np.isfinite(values)):
        raise ValueError("fixed values must be finite")
    vector[dofs] = values
    return vector


class NonlinearConstraintHandler:
    """Apply direct and penalty constraints to a nonlinear Newton state.

    The handler owns all fixed/free DOF bookkeeping.  It exposes complete
    vectors to the nonlinear algorithm and returns reduced linearized systems
    for the injected algebraic solver.
    """

    def __init__(
            self,
            size: int,
            fixed_dofs: np.ndarray | PrescribedDofConstraints | None = None,
            prescribed_values: np.ndarray | Callable[[float], np.ndarray] | None = None,
            penalty_constraints: PenaltyConstraints | ULPenaltyConstraints | None = None):
        size = int(size)
        if size < 0:
            raise ValueError("size must be non-negative")
        if isinstance(fixed_dofs, PrescribedDofConstraints):
            if prescribed_values is not None:
                raise ValueError("prescribed_values cannot be combined with constraints")
            prescribed = fixed_dofs
            if prescribed.total_size not in (None, size):
                raise ValueError("constraint total_size does not match system size")
            if prescribed.total_size is None:
                prescribed = PrescribedDofConstraints(
                    prescribed.dofs, prescribed.values, size)
        else:
            dofs, _ = prepare_fixed_dofs(fixed_dofs, size)
            prescribed = PrescribedDofConstraints(dofs, prescribed_values, size)
        if penalty_constraints is not None and not isinstance(
                penalty_constraints, (PenaltyConstraints, ULPenaltyConstraints)):
            raise TypeError("penalty_constraints must be a penalty constraint object")
        if (penalty_constraints is not None
                and penalty_constraints.matrix.shape[1] != size):
            raise ValueError("penalty constraint matrix has the wrong column count")
        self.size = size
        self.prescribed = prescribed
        self.fixed_dofs = prescribed.dofs
        self.free_dofs = prescribed.free_dofs
        self.penalty = penalty_constraints

    @property
    def prescribed_values(self):
        """Compatibility view of the direct constraint value source."""
        return self.prescribed.values

    @property
    def penalty_constraints(self):
        """Compatibility view of the nonlinear penalty object."""
        return self.penalty

    def apply_prescribed_values(
            self, u: np.ndarray, λ: float) -> np.ndarray:
        array = np.asarray(u)
        if array.size != self.size:
            raise ValueError("u has an invalid size")
        shape = array.shape
        vector = array.reshape(-1)
        self.prescribed.apply(vector, λ)
        return vector.reshape(shape)

    def apply_residual(
            self, residual: np.ndarray, u: np.ndarray,
            λ: float) -> np.ndarray:
        result = np.asarray(residual, dtype=float).reshape(-1).copy()
        if result.size != self.size:
            raise ValueError("residual has an invalid size")
        if self.penalty is not None:
            result += self.penalty.residual(u, λ)
        return result

    def apply_tangent(self, tangent):
        tangent = csr_matrix(tangent)
        if tangent.shape != (self.size, self.size):
            raise ValueError("tangent has an invalid shape")
        if self.penalty is None:
            return tangent
        return tangent+self.penalty.tangent

    def reduce_vector(self, vector: np.ndarray) -> np.ndarray:
        array = np.asarray(vector).reshape(-1)
        if array.size != self.size:
            raise ValueError("vector has an invalid size")
        return array[self.free_dofs]

    def reduce_residual(self, residual: np.ndarray) -> np.ndarray:
        return self.reduce_vector(residual)

    def prepare_increment_system(
            self, tangent, residual: np.ndarray) -> AlgebraicSystem:
        tangent = csr_matrix(tangent)
        if tangent.shape != (self.size, self.size):
            raise ValueError("tangent has an invalid shape")
        matrix = tangent.tocsr()[self.free_dofs][:, self.free_dofs]
        return AlgebraicSystem(matrix, -self.reduce_residual(residual))

    def update(
            self, u: np.ndarray, Δu: np.ndarray,
            step_length: float, λ: float) -> np.ndarray:
        array = np.asarray(u)
        if array.size != self.size:
            raise ValueError("u has an invalid size")
        shape = array.shape
        vector = array.reshape(-1).copy()
        delta = np.asarray(Δu, dtype=float).reshape(-1)
        if delta.size != self.free_dofs.size:
            raise ValueError("Δu has an invalid size")
        vector[self.free_dofs] += float(step_length)*delta
        self.prescribed.apply(vector, λ)
        return vector.reshape(shape)

    def trial_state(
            self, u: np.ndarray, Δu: np.ndarray,
            step_length: float, λ: float) -> np.ndarray:
        return self.update(u, Δu, step_length, λ)


@dataclass(frozen=True)
class FixedDofConstraints:
    """Coefficient values eliminated directly from a linear system."""

    dofs: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        dofs = np.asarray(self.dofs, dtype=int).reshape(-1)
        values = np.asarray(self.values, dtype=float).reshape(-1)
        if dofs.size != values.size:
            raise ValueError("fixed DOF and value counts must match")
        if np.any(dofs < 0) or np.unique(dofs).size != dofs.size:
            raise ValueError("fixed DOFs must be unique and non-negative")
        if not np.all(np.isfinite(values)):
            raise ValueError("fixed values must be finite")
        order = np.argsort(dofs)
        object.__setattr__(self, "dofs", dofs[order])
        object.__setattr__(self, "values", values[order])


@dataclass(frozen=True)
class PrescribedDofConstraints:
    """Direct coefficient constraints expressed as actual displacement values.

    Arrays are constant at every load factor. Callbacks return actual values
    at the requested factor; use load_scaled_displacement for a linear ramp.
    """

    dofs: np.ndarray
    values: np.ndarray | Callable[[float], np.ndarray] | None = None
    total_size: int | None = None

    def __post_init__(self) -> None:
        dofs = np.asarray(self.dofs, dtype=int).reshape(-1)
        if np.any(dofs < 0) or np.unique(dofs).size != dofs.size:
            raise ValueError("fixed DOFs must be unique and non-negative")
        if self.total_size is not None:
            total_size = int(self.total_size)
            if total_size < 0 or np.any(dofs >= total_size):
                raise ValueError("fixed DOFs contain invalid indices")
            object.__setattr__(self, "total_size", total_size)
        values = prepare_prescribed_values(self.values, dofs.size)
        object.__setattr__(self, "dofs", dofs)
        object.__setattr__(self, "values", values)

    @property
    def free_dofs(self) -> np.ndarray:
        if self.total_size is None:
            raise ValueError("total_size is required to compute free DOFs")
        return np.setdiff1d(
            np.arange(self.total_size), self.dofs, assume_unique=True)

    def values_at(self, λ: float) -> np.ndarray:
        return evaluate_prescribed_values(self.values, λ, self.dofs.size)

    def apply(self, u: np.ndarray, λ: float) -> np.ndarray:
        vector = np.asarray(u)
        if vector.ndim != 1:
            raise ValueError("u must be a flat vector")
        apply_fixed_dof_values(vector, self.dofs, self.values_at(λ))
        return vector


@dataclass(frozen=True)
class SolutionRecovery:
    """Map algebraic unknowns back to coefficients and constraint reactions."""

    total_size: int
    free_dofs: np.ndarray
    fixed_dofs: np.ndarray
    fixed_values: np.ndarray
    number_of_constraints: int
    active_constraint_rows: np.ndarray
    number_of_multipliers: int = 0
    penalty_matrix: csr_matrix | None = None
    penalty_values: np.ndarray | None = None
    penalty_parameter: float | None = None

    def recover(
            self, algebraic_solution: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray]:
        solution = np.asarray(algebraic_solution, dtype=float).reshape(-1)
        expected = self.free_dofs.size+self.number_of_multipliers
        if solution.size != expected:
            raise ValueError("algebraic solution has an incompatible size")
        coefficients = np.zeros(self.total_size)
        coefficients[self.fixed_dofs] = self.fixed_values
        free_values = solution[:self.free_dofs.size]
        coefficients[self.free_dofs] = free_values
        multipliers = np.zeros(self.number_of_constraints)
        if self.number_of_multipliers:
            multipliers[self.active_constraint_rows] = solution[
                self.free_dofs.size:]
        elif self.penalty_parameter is not None:
            active = self.penalty_parameter*(
                self.penalty_matrix @ free_values-self.penalty_values)
            multipliers[self.active_constraint_rows] = active
        return coefficients, multipliers


@dataclass(frozen=True)
class PreparedSystemContext:
    """Prepared algebraic system plus the data needed for physical recovery."""

    system: AlgebraicSystem
    recovery: SolutionRecovery
    physical_system: LinearSystem
    constraints: LinearConstraints


@dataclass(frozen=True)
class LinearSolveResult:
    """Recovered physical solution and equilibrium diagnostics."""

    coefficients: np.ndarray
    multipliers: np.ndarray
    equilibrium_residual: np.ndarray
    constraint_residual: np.ndarray
    residual_norm: float
    relative_residual: float
    converged: bool


def build_rkpm_dirichlet_constraints(
        model: ComputationalModel,
        approximation: RkpmApproximationData,
        field_dimension: int | None = None) -> LinearConstraints:
    """Convert model Dirichlet data to reconstructed RKPM field constraints."""
    if not isinstance(model, ComputationalModel):
        raise TypeError("model must be a ComputationalModel")
    if not isinstance(approximation, RkpmApproximationData):
        raise TypeError("approximation must be RkpmApproximationData")
    if len(approximation.supports) != model.number_of_nodes:
        raise ValueError("approximation must have one evaluation per model node")
    components = model.dimension if field_dimension is None else int(field_dimension)
    if components < 1:
        raise ValueError("field_dimension must be positive")
    rows: list[int] = []
    columns: list[int] = []
    entries: list[float] = []
    right_hand_side: list[float] = []
    row = 0
    for condition in model.boundary_conditions:
        if max(condition.components) >= components:
            raise ValueError("boundary component is outside the solved field")
        nodes = model.node_sets[condition.node_set]
        prescribed = condition.values_for(nodes.size)
        for local_node, node in enumerate(nodes):
            support = np.asarray(approximation.supports[node], dtype=int)
            shape = np.asarray(approximation.values[node], dtype=float)
            for local_component, component in enumerate(condition.components):
                rows.extend(np.full(support.size, row, dtype=int))
                columns.extend(components*support+component)
                entries.extend(shape)
                right_hand_side.append(prescribed[local_node, local_component])
                row += 1
    matrix = coo_matrix(
        (entries, (rows, columns)),
        shape=(row, components*model.number_of_nodes),
    ).tocsr()
    return LinearConstraints(matrix, np.asarray(right_hand_side))


def build_direct_dof_constraints(
        model: ComputationalModel,
        field_dimension: int | None = None) -> FixedDofConstraints:
    """Convert model Dirichlet conditions to coefficient-wise constraints."""
    if not isinstance(model, ComputationalModel):
        raise TypeError("model must be a ComputationalModel")
    components = model.dimension if field_dimension is None else int(field_dimension)
    if components < 1:
        raise ValueError("field_dimension must be positive")
    prescribed: dict[int, float] = {}
    for condition in model.boundary_conditions:
        if max(condition.components) >= components:
            raise ValueError("boundary component is outside the solved field")
        nodes = model.node_sets[condition.node_set]
        values = condition.values_for(nodes.size)
        for local_node, node in enumerate(nodes):
            for local_component, component in enumerate(condition.components):
                dof = components*int(node)+component
                value = float(values[local_node, local_component])
                if dof in prescribed and not np.isclose(
                        prescribed[dof], value, rtol=1.0e-12, atol=1.0e-14):
                    raise ValueError(f"conflicting prescribed value at DOF {dof}")
                prescribed[dof] = value
    dofs = np.asarray(sorted(prescribed), dtype=int)
    values = np.asarray([prescribed[dof] for dof in dofs], dtype=float)
    return FixedDofConstraints(dofs, values)


def build_prescribed_displacement(
        model: ComputationalModel,
        physical_group: str,
        components: Sequence[int],
        displacement: object = 0.0,
        ) -> FixedDofConstraints:
    """Build direct displacement constraints on a named physical group.

    ``components`` selects displacement directions using zero-based component
    indices. ``displacement`` may be any static value accepted by
    :class:`DirichletCondition`, or a coordinate function ``f(x)`` returning
    one scalar or one value per selected component. Values are reference
    amplitudes; nonlinear load-stepping solvers apply their load factor.
    """
    if not isinstance(model, ComputationalModel):
        raise TypeError("model must be a ComputationalModel")
    group = str(physical_group)
    if group not in model.node_sets:
        raise ValueError(f"unknown physical group {group!r}")
    nodes = model.node_sets[group]
    component_specification = DirichletCondition(group, components, 0.0)
    components = component_specification.components
    if max(components) >= model.dimension:
        raise ValueError("boundary component is outside the model dimension")
    if callable(displacement):
        component_count = len(components)
        rows = []
        for node in nodes:
            value = np.asarray(displacement(model.nodes[node]), dtype=float)
            if value.ndim == 0:
                value = np.full(component_count, float(value))
            if value.shape != (component_count,) or not np.all(np.isfinite(value)):
                raise ValueError(
                    "displacement function must return a finite scalar or "
                    "one value per constrained component")
            rows.append(value)
        values = np.asarray(rows, dtype=float).reshape(nodes.size, component_count)
    else:
        condition = DirichletCondition(group, components, displacement)
        values = condition.values_for(nodes.size)

    dofs = (
        model.dimension*nodes[:, None] + np.asarray(components)[None, :]
    ).reshape(-1)
    return FixedDofConstraints(dofs, values.reshape(-1))


def merge_fixed_dof_constraints(
        *constraints: FixedDofConstraints | None) -> FixedDofConstraints:
    """Merge fixed-DOF sets while rejecting incompatible duplicate values."""
    prescribed: dict[int, float] = {}
    for constraint in constraints:
        if constraint is None:
            continue
        if not isinstance(constraint, FixedDofConstraints):
            raise TypeError("fixed constraints must be FixedDofConstraints")
        for dof, value in zip(constraint.dofs, constraint.values):
            dof = int(dof)
            value = float(value)
            if dof in prescribed and not np.isclose(
                    prescribed[dof], value, rtol=1.0e-12, atol=1.0e-14):
                raise ValueError(f"conflicting fixed value at DOF {dof}")
            prescribed[dof] = value
    dofs = np.asarray(sorted(prescribed), dtype=int)
    values = np.asarray([prescribed[dof] for dof in dofs], dtype=float)
    return FixedDofConstraints(dofs, values)


def prepare_linear_system(
        system: LinearSystem,
        *,
        constraints: LinearConstraints | None = None,
        fixed: FixedDofConstraints | None = None,
        penalty_constraints: PenaltyConstraints | None = None,
        consistency_tolerance: float = 1.0e-10,
        ) -> PreparedSystemContext:
    """Apply fixed, exact, or penalty constraints and return ``A x = b``."""
    if not isinstance(system, LinearSystem):
        raise TypeError("system must be a LinearSystem")
    if (not np.isfinite(consistency_tolerance)
            or consistency_tolerance <= 0.0):
        raise ValueError("consistency_tolerance must be positive and finite")
    if constraints is not None and penalty_constraints is not None:
        raise ValueError("exact and penalty constraints are mutually exclusive")
    size = system.stiffness.shape[0]
    penalty_mode = penalty_constraints is not None
    if penalty_mode:
        constraints = LinearConstraints(
            penalty_constraints.matrix, penalty_constraints.values)
    if constraints is None:
        constraints = LinearConstraints(csr_matrix((0, size)), np.zeros(0))
    if constraints.matrix.shape[1] != size:
        raise ValueError("constraint column count must match the system size")
    if fixed is None:
        fixed = FixedDofConstraints(np.zeros(0, dtype=int), np.zeros(0))
    if fixed.dofs.size and fixed.dofs[-1] >= size:
        raise ValueError("fixed DOF is outside the linear system")

    free = np.setdiff1d(np.arange(size), fixed.dofs, assume_unique=True)
    stiffness_free = system.stiffness[free][:, free]
    force_free = (
        system.external_force[free]
        - system.stiffness[free][:, fixed.dofs] @ fixed.values)
    constraint_free = constraints.matrix[:, free]
    constraint_values = (
        constraints.values-constraints.matrix[:, fixed.dofs] @ fixed.values)
    row_norm = np.asarray(abs(constraint_free).sum(axis=1)).reshape(-1)
    inactive_rows = row_norm == 0.0
    if np.any(
            np.abs(constraint_values[inactive_rows]) > consistency_tolerance):
        raise ValueError("fixed values conflict with a linear constraint")
    active_rows = np.flatnonzero(~inactive_rows)
    constraint_free = constraint_free[active_rows]
    constraint_values = constraint_values[active_rows]

    number_of_multipliers = 0
    penalty_matrix = None
    penalty_values = None
    penalty_parameter = None
    if penalty_mode and constraint_free.shape[0]:
        penalty_parameter = penalty_constraints.penalty_parameter
        matrix = (
            stiffness_free
            + penalty_parameter*(constraint_free.T @ constraint_free)).tocsr()
        right_hand_side = (
            force_free
            + penalty_parameter*(constraint_free.T @ constraint_values))
        penalty_matrix = constraint_free
        penalty_values = constraint_values
    elif constraint_free.shape[0]:
        number_of_multipliers = constraint_free.shape[0]
        matrix = bmat([
            [stiffness_free, constraint_free.T],
            [constraint_free, None],
        ], format="csr")
        right_hand_side = np.concatenate((force_free, constraint_values))
    else:
        matrix = stiffness_free
        right_hand_side = force_free

    recovery = SolutionRecovery(
        total_size=size,
        free_dofs=free,
        fixed_dofs=fixed.dofs,
        fixed_values=fixed.values,
        number_of_constraints=constraints.matrix.shape[0],
        active_constraint_rows=active_rows,
        number_of_multipliers=number_of_multipliers,
        penalty_matrix=penalty_matrix,
        penalty_values=penalty_values,
        penalty_parameter=penalty_parameter,
    )
    return PreparedSystemContext(
        system=AlgebraicSystem(matrix, right_hand_side),
        recovery=recovery,
        physical_system=system,
        constraints=constraints,
    )


def recover_linear_solution(
        prepared: PreparedSystemContext,
        algebraic: AlgebraicSolveResult) -> LinearSolveResult:
    """Recover physical coefficients, reactions, and physical residuals."""
    if not isinstance(prepared, PreparedSystemContext):
        raise TypeError("prepared must be a PreparedSystemContext")
    if not isinstance(algebraic, AlgebraicSolveResult):
        raise TypeError("algebraic must be an AlgebraicSolveResult")
    coefficients, multipliers = prepared.recovery.recover(algebraic.solution)
    equilibrium = (
        prepared.physical_system.stiffness @ coefficients
        + prepared.constraints.matrix.T @ multipliers
        - prepared.physical_system.external_force)
    constraint_residual = (
        prepared.constraints.matrix @ coefficients
        - prepared.constraints.values)
    return LinearSolveResult(
        coefficients=coefficients,
        multipliers=multipliers,
        equilibrium_residual=np.asarray(equilibrium).reshape(-1),
        constraint_residual=np.asarray(constraint_residual).reshape(-1),
        residual_norm=algebraic.residual_norm,
        relative_residual=algebraic.relative_residual,
        converged=algebraic.converged,
    )
