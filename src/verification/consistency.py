"""Method-neutral polynomial-reproduction checks for shape-function families.

The conditions implemented here read nothing but the data carried by an
:class:`~approximation.result.ApproximationEvaluation`: which source nodes
support each evaluation point, the shape values, and whatever derivatives the
implementation chose to publish.  No RKPM, peridynamics, integration or solver
detail is referenced, so every family that satisfies the
:class:`~approximation.base.Approximation` protocol is verified by the same
code -- the Python counterpart of a generic ``check𝝭`` written once against an
abstract element type.

For a field multi-index ``a`` and a derivative multi-index ``b`` the condition is

    ``sum_I d^b(phi_I)(x) * (X_I)^a  ==  d^b(x^a)``

evaluated at every requested point.  These are exactly the moment identities
obtained by differentiating the polynomial-reproduction identity
``sum_I phi_I(x) (X_I)^a == x^a``, so the classical requirements appear as
special cases:

======================  ==========================  ============================
condition               ``a``                       ``b``
======================  ==========================  ============================
partition of unity      ``0``                       ``0``
linear reproduction     ``e_k``                     ``0``
constant gradient       ``0``                       ``e_k``
gradient reproduction   ``e_k``                     ``e_l``
constant Hessian        ``0``                       ``e_k + e_l``
linear Hessian          ``e_k``                     ``e_j + e_k``
======================  ==========================  ============================

Only exponents with ``|a| <= order`` are used, which keeps the target
``d^b(x^a)`` inside the polynomial space the scheme claims to reproduce.
Derivative levels are selected independently of ``order``: a linearly complete
scheme still has meaningful constant-Hessian conditions, and levels whose
derivative arrays were never published are simply unavailable.

Residuals are reported as maximum absolute values over the evaluation points,
matching the convention already used by
:class:`~approximation.meshfree.geometry.RkpmReproductionDiagnostics`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

from approximation.base import Approximation
from approximation.result import ApproximationEvaluation, ShapeFunctionData
from core.model import ComputationalModel


MAX_DERIVATIVE_LEVEL = 3


def _degree_terms(degree: int, dimension: int) -> Iterator[tuple[int, ...]]:
    """Yield every multi-index of ``dimension`` entries summing to ``degree``."""
    if dimension == 1:
        yield (degree,)
        return
    for power in range(degree, -1, -1):
        for tail in _degree_terms(degree-power, dimension-1):
            yield (power,)+tail


def _multi_indices(degree: int, dimension: int) -> tuple[tuple[int, ...], ...]:
    """All multi-indices of total degree exactly ``degree``.

    Duplicated directions are included, so ``(2, 0)`` and ``(0, 2)`` appear
    alongside ``(1, 1)``; these select the diagonal entries of a Hessian array.
    """
    if degree < 0:
        raise ValueError("multi-index degree must be non-negative")
    if dimension < 1:
        raise ValueError("multi-index dimension must be positive")
    return tuple(_degree_terms(degree, dimension))


def _field_exponents(order: int, dimension: int) -> tuple[tuple[int, ...], ...]:
    """All field exponents with total degree at most ``order``, graded by degree."""
    if order < 0:
        raise ValueError("polynomial order must be non-negative")
    return tuple(
        powers
        for degree in range(order+1)
        for powers in _degree_terms(degree, dimension))


def _derivative_slot(derivative: tuple[int, ...]) -> tuple[int, ...]:
    """Trailing index selecting ``d^b phi`` from a rectangular derivative array.

    An axis whose exponent is ``p`` is repeated ``p`` times, so ``(2, 0)``
    selects the diagonal entry ``[:, 0, 0]`` of a Hessian array rather than the
    whole row ``[:, 0]``.  A zero-order multi-index yields ``()`` so the same
    expression also applies to the flat shape-value array.
    """
    return tuple(
        axis
        for axis, power in enumerate(derivative)
        for _ in range(power))


def _derivative_level_data(
        shape_data: ShapeFunctionData, level: int,
        ) -> tuple[np.ndarray, ...]:
    """Return the published per-point arrays for one derivative level."""
    if level == 0:
        return shape_data.values
    if level == 1:
        return shape_data.gradients
    if level == 2:
        return shape_data.hessians
    if level == 3:
        return shape_data.third_derivatives
    raise ValueError(
        f"derivative level {level} is outside 0..{MAX_DERIVATIVE_LEVEL}")


def _available_levels(
        shape_data: ShapeFunctionData) -> tuple[int, ...]:
    """Derivative levels the evaluation actually published, in increasing order."""
    levels = [0]
    if shape_data.gradients is not None:
        levels.append(1)
    if shape_data.hessians is not None:
        levels.append(2)
    if shape_data.third_derivatives is not None:
        levels.append(3)
    return tuple(levels)


def _monomial_derivative(
        field: tuple[int, ...], derivative: tuple[int, ...],
        point: np.ndarray) -> float:
    r"""Exact value of ``d^b(x^a)`` at ``point``.

    Returns zero as soon as one derivative order exceeds the matching field
    power, which is the case that produces the "constant/linear derivative"
    conditions.
    """
    value = 1.0
    for power, order, coordinate in zip(field, derivative, point):
        if order > power:
            return 0.0
        factor = 1.0
        for step in range(order):
            factor *= power-step
        value *= factor*float(coordinate)**(power-order)
    return float(value)


@dataclass(frozen=True)
class ReproductionCondition:
    """One polynomial-reproduction requirement and its worst residual."""

    field: tuple[int, ...]
    derivative: tuple[int, ...]
    maximum_error: float
    worst_point: int
    worst_location: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.field) != len(self.derivative):
            raise ValueError("field and derivative exponents must share a dimension")
        if not np.isfinite(self.maximum_error) or self.maximum_error < 0.0:
            raise ValueError("maximum_error must be non-negative and finite")
        if self.worst_point < 0:
            raise ValueError("worst_point must be a non-negative index")

    @property
    def level(self) -> int:
        """Total derivative order ``|b|`` of this condition."""
        return sum(self.derivative)

    @property
    def name(self) -> str:
        """Readable identifier used by :meth:`ConsistencyReport.summary`."""
        if not any(self.field) and not any(self.derivative):
            return "partition_of_unity"
        if not any(self.derivative):
            return f"field{list(self.field)}"
        return f"d{list(self.derivative)}_field{list(self.field)}"

    def satisfied(self, tolerance: float) -> bool:
        """Whether the residual stays within ``tolerance``."""
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")
        return self.maximum_error <= tolerance


@dataclass(frozen=True)
class ConsistencyReport:
    """Polynomial-reproduction residuals for one approximation evaluation."""

    dimension: int
    order: int
    derivative_levels: tuple[int, ...]
    point_count: int
    conditions: tuple[ReproductionCondition, ...]

    def __post_init__(self) -> None:
        if self.dimension not in (1, 2, 3):
            raise ValueError("dimension must be 1, 2, or 3")
        if self.order < 0:
            raise ValueError("order must be non-negative")
        if self.point_count < 1:
            raise ValueError("point_count must be positive")
        if not self.conditions:
            raise ValueError("a report needs at least one condition")
        seen = {condition.level for condition in self.conditions}
        missing = [level for level in self.derivative_levels if level not in seen]
        if missing:
            raise ValueError(
                f"derivative levels {missing} produced no condition")

    @property
    def worst(self) -> ReproductionCondition:
        """The condition with the largest residual."""
        return max(self.conditions, key=lambda condition: condition.maximum_error)

    def by_level(self) -> dict[int, float]:
        """Maximum residual for each requested derivative level."""
        return {
            level: max(
                condition.maximum_error
                for condition in self.conditions
                if condition.level == level)
            for level in self.derivative_levels}

    def maximum(self, level: int | None = None) -> float:
        """Largest residual overall, or restricted to one derivative level."""
        selected = (self.conditions if level is None else tuple(
            condition for condition in self.conditions
            if condition.level == level))
        if not selected:
            raise ValueError(
                f"the report holds no condition at derivative level {level}")
        return max(condition.maximum_error for condition in selected)

    def satisfied(self, tolerance: float) -> bool:
        """Whether every condition stays within ``tolerance``."""
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")
        return self.maximum() <= tolerance

    def summary(self) -> dict[str, float]:
        """Residuals keyed by :attr:`ReproductionCondition.name`."""
        return {
            condition.name: condition.maximum_error
            for condition in self.conditions}

    def describe(self, tolerance: float | None = None) -> str:
        """Human-readable table; marks failures when ``tolerance`` is given."""
        header = (
            f"consistency order={self.order} dimension={self.dimension} "
            f"points={self.point_count} levels={list(self.derivative_levels)}")
        lines = [header]
        for condition in self.conditions:
            verdict = ""
            if tolerance is not None:
                verdict = " ok" if condition.satisfied(tolerance) else " FAIL"
            lines.append(
                f"  {condition.name:<24} {condition.maximum_error:.3e}"
                f"  worst_point={condition.worst_point}{verdict}")
        return "\n".join(lines)


def check_reproduction(
        evaluation: ApproximationEvaluation,
        source_points: np.ndarray,
        *,
        order: int = 1,
        derivative_levels: Iterable[int] | None = None,
        ) -> ConsistencyReport:
    """Verify polynomial reproduction of an already evaluated approximation.

    ``source_points`` must hold the nodes the shape functions were built from,
    because :attr:`ShapeFunctionData.supports` stores indices into them rather
    than coordinates.  Pass ``derivative_levels`` to restrict or force the
    derivative orders being tested; the default uses every level the evaluation
    published.
    """
    if not hasattr(evaluation, "evaluation_points") or not hasattr(
            evaluation, "shape_data"):
        raise TypeError(
            "evaluation must provide evaluation_points and shape_data")
    shape_data = evaluation.shape_data
    if not isinstance(shape_data, ShapeFunctionData):
        raise TypeError("evaluation.shape_data must be a ShapeFunctionData")
    if order < 0:
        raise ValueError("order must be non-negative")

    source = np.asarray(source_points, dtype=float)
    points = np.asarray(evaluation.evaluation_points, dtype=float)
    if source.ndim != 2 or source.shape[1] not in (1, 2, 3):
        raise ValueError("source_points must have shape (count, 1..3)")
    if source.shape[0] == 0 or not np.all(np.isfinite(source)):
        raise ValueError("source_points must be non-empty and finite")
    dimension = source.shape[1]
    if points.ndim != 2 or points.shape[1] != dimension:
        raise ValueError(
            "evaluation_points must be rank two and match the source dimension")
    if points.shape[0] == 0 or not np.all(np.isfinite(points)):
        raise ValueError("evaluation_points must be non-empty and finite")

    count = points.shape[0]
    if len(shape_data.supports) != count or len(shape_data.values) != count:
        raise ValueError("shape data must hold one entry per evaluation point")

    available = _available_levels(shape_data)
    if derivative_levels is None:
        levels = available
    else:
        levels = tuple(sorted({int(level) for level in derivative_levels}))
        if not levels:
            raise ValueError("derivative_levels must not be empty")
        for level in levels:
            if level not in available:
                raise ValueError(
                    f"shape data does not publish derivative level {level}; "
                    f"available levels are {list(available)}")

    # Resolve supports once; every condition reuses the same nodal coordinates.
    nodal: list[np.ndarray] = []
    for index in range(count):
        support = np.asarray(shape_data.supports[index], dtype=int).reshape(-1)
        if support.size == 0:
            raise ValueError(f"evaluation point {index} has an empty support")
        if support.min() < 0 or support.max() >= source.shape[0]:
            raise ValueError(
                f"support at evaluation point {index} indexes outside "
                "source_points")
        nodal.append(source[support])

    fields = _field_exponents(order, dimension)
    monomials = {
        field: tuple(
            np.prod(nodal[index]**np.asarray(field), axis=1)
            for index in range(count))
        for field in fields}

    conditions: list[ReproductionCondition] = []
    for level in levels:
        level_data = _derivative_level_data(shape_data, level)
        for derivative in _multi_indices(level, dimension):
            slot = (slice(None),)+_derivative_slot(derivative)
            # One derivative vector per point serves every field exponent.
            weights_per_point: list[np.ndarray] = []
            for index in range(count):
                weights = np.asarray(
                    level_data[index][slot], dtype=float).reshape(-1)
                if weights.size != nodal[index].shape[0]:
                    raise ValueError(
                        f"derivative level {level} entry {index} does not "
                        "match its support size")
                weights_per_point.append(weights)
            for field in fields:
                worst_error = -1.0
                worst_point = 0
                for index, weights in enumerate(weights_per_point):
                    residual = abs(float(
                        monomials[field][index] @ weights
                        - _monomial_derivative(field, derivative, points[index])))
                    if residual > worst_error:
                        worst_error = residual
                        worst_point = index
                conditions.append(ReproductionCondition(
                    field=field,
                    derivative=derivative,
                    maximum_error=float(worst_error),
                    worst_point=worst_point,
                    worst_location=tuple(
                        float(value) for value in points[worst_point]),
                ))

    return ConsistencyReport(
        dimension=dimension,
        order=order,
        derivative_levels=levels,
        point_count=count,
        conditions=tuple(conditions),
    )


def check_approximation(
        approximation: Approximation,
        model: ComputationalModel,
        *,
        order: int = 1,
        derivative_levels: Iterable[int] | None = None,
        evaluation_points: np.ndarray | None = None,
        ) -> ConsistencyReport:
    """Evaluate ``approximation`` on ``model`` and check its reproduction.

    Convenience wrapper for the whole protocol: it calls
    :meth:`Approximation.evaluate` and feeds the result, together with the model
    nodes, to :func:`check_reproduction`.
    """
    if not isinstance(model, ComputationalModel):
        raise TypeError("model must be a ComputationalModel")
    evaluation = approximation.evaluate(model, evaluation_points)
    return check_reproduction(
        evaluation, model.nodes,
        order=order, derivative_levels=derivative_levels)
