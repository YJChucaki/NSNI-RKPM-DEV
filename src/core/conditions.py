"""Solver-neutral boundary-condition descriptions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class DirichletCondition:
    """Prescribed components on a named node set.

    ``values`` may be a scalar, one constant per constrained component, one
    value per node for a single component, or an array with shape
    ``(node_count, component_count)``.  Enforcement (direct elimination,
    multipliers, or penalty) belongs to the solver layer and is deliberately
    not represented here.
    """

    node_set: str
    components: Sequence[int]
    values: ArrayLike = 0.0

    def __post_init__(self) -> None:
        name = str(self.node_set)
        if not name:
            raise ValueError("node_set must be a non-empty name")
        components = tuple(int(component) for component in self.components)
        if not components:
            raise ValueError("components must not be empty")
        if any(component < 0 for component in components):
            raise ValueError("components must be non-negative")
        if len(set(components)) != len(components):
            raise ValueError("components must be unique")
        values = np.asarray(self.values, dtype=float)
        if values.ndim > 2 or not np.all(np.isfinite(values)):
            raise ValueError("Dirichlet values must be finite and at most two-dimensional")
        object.__setattr__(self, "node_set", name)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "values", values.copy())

    def values_for(self, node_count: int) -> np.ndarray:
        """Return prescribed values with shape ``(node_count, components)``."""
        node_count = int(node_count)
        if node_count < 0:
            raise ValueError("node_count must be non-negative")
        component_count = len(self.components)
        values = self.values
        if values.ndim == 0:
            return np.full((node_count, component_count), float(values))
        if values.shape == (component_count,):
            return np.broadcast_to(values, (node_count, component_count)).copy()
        if component_count == 1 and values.shape == (node_count,):
            return values.reshape(node_count, 1).copy()
        if values.shape == (node_count, component_count):
            return values.copy()
        raise ValueError(
            "Dirichlet values must be scalar, per-component, or have shape "
            f"({node_count}, {component_count})")


BoundaryCondition = DirichletCondition
