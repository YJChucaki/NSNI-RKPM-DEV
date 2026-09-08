"""Solver-neutral load descriptions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class BodyForce:
    """Body-force density on all nodes or on a named node set.

    ``values`` is either one constant vector or one vector per selected node.
    Quadrature and conversion to an assembled force vector are responsibilities
    of the assembly layer.
    """

    values: ArrayLike
    node_set: str | None = None

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        if values.ndim not in (1, 2) or not np.all(np.isfinite(values)):
            raise ValueError("body-force values must be a finite vector or matrix")
        if values.shape[-1] == 0:
            raise ValueError("body-force vectors must not be empty")
        node_set = None if self.node_set is None else str(self.node_set)
        if node_set == "":
            raise ValueError("node_set must be a non-empty name")
        object.__setattr__(self, "values", values.copy())
        object.__setattr__(self, "node_set", node_set)

    def values_for(self, node_count: int, dimension: int) -> np.ndarray:
        """Return force density with shape ``(node_count, dimension)``."""
        node_count, dimension = int(node_count), int(dimension)
        if node_count < 0 or dimension < 1:
            raise ValueError("node_count and dimension are invalid")
        if self.values.shape == (dimension,):
            return np.broadcast_to(self.values, (node_count, dimension)).copy()
        if self.values.shape == (node_count, dimension):
            return self.values.copy()
        raise ValueError(
            "body-force values must have shape "
            f"({dimension},) or ({node_count}, {dimension})")


Load = BodyForce
