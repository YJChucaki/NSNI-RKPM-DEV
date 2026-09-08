"""Method-neutral output of a shape-function evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class ShapeFunctionData:
    """Supports, values and optional derivatives at evaluation points."""

    supports: tuple[np.ndarray, ...]
    values: tuple[np.ndarray, ...]
    gradients: tuple[np.ndarray, ...] | None = None
    hessians: tuple[np.ndarray, ...] | None = None
    third_derivatives: tuple[np.ndarray, ...] | None = None

    def __post_init__(self) -> None:
        count = len(self.supports)
        if len(self.values) != count:
            raise ValueError("supports and values must have equal lengths")
        if self.gradients is not None and len(self.gradients) != count:
            raise ValueError("gradient count must equal the evaluation count")
        if self.hessians is not None and len(self.hessians) != count:
            raise ValueError("Hessian count must equal the evaluation count")
        if (self.third_derivatives is not None
                and len(self.third_derivatives) != count):
            raise ValueError(
                "third-derivative count must equal the evaluation count")
        for index, (support, values) in enumerate(zip(self.supports, self.values)):
            support_array = np.asarray(support, dtype=int).reshape(-1)
            value_array = np.asarray(values, dtype=float).reshape(-1)
            if support_array.size != value_array.size:
                raise ValueError(f"support and value sizes differ at point {index}")


class ApproximationEvaluation(Protocol):
    """Common result interface returned by approximation implementations."""

    evaluation_points: np.ndarray
    shape_data: ShapeFunctionData
