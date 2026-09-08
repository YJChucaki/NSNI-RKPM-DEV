"""Common protocol implemented by shape-function families."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from core.model import ComputationalModel

from .result import ApproximationEvaluation


class Approximation(Protocol):
    """Evaluate a field approximation independently of a formulation."""

    def evaluate(
            self,
            model: ComputationalModel,
            evaluation_points: np.ndarray | None = None,
            ) -> ApproximationEvaluation:
        ...
