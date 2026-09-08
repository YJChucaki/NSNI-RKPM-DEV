"""Spatial approximation interfaces and implementations."""

from .base import Approximation
from .kernels import cubic_bspline_1d, evaluate_legacy_influence_state, radial_bspline
from .result import ApproximationEvaluation, ShapeFunctionData

__all__ = [
    "Approximation", "ApproximationEvaluation", "ShapeFunctionData", "cubic_bspline_1d",
    "evaluate_legacy_influence_state", "radial_bspline",
]
