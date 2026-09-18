"""Manufactured-solution and numerical verification utilities."""

from .consistency import (
    MAX_DERIVATIVE_LEVEL,
    ConsistencyReport,
    ReproductionCondition,
    check_approximation,
    check_reproduction,
)

__all__ = [
    "ConsistencyReport",
    "MAX_DERIVATIVE_LEVEL",
    "ReproductionCondition",
    "check_approximation",
    "check_reproduction",
]
