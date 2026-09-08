"""Manufactured solutions and numerical verification utilities."""

from .legacy_2d import (
    apply_manufactured_solution,
    l2_displacement_error,
    l2_stress_error,
    rms_displacement_error,
    rms_stress_error,
)

__all__ = [
    "apply_manufactured_solution",
    "l2_displacement_error",
    "l2_stress_error",
    "rms_displacement_error",
    "rms_stress_error",
]
