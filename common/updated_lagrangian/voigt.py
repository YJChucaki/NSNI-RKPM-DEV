"""Work-conjugate three-dimensional Voigt helpers for the UL formulation."""

from __future__ import annotations

import numpy as np


PLANE_STRAIN_ACTIVE = np.array([0, 1, 3], dtype=int)


def strain_to_voigt(tensor: np.ndarray) -> np.ndarray:
    """Map a symmetric strain tensor to ``[11,22,33,2*12,2*23,2*13]``."""
    value = np.asarray(tensor, dtype=float)
    if value.shape != (3, 3):
        raise ValueError("strain tensor must be 3-by-3")
    return np.array([
        value[0, 0], value[1, 1], value[2, 2],
        2.0*value[0, 1], 2.0*value[1, 2], 2.0*value[0, 2],
    ])


def stress_to_voigt(tensor: np.ndarray) -> np.ndarray:
    """Map a symmetric stress tensor to ``[11,22,33,12,23,13]``."""
    value = np.asarray(tensor, dtype=float)
    if value.shape != (3, 3):
        raise ValueError("stress tensor must be 3-by-3")
    return np.array([
        value[0, 0], value[1, 1], value[2, 2],
        value[0, 1], value[1, 2], value[0, 2],
    ])


def stress_from_voigt(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=float)
    if value.shape != (6,):
        raise ValueError("stress vector must have six components")
    return np.array([
        [value[0], value[3], value[5]],
        [value[3], value[1], value[4]],
        [value[5], value[4], value[2]],
    ])


def strain_from_voigt(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=float)
    if value.shape != (6,):
        raise ValueError("strain vector must have six components")
    return np.array([
        [value[0], 0.5*value[3], 0.5*value[5]],
        [0.5*value[3], value[1], 0.5*value[4]],
        [0.5*value[5], 0.5*value[4], value[2]],
    ])


def engineering_strain_basis(component: int) -> np.ndarray:
    vector = np.zeros(6)
    vector[component] = 1.0
    return strain_from_voigt(vector)
