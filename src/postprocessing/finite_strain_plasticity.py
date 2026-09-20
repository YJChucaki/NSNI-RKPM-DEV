"""Read-only derived fields for finite-strain committed results."""

from __future__ import annotations

import numpy as np

from materials.finite_strain_contracts import FiniteStrainJ2State


def recover_physical_displacement(supports, shapes, coefficients) -> np.ndarray:
    """Recover physical displacement values at approximation points."""
    from .fields import recover_field
    return np.asarray(recover_field(supports, shapes, coefficients), dtype=float)


def plastic_metric_determinant(state: FiniteStrainJ2State) -> np.ndarray:
    """Return ``det(Cp_inv)`` as a diagnostic of plastic incompressibility."""
    if not isinstance(state, FiniteStrainJ2State):
        raise TypeError("state must be a FiniteStrainJ2State")
    return np.linalg.det(state.plastic_metric_inverse)


def equivalent_kirchhoff_stress(kirchhoff: np.ndarray) -> np.ndarray:
    """Return ``sqrt(3/2 dev(tau):dev(tau))``."""
    tau = np.asarray(kirchhoff, dtype=float)
    if tau.ndim < 2 or tau.shape[-2:] != (3, 3):
        raise ValueError("kirchhoff must end with shape (3, 3)")
    dev = tau-np.trace(tau, axis1=-2, axis2=-1)[..., None, None]*np.eye(3)/3.0
    return np.sqrt(1.5*np.sum(dev*dev, axis=(-2, -1)))


__all__ = [
    "equivalent_kirchhoff_stress",
    "plastic_metric_determinant",
    "recover_physical_displacement",
]
