"""Shared state and post-processing utilities for small-strain J2 models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class J2StateBase:
    """Common storage contract for small-strain J2 material states."""

    stress: np.ndarray
    equivalent_plastic_strain: np.ndarray

    def __post_init__(self) -> None:
        stress = np.asarray(self.stress, dtype=float)
        eqp = np.asarray(self.equivalent_plastic_strain, dtype=float)
        if stress.ndim != 2 or stress.shape[1] != 6:
            raise ValueError("stress must have shape (n_points, 6)")
        if eqp.shape != (stress.shape[0],):
            raise ValueError(
                "equivalent_plastic_strain must have shape (n_points,)")
        if not np.all(np.isfinite(stress)) or not np.all(np.isfinite(eqp)):
            raise ValueError("material state must be finite")
        if np.any(eqp < 0.0):
            raise ValueError("equivalent plastic strain must be non-negative")
        object.__setattr__(self, "stress", stress.copy())
        object.__setattr__(self, "equivalent_plastic_strain", eqp.copy())

    @property
    def point_count(self) -> int:
        """Number of integration points carried by the state."""
        return int(self.stress.shape[0])

    @classmethod
    def zeros(cls, point_count: int):
        """Return the virgin state of ``point_count`` integration points."""
        count = int(point_count)
        if count < 0:
            raise ValueError("point_count must be non-negative")
        return cls(
            stress=np.zeros((count, 6)),
            equivalent_plastic_strain=np.zeros(count),
        )

    def copy(self):
        """Return an independent state of the same concrete type."""
        return type(self)(self.stress, self.equivalent_plastic_strain)


def von_mises_stress(stress: np.ndarray) -> np.ndarray:
    r"""Return the von Mises equivalent stress :math:`q=\sqrt{3/2\,s:s}`."""
    vector = np.asarray(stress, dtype=float)
    if vector.shape[-1] != 6:
        raise ValueError("stress must have a trailing dimension of six")
    tensor = np.empty(vector.shape[:-1]+(3, 3))
    tensor[..., 0, 0] = vector[..., 0]
    tensor[..., 1, 1] = vector[..., 1]
    tensor[..., 2, 2] = vector[..., 2]
    tensor[..., 0, 1] = tensor[..., 1, 0] = vector[..., 3]
    tensor[..., 1, 2] = tensor[..., 2, 1] = vector[..., 4]
    tensor[..., 0, 2] = tensor[..., 2, 0] = vector[..., 5]
    pressure = np.trace(tensor, axis1=-2, axis2=-1)/3.0
    deviator = tensor-pressure[..., None, None]*np.eye(3)
    return np.sqrt(1.5*np.sum(deviator*deviator, axis=(-2, -1)))


def equivalent_plastic_strain(state: J2StateBase) -> np.ndarray:
    """Return an independent accumulated equivalent-plastic-strain array."""
    return state.equivalent_plastic_strain.copy()


def plastic_flag(
        state: J2StateBase, tolerance: float = 0.0) -> np.ndarray:
    """Return ``equivalent_plastic_strain > tolerance`` per integration point."""
    threshold = float(tolerance)
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("tolerance must be non-negative and finite")
    return state.equivalent_plastic_strain > threshold
