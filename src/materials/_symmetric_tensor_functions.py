"""Stable matrix functions for symmetric positive-definite tensors."""

from __future__ import annotations

import numpy as np


def _symmetric(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (3, 3):
        raise ValueError("symmetric tensor must have shape (3, 3)")
    return 0.5 * (array + array.T)


def _eigh_spd(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tensor = _symmetric(value)
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    if not np.all(np.isfinite(eigenvalues)) or np.any(eigenvalues <= 0.0):
        raise ValueError("symmetric tensor must be positive definite")
    return eigenvalues, eigenvectors


def symmetric_log(value: np.ndarray) -> np.ndarray:
    """Return the principal logarithm of a symmetric positive-definite tensor."""
    eigenvalues, eigenvectors = _eigh_spd(value)
    return _symmetric((eigenvectors * np.log(eigenvalues)) @ eigenvectors.T)


def symmetric_exp(value: np.ndarray) -> np.ndarray:
    """Return the exponential of a symmetric tensor."""
    tensor = _symmetric(value)
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    if not np.all(np.isfinite(eigenvalues)):
        raise ValueError("symmetric tensor has non-finite eigenvalues")
    return _symmetric((eigenvectors * np.exp(eigenvalues)) @ eigenvectors.T)


def symmetric_log_frechet(value: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Return ``D log(value)[direction]`` for an SPD tensor.

    The divided differences are evaluated with a series limit for repeated or
    nearly repeated eigenvalues.  This avoids the eigenvector discontinuity
    becoming a numerical singularity in the material tangent.
    """
    eigenvalues, eigenvectors = _eigh_spd(value)
    direction = _symmetric(direction)
    projected = eigenvectors.T @ direction @ eigenvectors
    divided = np.empty((3, 3))
    for a in range(3):
        divided[a, a] = 1.0 / eigenvalues[a]
        for b in range(a):
            left = float(eigenvalues[a])
            right = float(eigenvalues[b])
            gap = left-right
            pair_scale = max(abs(left), abs(right), np.finfo(float).tiny)
            if abs(gap) <= 1.0e-8*pair_scale:
                # log'(m) + log'''(m) gap^2 / 24 + O(gap^4), with the
                # odd terms cancelling in the symmetric divided difference.
                mean = 0.5*(left+right)
                value_ab = 1.0/mean + gap*gap/(12.0*mean**3)
            else:
                value_ab = (np.log(left)-np.log(right))/gap
            divided[a, b] = divided[b, a] = value_ab
    return _symmetric(eigenvectors @ (divided*projected) @ eigenvectors.T)


__all__ = ["symmetric_exp", "symmetric_log", "symmetric_log_frechet"]
