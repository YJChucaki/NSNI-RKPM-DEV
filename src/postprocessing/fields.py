"""Method-neutral field recovery and derived field helpers."""

from __future__ import annotations

import numpy as np


def recover_field(supports, shapes, coefficients):
    """Recover a field from local supports, shape values and coefficients.

    ``supports`` and ``shapes`` may be regular two-dimensional arrays or
    sequences of variable-length arrays.  The first dimension is the
    evaluation point; the remaining coefficient dimensions are preserved.
    """
    u = np.asarray(coefficients, dtype=float)
    if u.ndim < 1:
        raise ValueError("coefficients must have at least one dimension")

    support_items = _items(supports)
    φ_items = _items(shapes)
    if len(support_items) != len(φ_items):
        raise ValueError("supports and shapes must have equal lengths")

    field = []
    for support, φ_I in zip(support_items, φ_items):
        support_array = np.asarray(support, dtype=int).reshape(-1)
        φ_I = np.asarray(φ_I, dtype=float).reshape(-1)
        if support_array.size != φ_I.size:
            raise ValueError("support and shape sizes differ")
        field.append(φ_I @ u[support_array])
    return np.asarray(field)


def recover_field_gradient(supports, gradients, coefficients):
    """Recover field gradients from supports and shape-function gradients.

    The first coefficient axis is the nodal axis. Remaining coefficient axes
    are preserved, and the spatial derivative axis is appended.
    """
    u = np.asarray(coefficients, dtype=float)
    if u.ndim < 1:
        raise ValueError("coefficients must have at least one dimension")

    support_items = _items(supports)
    grad_items = _items(gradients)
    if len(support_items) != len(grad_items):
        raise ValueError("supports and gradients must have equal lengths")

    grad_field = []
    for support, grad_φ_I in zip(support_items, grad_items):
        support_array = np.asarray(support, dtype=int).reshape(-1)
        grad_φ_I = np.asarray(grad_φ_I, dtype=float)
        if grad_φ_I.ndim != 2:
            raise ValueError("each gradient must have shape (support, dimension)")
        if support_array.size != grad_φ_I.shape[0]:
            raise ValueError("support and gradient sizes differ")
        grad_field.append(np.einsum(
            "i...,ij->...j", u[support_array], grad_φ_I))
    return np.asarray(grad_field)


def _items(values):
    if isinstance(values, np.ndarray) and values.ndim >= 2:
        return [values[index] for index in range(values.shape[0])]
    if isinstance(values, np.ndarray) and values.ndim == 1:
        return [values]
    return list(values)


def displacement_magnitude(displacement, axis=-1):
    """Return the Euclidean magnitude of a displacement field."""
    return np.linalg.norm(np.asarray(displacement, dtype=float), axis=axis)


def hydrostatic_pressure(stress, compression_positive=True):
    """Return pressure from a stress tensor.

    By convention tension is positive in the stress tensor.  With the
    default ``compression_positive=True``, pressure is ``-trace(sigma)/d``.
    """
    values = np.asarray(stress, dtype=float)
    if values.ndim < 2 or values.shape[-1] != values.shape[-2]:
        raise ValueError("stress must end in a square tensor shape")
    pressure = np.trace(values, axis1=-2, axis2=-1) / values.shape[-1]
    return -pressure if compression_positive else pressure


def von_mises_from_voigt(stress):
    """Return the von Mises stress of engineering-Voigt stress data.

    ``stress`` has shape ``(..., 6)`` in the repository ordering
    ``[11, 22, 33, 12, 23, 13]``.  The formula itself lives with the J2
    material so that the post-processing field and the yield criterion cannot
    drift apart.
    """
    from materials.j2_saturation import von_mises_stress as _von_mises

    return _von_mises(stress)


__all__ = [
    "recover_field", "recover_field_gradient",
    "displacement_magnitude", "hydrostatic_pressure",
    "von_mises_from_voigt",
]
