"""Public numerical error and convergence statistics."""

from __future__ import annotations

import numpy as np


def l2_norm(values, weights=None):
    """Return the Euclidean norm, optionally weighted over evaluation points."""
    array = np.asarray(values, dtype=float)
    if weights is None:
        return float(np.sqrt(np.sum(array * array)))
    weight_array = np.asarray(weights, dtype=float)
    if weight_array.ndim > array.ndim:
        raise ValueError("weights cannot have more dimensions than values")
    if weight_array.shape != array.shape[:weight_array.ndim]:
        try:
            weight_array = np.broadcast_to(
                weight_array, array.shape[:weight_array.ndim])
        except ValueError as error:
            raise ValueError("weights are not compatible with values") from error
    field_axes = tuple(range(weight_array.ndim, array.ndim))
    squared = (np.sum(array * array, axis=field_axes)
               if field_axes else array * array)
    return float(np.sqrt(np.sum(squared * weight_array)))


def rms(values):
    """Return the root-mean-square value over all entries."""
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(array * array)))


def l2_error(actual, expected, weights=None):
    """Return the L2 norm of ``actual - expected``."""
    return l2_norm(np.asarray(actual) - np.asarray(expected), weights=weights)


def rms_error(actual, expected):
    """Return the root-mean-square error of two fields."""
    return rms(np.asarray(actual) - np.asarray(expected))


def relative_l2_error(actual, expected, weights=None):
    """Return L2 error normalized by the expected field norm."""
    denominator = l2_norm(expected, weights=weights)
    numerator = l2_error(actual, expected, weights=weights)
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return numerator / denominator


def convergence_rate(errors, resolutions):
    """Estimate pairwise rates from positive errors and resolutions."""
    error_array = np.asarray(errors, dtype=float)
    resolution_array = np.asarray(resolutions, dtype=float)
    if error_array.shape != resolution_array.shape or error_array.ndim != 1:
        raise ValueError("errors and resolutions must be one-dimensional and aligned")
    if error_array.size < 2 or np.any(error_array <= 0.0) or np.any(resolution_array <= 0.0):
        raise ValueError("rates require at least two positive samples")
    return np.log(error_array[:-1] / error_array[1:]) / np.log(
        resolution_array[1:] / resolution_array[:-1])


def field_error_metrics(
        actual, expected, weights=None, *,
        actual_gradient=None, expected_gradient=None):
    """Return relative L2, RMS and optional relative H1 field errors.

    All numerical arrays are explicit inputs, keeping this reusable routine
    independent of benchmark problem and solver storage conventions.
    """
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape:
        raise ValueError("actual and expected fields must have equal shapes")
    result = {
        "l2": relative_l2_error(actual, expected, weights),
        "rms": rms_error(actual, expected),
    }
    if (actual_gradient is None) != (expected_gradient is None):
        raise ValueError("actual_gradient and expected_gradient must be supplied together")
    if actual_gradient is not None:
        actual_gradient = np.asarray(actual_gradient, dtype=float)
        expected_gradient = np.asarray(expected_gradient, dtype=float)
        if actual_gradient.shape != expected_gradient.shape:
            raise ValueError("actual and expected gradients must have equal shapes")
        result["h1"] = relative_l2_error(
            actual_gradient, expected_gradient, weights)
    return result


__all__ = [
    "l2_norm", "rms", "l2_error", "rms_error", "relative_l2_error",
    "convergence_rate", "field_error_metrics",
]
