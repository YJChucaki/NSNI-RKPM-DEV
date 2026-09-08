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


def displacement_error_metrics(problem):
    """Evaluate legacy nodal displacement errors through a common interface.

    RKPM problems use integration-node fields (``disp_eval``), while older
    PD objects expose ``disp`` directly.  The adapter keeps those storage
    conventions at the boundary and returns ``l2``, ``rms`` and, when exact
    gradients are available, ``h1`` relative errors.
    """
    actual_value = getattr(problem, "disp_eval", None)
    if actual_value is None:
        actual_value = getattr(problem, "disp", None)
    if actual_value is None:
        raise AttributeError("problem must provide disp_eval or disp")
    actual = np.asarray(actual_value, dtype=float)
    expected = np.asarray(problem.disp_ex, dtype=float)
    if actual.shape != expected.shape:
        raise ValueError("displacement and exact fields must have equal shapes")
    if hasattr(problem, "integration_node_ind"):
        indices = np.asarray(problem.integration_node_ind, dtype=int)
        weights = np.asarray(problem.integration_volume, dtype=float)[indices]
    else:
        indices = np.arange(expected.shape[0])
        weights = np.asarray(getattr(problem, "vol", np.ones(expected.shape[0])), dtype=float)
    error = actual[indices] - expected[indices]
    exact = expected[indices]
    error_norm = l2_norm(error, weights)
    exact_norm = l2_norm(exact, weights)
    if not np.isfinite(exact_norm) or exact_norm <= 0.0:
        raise ValueError("The exact displacement L2 norm must be positive and finite.")
    result = {"l2": error_norm / exact_norm, "rms": rms(error)}
    problem.L2_err_disp_absolute = error_norm
    problem.L2_exact_disp = exact_norm
    problem.L2_err_disp = result["l2"]
    problem.RMS_err_disp = result["rms"]
    exact_gradient = getattr(problem, "disp_gradient_ex", None)
    actual_gradient = getattr(problem, "disp_gradient_eval", None)
    if exact_gradient is not None and actual_gradient is not None:
        gradient_error = np.asarray(actual_gradient)[indices] - np.asarray(exact_gradient)[indices]
        gradient_exact = np.asarray(exact_gradient)[indices]
        gradient_norm = l2_norm(gradient_error, weights)
        gradient_exact_norm = l2_norm(gradient_exact, weights)
        if not np.isfinite(gradient_exact_norm) or gradient_exact_norm <= 0.0:
            raise ValueError("The exact displacement H1 seminorm must be positive and finite.")
        result["h1"] = gradient_norm / gradient_exact_norm
        problem.H1_err_disp_absolute = gradient_norm
        problem.H1_exact_disp = gradient_exact_norm
        problem.H1_err_disp = result["h1"]
        full_error = np.sqrt(l2_norm(error, weights) ** 2 + gradient_norm ** 2)
        full_exact = np.sqrt(exact_norm ** 2 + gradient_exact_norm ** 2)
        problem.H1_full_err_disp_absolute = full_error
        problem.H1_full_exact_disp = full_exact
        problem.H1_full_err_disp = full_error / full_exact
        problem.H1_seminorm_err_disp_absolute = gradient_norm
        problem.H1_exact_seminorm_disp = gradient_exact_norm
        problem.H1_seminorm_err_disp = result["h1"]
    return result


__all__ = [
    "l2_norm", "rms", "l2_error", "rms_error", "relative_l2_error",
    "convergence_rate",
    "displacement_error_metrics",
]
