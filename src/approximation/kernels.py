"""Compact-support kernels shared by two-dimensional approximations."""

from __future__ import annotations

import numpy as np


def evaluate_legacy_influence_state(
        relative_positions: np.ndarray, horizon: float,
        influence_function: str,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the legacy bond-state kernel in its original padded layout.

    Unlike RKPM evaluation, self bonds have zero weight; derivatives retain
    the radial-kernel values used by historical PD formulations.
    """
    if influence_function != "B-spline":
        raise ValueError(
            "legacy 2-D solvers support the B-spline influence function only.")
    r = np.asarray(relative_positions, dtype=float)
    if r.ndim != 3 or r.shape[-1] != 2:
        raise ValueError("relative_positions must have shape (bonds, nodes, 2)")
    dims = r.shape[:2]
    w_I, grad_w_I, _ = radial_bspline(
        r.reshape(-1, 2), horizon, exclude_origin=True)
    return w_I.reshape(dims), grad_w_I.reshape(*dims, 2)


def cubic_bspline_1d(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cubic B-spline values and first/two derivatives in ``z``."""
    w = np.zeros_like(z)
    dw = np.zeros_like(z)
    ddw = np.zeros_like(z)
    first_piece = (z >= 0) & (z <= 0.5)
    second_piece = (z > 0.5) & (z <= 1.0 + 1.0e-12)
    w[first_piece] = 2.0/3.0-4.0*z[first_piece]**2+4.0*z[first_piece]**3
    dw[first_piece] = -8.0*z[first_piece]+12.0*z[first_piece]**2
    ddw[first_piece] = -8.0+24.0*z[first_piece]
    w[second_piece] = (
        4.0/3.0-4.0*z[second_piece]+4.0*z[second_piece]**2
        -4.0/3.0*z[second_piece]**3)
    dw[second_piece] = -4.0+8.0*z[second_piece]-4.0*z[second_piece]**2
    ddw[second_piece] = 8.0-8.0*z[second_piece]
    return w, dw, ddw


def radial_bspline(
        relative_position: np.ndarray, horizon: float, *,
        exclude_origin: bool = False,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a radial cubic B-spline and exact spatial derivatives.

    ``exclude_origin`` preserves the historical bond-integral convention: a
    self-bond has zero influence even though the RKPM interpolation kernel has
    its usual value at the origin.
    """
    r = np.asarray(relative_position, dtype=float)
    if r.ndim != 2 or r.shape[1] not in (1, 2, 3):
        raise ValueError("relative_position must have shape (count, dimension)")
    if horizon <= 0.0:
        raise ValueError("horizon must be positive")

    ρ = np.linalg.norm(r, axis=1)
    w_I, dw_z, ddw_z = cubic_bspline_1d(ρ/horizon)
    dim = r.shape[1]
    grad_w_I = np.zeros((ρ.size, dim))
    hess_w_I = np.zeros((ρ.size, dim, dim))
    nonzero = ρ > 1.0e-14*horizon
    if np.any(nonzero):
        r_nz = r[nonzero]
        ρ_nz = ρ[nonzero]
        dz = -r_nz/(horizon*ρ_nz[:, None])
        grad_w_I[nonzero] = dw_z[nonzero, None]*dz
        for first in range(dim):
            for second in range(dim):
                d2z = ((1.0 if first == second else 0.0)/(horizon*ρ_nz)
                       - r_nz[:, first]*r_nz[:, second]
                       /(horizon*ρ_nz**3))
                hess_w_I[nonzero, first, second] = (
                    ddw_z[nonzero]*dz[:, first]*dz[:, second]
                    + dw_z[nonzero]*d2z)
    for direction in range(dim):
        hess_w_I[~nonzero, direction, direction] = -8.0/horizon**2
    if exclude_origin:
        w_I[ρ == 0.0] = 0.0
    return w_I, grad_w_I, hess_w_I
