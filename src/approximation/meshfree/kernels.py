"""Compact-support kernels used by two-dimensional RKPM."""

from __future__ import annotations

import numpy as np

from approximation.kernels import cubic_bspline_1d, radial_bspline


def tensor_product_bspline(
        r: np.ndarray, horizon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the axis-aligned tensor-product cubic B-spline in 2-D."""
    z = np.abs(r)/horizon
    wx, dwx_z, ddwx_z = cubic_bspline_1d(z[:, 0])
    wy, dwy_z, ddwy_z = cubic_bspline_1d(z[:, 1])
    dwx = -np.sign(r[:, 0])*dwx_z/horizon
    dwy = -np.sign(r[:, 1])*dwy_z/horizon
    w_I = wx*wy
    grad_w_I = np.column_stack((dwx*wy, wx*dwy))
    hess_w_I = np.zeros((r.shape[0], 2, 2))
    hess_w_I[:, 0, 0] = ddwx_z*wy/horizon**2
    hess_w_I[:, 1, 1] = wx*ddwy_z/horizon**2
    hess_w_I[:, 0, 1] = dwx*dwy
    hess_w_I[:, 1, 0] = hess_w_I[:, 0, 1]
    return w_I, grad_w_I, hess_w_I


def bspline_with_derivatives(
        r: np.ndarray, horizon: float, geometry: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch the supported RKPM B-spline geometries."""
    if geometry == "radial":
        return radial_bspline(r, horizon)
    if geometry == "tensor-product":
        return tensor_product_bspline(r, horizon)
    raise ValueError("kernel geometry must be 'radial' or 'tensor-product'")
