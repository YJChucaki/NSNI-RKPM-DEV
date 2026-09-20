"""Shared two-dimensional polygon moment formulas."""

from __future__ import annotations

import numpy as np


def signed_polygon_area(polygon: np.ndarray) -> float:
    """Return the signed area from the polygon shoelace formula."""
    x, y = polygon[:, 0], polygon[:, 1]
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    return float(0.5*np.sum(x*next_y-next_x*y))


def polygon_moments(
        polygon: np.ndarray,
        center: np.ndarray,
        *,
        signed_area: float | None = None,
        ) -> tuple[float, np.ndarray, np.ndarray]:
    """Return positive area and normalized first/second moments about ``center``.

    Callers retain responsibility for their own degenerate-polygon policy.
    """
    x, y = polygon[:, 0], polygon[:, 1]
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    cross = x*next_y-next_x*y
    area = (signed_polygon_area(polygon)
            if signed_area is None else float(signed_area))
    if area < 0.0:
        cross = -cross
        area = -area
    mean_x = np.sum((x+next_x)*cross)/(6.0*area)
    mean_y = np.sum((y+next_y)*cross)/(6.0*area)
    mean_xx = np.sum(
        (x*x+x*next_x+next_x*next_x)*cross)/(12.0*area)
    mean_yy = np.sum(
        (y*y+y*next_y+next_y*next_y)*cross)/(12.0*area)
    mean_xy = np.sum(
        (2.0*x*y+x*next_y+next_x*y+2.0*next_x*next_y)*cross
        )/(24.0*area)
    first = np.array([mean_x-center[0], mean_y-center[1]])
    second = np.array([
        [mean_xx-2.0*center[0]*mean_x+center[0]**2,
         mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1]],
        [mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1],
         mean_yy-2.0*center[1]*mean_y+center[1]**2],
    ])
    return area, first, second
