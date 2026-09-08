"""Spatial searches shared by meshfree approximation methods."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def radius_supports(
        source_points: np.ndarray,
        evaluation_points: np.ndarray | None,
        radius: float,
        *,
        sort: bool = True,
        ) -> tuple[np.ndarray, ...]:
    """Return source-point indices lying within ``radius`` of each point."""
    source = np.asarray(source_points, dtype=float)
    evaluation = source if evaluation_points is None else np.asarray(
        evaluation_points, dtype=float)
    if source.ndim != 2 or evaluation.ndim != 2:
        raise ValueError("source and evaluation points must be rank-two arrays")
    if source.shape[1] != evaluation.shape[1]:
        raise ValueError("source and evaluation points must share a dimension")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be positive and finite")
    matches = cKDTree(source).query_ball_point(evaluation, radius)
    return tuple(
        np.asarray(sorted(indices) if sort else indices, dtype=int)
        for indices in matches)

