"""Structured Cartesian point clouds with centered nodal integration cells."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from integration import NodalIntegrationData
from .point_cloud import PointCloud


@dataclass(frozen=True)
class StructuredBoxDiscretization:
    """Geometry and centered quadrature of an axis-aligned 3-D box."""

    geometry: PointCloud
    integration_points: np.ndarray
    integration: NodalIntegrationData
    spacing: np.ndarray
    grid_shape: tuple[int, int, int]

    @property
    def particle_weights(self) -> np.ndarray:
        """Uniform full-cell particle volumes used by the RKPM moment matrix."""
        return np.full(
            self.geometry.points.shape[0], float(np.prod(self.spacing)))


def create_structured_box(
        lower: np.ndarray,
        upper: np.ndarray,
        intervals: tuple[int, int, int],
        ) -> StructuredBoxDiscretization:
    r"""Create a Cartesian cloud and centered clipped integration cells.

    For node ``X_I`` and grid spacing ``h``, the physical cell is

    ``Ω_I = [X_I-h/2, X_I+h/2] ∩ Ω``.

    Its quadrature point is the cell centroid ``x_I``. Relative to ``x_I``
    the normalized first moment vanishes and the second moment is
    ``M_I = diag(width_I**2/12)``.
    """
    x_min = np.asarray(lower, dtype=float)
    x_max = np.asarray(upper, dtype=float)
    n = np.asarray(intervals, dtype=int)
    if x_min.shape != (3,) or x_max.shape != (3,):
        raise ValueError("lower and upper must be three-dimensional vectors")
    if np.any(~np.isfinite(x_min)) or np.any(~np.isfinite(x_max)):
        raise ValueError("box bounds must be finite")
    if np.any(x_max <= x_min):
        raise ValueError("upper bounds must exceed lower bounds")
    if n.shape != (3,) or np.any(n < 1):
        raise ValueError("intervals must contain three positive integers")

    h = (x_max-x_min)/n
    axes = [
        np.linspace(x_min[a], x_max[a], n[a]+1)
        for a in range(3)]
    grid = np.meshgrid(*axes, indexing="ij")
    X = np.column_stack([axis.ravel() for axis in grid])
    tol = 1.0e-10*float(np.max(h))
    sets = {
        "boundary": np.flatnonzero(np.any(
            (np.abs(X-x_min) <= tol) | (np.abs(X-x_max) <= tol), axis=1))
    }
    for a, name in enumerate("xyz"):
        sets[f"{name}_min"] = np.flatnonzero(np.abs(X[:, a]-x_min[a]) <= tol)
        sets[f"{name}_max"] = np.flatnonzero(np.abs(X[:, a]-x_max[a]) <= tol)

    cell_min = np.maximum(X-0.5*h, x_min)
    cell_max = np.minimum(X+0.5*h, x_max)
    width = cell_max-cell_min
    if np.any(width <= 0.0):
        raise ValueError("structured box contains a non-positive nodal cell")
    x_ip = 0.5*(cell_min+cell_max)
    V_I = np.prod(width, axis=1)
    M_I = np.zeros((X.shape[0], 3, 3))
    for a in range(3):
        M_I[:, a, a] = width[:, a]**2/12.0
    integration = NodalIntegrationData(
        indices=np.arange(X.shape[0]),
        volumes=V_I,
        first_moments=np.zeros_like(X),
        second_moments=M_I,
    )
    return StructuredBoxDiscretization(
        geometry=PointCloud(X, sets),
        integration_points=x_ip,
        integration=integration,
        spacing=h,
        grid_shape=tuple(int(value+1) for value in n),
    )


__all__ = ["StructuredBoxDiscretization", "create_structured_box"]
