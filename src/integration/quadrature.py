"""Uniform integration-point view over nodal and background-cell schemes.

Assemblers need one flat list of integration points with their weights and
moments, regardless of whether the underlying data set stores per-node cell
moments (:class:`~integration.nodal.NodalIntegrationData`) or explicit
background cells (:class:`~integration.background_cells.GaussIntegrationData`).
:func:`resolve_quadrature` performs that projection once, so the assembly loop
only depends on :class:`QuadratureData`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .background_cells import GaussIntegrationData
from .nodal import NodalIntegrationData


@dataclass(frozen=True)
class QuadratureData:
    """Flat per-integration-point description of a discretized integral.

    Attributes
    ----------
    scheme_name:
        Identifier of the originating integration scheme.
    is_nodal:
        ``True`` for direct nodal integration, where point ``I`` coincides with
        model node ``I`` and Taylor stabilization moments are meaningful.
    dimension:
        Spatial dimension of the integrated domain.
    point_count:
        Length of every per-point array, i.e. the number of integration points
        the approximation must be evaluated at.
    points:
        Physical coordinates ``(point_count, dimension)``.
    weights:
        Physical integration weights ``(point_count,)``; zero at inactive
        points.  These replace the nodal-cell volume ``V_I``.
    active:
        Indices of the points that actually contribute to the integral.
    first_moments:
        Normalized first cell moments ``(point_count, dimension)``; zero for
        schemes without a cell expansion.
    second_moments:
        Normalized second cell moments ``(point_count, dimension, dimension)``;
        zero for schemes without a cell expansion.
    """

    scheme_name: str
    is_nodal: bool
    dimension: int
    point_count: int
    points: np.ndarray
    weights: np.ndarray
    active: np.ndarray
    first_moments: np.ndarray
    second_moments: np.ndarray
    cell_point_offsets: np.ndarray | None = None

    def __post_init__(self) -> None:
        dimension = int(self.dimension)
        point_count = int(self.point_count)
        points = np.asarray(self.points, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        active = np.asarray(self.active, dtype=int).reshape(-1)
        first = np.asarray(self.first_moments, dtype=float)
        second = np.asarray(self.second_moments, dtype=float)
        cell_offsets = self.cell_point_offsets
        if dimension not in (1, 2, 3):
            raise ValueError("quadrature dimension must be 1, 2, or 3")
        if point_count < 1:
            raise ValueError("quadrature must contain at least one point")
        if points.shape != (point_count, dimension):
            raise ValueError("quadrature points must have shape (point_count, dimension)")
        if weights.shape != (point_count,):
            raise ValueError("quadrature weights must have one entry per point")
        if active.size == 0:
            raise ValueError("quadrature must contain at least one active point")
        if np.any(active < 0) or np.any(active >= point_count):
            raise ValueError("quadrature active indices are out of range")
        if np.unique(active).size != active.size:
            raise ValueError("quadrature active indices must be unique")
        if first.shape != (point_count, dimension):
            raise ValueError("quadrature first moments have an invalid shape")
        if second.shape != (point_count, dimension, dimension):
            raise ValueError("quadrature second moments have an invalid shape")
        if np.any(weights[active] <= 0.0):
            raise ValueError("active quadrature weights must be positive")
        if cell_offsets is not None:
            cell_offsets = np.asarray(cell_offsets)
            if (cell_offsets.dtype.kind not in "iuf"
                    or not np.all(np.isfinite(cell_offsets))
                    or np.any(cell_offsets < 0)
                    or np.any(cell_offsets > point_count)
                    or np.any(cell_offsets != np.floor(cell_offsets))):
                raise ValueError(
                    "cell_point_offsets must contain finite integer indices "
                    "between zero and point_count")
            cell_offsets = cell_offsets.astype(np.int64)
            if (cell_offsets.ndim != 1 or cell_offsets.size < 2
                    or cell_offsets[0] != 0
                    or cell_offsets[-1] != point_count
                    or np.any(np.diff(cell_offsets) <= 0)):
                raise ValueError(
                    "cell_point_offsets must partition all quadrature points")
            cell_offsets = cell_offsets.copy()
            cell_offsets.setflags(write=False)
        object.__setattr__(self, "points", points.copy())
        object.__setattr__(self, "weights", weights.copy())
        object.__setattr__(self, "active", active.copy())
        object.__setattr__(self, "first_moments", first.copy())
        object.__setattr__(self, "second_moments", second.copy())
        object.__setattr__(self, "cell_point_offsets", cell_offsets)

    @property
    def active_count(self) -> int:
        return int(self.active.size)

    def cell_point_slice(self, cell: int) -> slice:
        """Return one background cell's point slice in the flat arrays."""
        if self.cell_point_offsets is None:
            raise ValueError("nodal quadrature has no background-cell index")
        cell_count = self.cell_point_offsets.size-1
        if cell < 0:
            cell += cell_count
        if cell < 0 or cell >= cell_count:
            raise IndexError("background cell is out of range")
        return slice(
            int(self.cell_point_offsets[cell]),
            int(self.cell_point_offsets[cell+1]))

    @property
    def supports_taylor_stabilization(self) -> bool:
        """Whether the cell-moment Taylor channel is meaningful for the scheme."""
        return bool(self.is_nodal)


def resolve_quadrature(
        nodes: np.ndarray,
        scheme: NodalIntegrationData | GaussIntegrationData | QuadratureData,
        ) -> QuadratureData:
    """Project an integration data set onto :class:`QuadratureData`.

    ``nodes`` supplies the default physical coordinates for nodal integration.
    A centered nodal rule may instead carry one explicit control-volume
    centroid per node.  For background-cell Gauss data the coordinates are
    stored in the cells and ``nodes`` is unused.  Passing an existing
    :class:`QuadratureData` returns it unchanged.
    """
    if isinstance(scheme, QuadratureData):
        return scheme
    if isinstance(scheme, NodalIntegrationData):
        coordinates = np.asarray(
            nodes if scheme.points is None else scheme.points, dtype=float)
        if coordinates.shape != (scheme.number_of_nodes, scheme.dimension):
            raise ValueError(
                "nodal integration data must align with the model nodes")
        return QuadratureData(
            scheme_name=scheme.scheme_name,
            is_nodal=True,
            dimension=scheme.dimension,
            point_count=scheme.number_of_nodes,
            points=coordinates,
            weights=scheme.volumes,
            active=scheme.indices,
            first_moments=scheme.first_moments,
            second_moments=scheme.second_moments,
        )
    if isinstance(scheme, GaussIntegrationData):
        points, weights = scheme.flatten()
        point_count = points.shape[0]
        dimension = scheme.dimension
        return QuadratureData(
            scheme_name=scheme.scheme_name,
            is_nodal=False,
            dimension=dimension,
            point_count=point_count,
            points=points,
            weights=weights,
            active=np.arange(point_count, dtype=int),
            first_moments=np.zeros((point_count, dimension)),
            second_moments=np.zeros((point_count, dimension, dimension)),
            cell_point_offsets=scheme.cell_point_offsets,
        )
    raise TypeError(
        "integration data must be NodalIntegrationData, GaussIntegrationData, "
        "or QuadratureData")


def validate_quadrature_evaluation(
        approximation, quadrature: QuadratureData) -> None:
    """Require approximation data evaluated at the resolved quadrature points.

    Matching only the number of evaluations is insufficient: a nodal and a
    Gauss rule can contain the same number of points in a different order or at
    different coordinates.  Accepting that mismatch silently associates shape
    functions and gradients with the wrong integration weights.
    """
    if not hasattr(approximation, "evaluation_points"):
        raise TypeError("approximation must provide evaluation_points")
    points = np.asarray(approximation.evaluation_points, dtype=float)
    if points.shape != quadrature.points.shape:
        raise ValueError(
            "approximation must have one evaluation per integration point")
    scale = max(float(np.max(np.abs(quadrature.points))), 1.0)
    if not np.allclose(
            points, quadrature.points, rtol=1.0e-12, atol=1.0e-14*scale):
        raise ValueError(
            "approximation evaluation_points must match the integration "
            "points in both coordinates and order")


__all__ = [
    "QuadratureData", "resolve_quadrature", "validate_quadrature_evaluation",
]
