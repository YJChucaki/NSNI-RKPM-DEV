"""Background-cell Gauss quadrature data.

Unlike nodal integration, background-cell quadrature stores explicit cells with
their own quadrature points and weights.  The representation is dimension
agnostic: a cell is a set of physical quadrature points, their physical weights
(including the geometric Jacobian) and the model-node indices whose shape
functions are integrated over it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike


def tensor_product_gauss_rule(
        order: int, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the tensor-product Gauss-Legendre rule on ``[-1, 1]^dimension``.

    The rule integrates polynomials of degree ``2*order-1`` per direction
    exactly.  ``points`` has shape ``(order**dimension, dimension)`` in
    lexicographic order and ``weights`` has shape ``(order**dimension,)``;
    both describe the reference cell only and are independent of the physical
    geometry.
    """
    if isinstance(order, bool) or int(order) != order or int(order) < 1:
        raise ValueError("order must be a positive integer")
    order = int(order)
    if dimension not in (1, 2, 3):
        raise ValueError("dimension must be 1, 2, or 3")
    nodes, weights = leggauss(order)
    axis_points = np.meshgrid(*([nodes]*dimension), indexing="ij")
    points = np.stack([axis.ravel() for axis in axis_points], axis=1)
    axis_weights = np.meshgrid(*([weights]*dimension), indexing="ij")
    tensor_weights = np.prod(np.stack(axis_weights, axis=0), axis=0).ravel()
    return points, tensor_weights


@dataclass(frozen=True)
class BackgroundCell:
    """One background integration cell with physical quadrature data.

    ``connectivity`` records the background element's geometric-node indices
    and is retained as mesh provenance.  RKPM scatter supports are evaluated
    independently at each quadrature point and may extend beyond this list.
    ``points`` and ``weights`` are already mapped to physical
    space: the weights include the cell Jacobian, so ``sum(weights)`` equals the
    physical measure of the cell.
    """

    connectivity: ArrayLike
    points: ArrayLike
    weights: ArrayLike

    def __post_init__(self) -> None:
        connectivity = np.asarray(self.connectivity, dtype=int).reshape(-1)
        points = np.asarray(self.points, dtype=float)
        weights = np.asarray(self.weights, dtype=float).reshape(-1)
        if connectivity.size == 0:
            raise ValueError("connectivity must list at least one background node")
        if np.any(connectivity < 0):
            raise ValueError("connectivity must not contain negative indices")
        if np.unique(connectivity).size != connectivity.size:
            raise ValueError("connectivity must not repeat a background node")
        if points.ndim != 2 or points.shape[1] not in (1, 2, 3):
            raise ValueError(
                "points must have shape (quadrature_point, dimension), dim=1..3")
        if points.shape[0] == 0:
            raise ValueError("points must contain at least one quadrature point")
        if not np.all(np.isfinite(points)):
            raise ValueError("points must be finite")
        if weights.shape != (points.shape[0],):
            raise ValueError("weights must have one entry per quadrature point")
        if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
            raise ValueError("weights must be positive and finite")
        object.__setattr__(self, "connectivity", connectivity.copy())
        object.__setattr__(self, "points", points.copy())
        object.__setattr__(self, "weights", weights.copy())

    @property
    def dimension(self) -> int:
        return int(self.points.shape[1])

    @property
    def measure(self) -> float:
        """Physical length/area/volume represented by the quadrature rule."""
        return float(np.sum(self.weights))


@dataclass(frozen=True)
class GaussIntegrationData:
    """Gauss quadrature over background cells aligned with a model.

    ``number_of_nodes`` is the RKPM model-node count against which this rule will
    assemble. ``background_node_count`` optionally records the independent
    background mesh size and validates cell connectivity.  It defaults to the
    model-node count for backwards compatibility when both meshes share nodes.

    ``cells`` stores one :class:`BackgroundCell` per background cell.  Its
    connectivity indices refer to the background mesh, not to RKPM coefficient
    nodes.
    """

    number_of_nodes: int
    cells: tuple[BackgroundCell, ...]
    background_node_count: int | None = None
    cell_point_offsets: np.ndarray = field(init=False, repr=False)
    scheme_name: ClassVar[str] = "gauss-background-cells"

    def __post_init__(self) -> None:
        node_count = int(self.number_of_nodes)
        if node_count < 1:
            raise ValueError("number_of_nodes must be positive")
        cells = tuple(self.cells)
        if not cells:
            raise ValueError("cells must contain at least one background cell")
        for cell in cells:
            if not isinstance(cell, BackgroundCell):
                raise TypeError("cells must contain BackgroundCell objects")
        dimension = cells[0].dimension
        if any(cell.dimension != dimension for cell in cells):
            raise ValueError("all background cells must share one dimension")
        background_node_count = (
            node_count if self.background_node_count is None
            else int(self.background_node_count))
        if background_node_count < 1:
            raise ValueError("background_node_count must be positive")
        background_indices = np.concatenate(
            [np.asarray(cell.connectivity, dtype=int) for cell in cells])
        if np.any(background_indices >= background_node_count):
            raise ValueError(
                "background-cell connectivity exceeds the background mesh nodes")
        object.__setattr__(self, "number_of_nodes", node_count)
        object.__setattr__(self, "cells", cells)
        object.__setattr__(self, "background_node_count", background_node_count)
        offsets = np.empty(len(cells)+1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(
            np.fromiter(
                (cell.weights.size for cell in cells),
                dtype=np.int64, count=len(cells)),
            out=offsets[1:])
        offsets.setflags(write=False)
        object.__setattr__(self, "cell_point_offsets", offsets)

    @property
    def dimension(self) -> int:
        return int(self.cells[0].dimension)

    @property
    def integration_point_count(self) -> int:
        return int(sum(cell.weights.size for cell in self.cells))

    @property
    def total_measure(self) -> float:
        """Summed physical measure of all background cells."""
        return float(sum(cell.measure for cell in self.cells))

    def flatten(self) -> tuple[np.ndarray, np.ndarray]:
        """Return concatenated ``(points, weights)`` over all cells in order."""
        points = np.concatenate(
            [np.asarray(cell.points, dtype=float) for cell in self.cells], axis=0)
        weights = np.concatenate(
            [np.asarray(cell.weights, dtype=float) for cell in self.cells])
        return points, weights

    def cell_point_slice(self, cell: int) -> slice:
        """Return the flat integration-point slice belonging to one cell."""
        if cell < 0:
            cell += len(self.cells)
        if cell < 0 or cell >= len(self.cells):
            raise IndexError("background cell is out of range")
        return slice(
            int(self.cell_point_offsets[cell]),
            int(self.cell_point_offsets[cell+1]))


__all__ = [
    "BackgroundCell",
    "GaussIntegrationData",
    "tensor_product_gauss_rule",
]
