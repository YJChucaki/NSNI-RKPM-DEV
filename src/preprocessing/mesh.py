"""Neutral mesh containers used by preprocessing readers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class CellBlock:
    """Connectivity block whose rows share one cell type."""

    cell_type: str
    connectivity: np.ndarray

    def __post_init__(self) -> None:
        connectivity = np.asarray(self.connectivity, dtype=int)
        if connectivity.ndim != 2:
            raise ValueError("cell connectivity must be a rank-two array")
        if connectivity.size and connectivity.min() < 0:
            raise ValueError("cell connectivity cannot contain negative indices")
        object.__setattr__(self, "connectivity", connectivity)


@dataclass(frozen=True)
class MeshData:
    """Reader-neutral mesh containing coordinates, topology and named sets.

    ``cell_sets`` contains zero-based indices into all cell blocks concatenated
    in their stored order.
    """

    points: np.ndarray
    cells: tuple[CellBlock, ...] = ()
    point_sets: Mapping[str, np.ndarray] = field(default_factory=dict)
    cell_sets: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=float)
        if points.ndim != 2 or points.shape[1] not in (1, 2, 3):
            raise ValueError("mesh points must have shape (count, dimension)")
        if points.shape[0] == 0 or not np.all(np.isfinite(points)):
            raise ValueError("mesh points must be non-empty and finite")
        for block in self.cells:
            if block.connectivity.size and block.connectivity.max() >= len(points):
                raise ValueError("cell connectivity references a missing point")
        object.__setattr__(self, "points", points)
        point_sets = {}
        for name, indices in self.point_sets.items():
            values = np.asarray(indices, dtype=int).reshape(-1)
            if values.size and (values.min() < 0 or values.max() >= len(points)):
                raise ValueError(f"point set {name!r} contains an invalid index")
            point_sets[str(name)] = np.unique(values)
        cell_count = sum(block.connectivity.shape[0] for block in self.cells)
        cell_sets = {}
        for name, indices in self.cell_sets.items():
            values = np.asarray(indices, dtype=int).reshape(-1)
            if values.size and (
                    values.min() < 0 or values.max() >= cell_count):
                raise ValueError(f"cell set {name!r} contains an invalid index")
            cell_sets[str(name)] = np.unique(values)
        object.__setattr__(self, "point_sets", point_sets)
        object.__setattr__(self, "cell_sets", cell_sets)
