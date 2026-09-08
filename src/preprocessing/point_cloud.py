"""Point-cloud representation for meshfree approximation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class PointCloud:
    points: np.ndarray
    point_sets: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        points = np.asarray(self.points, dtype=float)
        if points.ndim != 2 or points.shape[1] not in (1, 2, 3):
            raise ValueError("point cloud must have shape (count, dimension)")
        if points.shape[0] == 0 or not np.all(np.isfinite(points)):
            raise ValueError("point cloud must be non-empty and finite")
        object.__setattr__(self, "points", points)

