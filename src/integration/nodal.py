"""Typed data produced by nodal integration preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class NodalIntegrationData:
    """Nodal weights and normalized cell moments.

    Arrays are aligned with all model nodes; ``indices`` selects the active
    integration nodes.  Entries outside ``indices`` may be zero, which is the
    convention used for fictitious or ghost particles.

    The class implements the :class:`~integration.base.IntegrationScheme`
    contract.  By default the nodes themselves are the integration points.
    ``points`` may explicitly store one control-volume centroid per node when
    a centered nodal rule evaluates the approximation there instead.
    """

    indices: ArrayLike
    volumes: ArrayLike
    first_moments: ArrayLike
    second_moments: ArrayLike
    points: ArrayLike | None = None
    scheme_name: ClassVar[str] = "nodal"

    def __post_init__(self) -> None:
        indices = np.asarray(self.indices, dtype=int).reshape(-1)
        volumes = np.asarray(self.volumes, dtype=float)
        first = np.asarray(self.first_moments, dtype=float)
        second = np.asarray(self.second_moments, dtype=float)
        points = (
            None if self.points is None
            else np.asarray(self.points, dtype=float))
        if volumes.ndim != 1 or volumes.size == 0:
            raise ValueError("volumes must be a non-empty one-dimensional array")
        if first.ndim != 2 or first.shape[0] != volumes.size:
            raise ValueError("first_moments must have shape (node_count, dimension)")
        dimension = first.shape[1]
        if dimension not in (1, 2, 3):
            raise ValueError("integration dimension must be 1, 2, or 3")
        if second.shape != (volumes.size, dimension, dimension):
            raise ValueError(
                "second_moments must have shape (node_count, dimension, dimension)")
        if points is not None and points.shape != (volumes.size, dimension):
            raise ValueError(
                "points must have shape (node_count, dimension)")
        if indices.size == 0:
            raise ValueError("indices must contain at least one integration node")
        if np.any(indices < 0) or np.any(indices >= volumes.size):
            raise ValueError("indices contain an invalid node index")
        if np.unique(indices).size != indices.size:
            raise ValueError("indices must be unique")
        if not (np.all(np.isfinite(volumes))
                and np.all(np.isfinite(first))
                and np.all(np.isfinite(second))
                and (points is None or np.all(np.isfinite(points)))):
            raise ValueError("integration data must be finite")
        if np.any(volumes < 0.0) or np.any(volumes[indices] <= 0.0):
            raise ValueError("active integration volumes must be positive")
        if not np.allclose(second, second.swapaxes(1, 2), rtol=1.0e-12, atol=1.0e-14):
            raise ValueError("second_moments must be symmetric")
        object.__setattr__(self, "indices", indices.copy())
        object.__setattr__(self, "volumes", volumes.copy())
        object.__setattr__(self, "first_moments", first.copy())
        object.__setattr__(self, "second_moments", second.copy())
        object.__setattr__(self, "points", None if points is None else points.copy())

    @property
    def number_of_nodes(self) -> int:
        return int(self.volumes.size)

    @property
    def dimension(self) -> int:
        return int(self.first_moments.shape[1])

    @property
    def integration_point_count(self) -> int:
        return int(self.indices.size)

    @property
    def active(self) -> np.ndarray:
        mask = np.zeros(self.number_of_nodes, dtype=bool)
        mask[self.indices] = True
        return mask
