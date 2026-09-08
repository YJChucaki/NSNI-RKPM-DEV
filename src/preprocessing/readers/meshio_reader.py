"""Optional adapter for formats supported by :mod:`meshio`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..mesh import CellBlock, MeshData


def read_meshio(path: str | Path, *, dimension: int | None = None) -> MeshData:
    """Read Gmsh, VTK, Exodus and other meshio-supported formats."""
    try:
        import meshio
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "read_meshio requires the optional 'meshio' dependency") from error
    source = meshio.read(path)
    points = np.asarray(source.points, dtype=float)
    if dimension is not None:
        if dimension not in (1, 2, 3):
            raise ValueError("dimension must be one, two or three")
        points = points[:, :dimension]
    cells = tuple(
        CellBlock(block.type, np.asarray(block.data, dtype=int))
        for block in source.cells)
    point_sets = {
        name: np.asarray(indices, dtype=int)
        for name, indices in source.point_sets.items()
    }
    return MeshData(points=points, cells=cells, point_sets=point_sets)

