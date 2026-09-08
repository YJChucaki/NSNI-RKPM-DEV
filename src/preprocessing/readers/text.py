"""Readers for whitespace- or delimiter-separated coordinate files."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..mesh import CellBlock, MeshData


def read_nodes(path: str | Path, *, delimiter: str | None = None) -> np.ndarray:
    """Read node coordinates, preserving a one-node file as rank two."""
    nodes = np.loadtxt(path, delimiter=delimiter, ndmin=2, dtype=float)
    if nodes.shape[1] not in (1, 2, 3):
        raise ValueError("node file must contain one, two or three columns")
    if not np.all(np.isfinite(nodes)):
        raise ValueError("node file contains non-finite coordinates")
    return nodes


def read_connectivity(
        path: str | Path,
        *,
        delimiter: str | None = None,
        index_base: int = 0,
        ) -> np.ndarray:
    """Read integer connectivity and normalize it to zero-based indices."""
    connectivity = np.loadtxt(path, delimiter=delimiter, ndmin=2, dtype=int)
    connectivity = connectivity-int(index_base)
    if connectivity.size and connectivity.min() < 0:
        raise ValueError("connectivity contains an index below the index base")
    return connectivity


def read_mesh(
        nodes_path: str | Path,
        connectivity_path: str | Path | None = None,
        *,
        cell_type: str = "generic",
        delimiter: str | None = None,
        index_base: int = 0,
        ) -> MeshData:
    """Read a simple coordinate file and an optional connectivity file."""
    points = read_nodes(nodes_path, delimiter=delimiter)
    cells: tuple[CellBlock, ...] = ()
    if connectivity_path is not None:
        connectivity = read_connectivity(
            connectivity_path, delimiter=delimiter, index_base=index_base)
        cells = (CellBlock(cell_type, connectivity),)
    return MeshData(points=points, cells=cells)

