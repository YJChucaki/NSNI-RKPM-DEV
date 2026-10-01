"""Structured first-order hexahedral meshes."""

from __future__ import annotations

import numpy as np

from .mesh import CellBlock, MeshData


def create_structured_hex8_mesh(
        lower: np.ndarray,
        upper: np.ndarray,
        intervals: tuple[int, int, int],
        *, include_boundary_faces: bool = False,
        ) -> MeshData:
    """Create an axis-aligned HEX8 mesh using the canonical local-node order."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    counts = np.asarray(intervals)
    if (lower.shape != (3,) or upper.shape != (3,)
            or not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper))
            or np.any(upper <= lower)):
        raise ValueError("lower and upper must be finite ordered 3-D bounds")
    if (counts.shape != (3,) or counts.dtype.kind not in "iu"
            or np.any(counts < 1)):
        raise ValueError("intervals must contain three positive integers")
    nx, ny, nz = (int(value) for value in counts)
    axes = [
        np.linspace(lower[axis], upper[axis], counts[axis]+1)
        for axis in range(3)]
    grid = np.meshgrid(*axes, indexing="ij")
    points = np.column_stack([coordinate.ravel() for coordinate in grid])

    def node(i: int, j: int, k: int) -> int:
        return (i*(ny+1)+j)*(nz+1)+k

    connectivity = np.empty((nx*ny*nz, 8), dtype=np.int64)
    cell = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                connectivity[cell] = (
                    node(i, j, k), node(i+1, j, k),
                    node(i+1, j+1, k), node(i, j+1, k),
                    node(i, j, k+1), node(i+1, j, k+1),
                    node(i+1, j+1, k+1), node(i, j+1, k+1),
                )
                cell += 1
    node_grid = np.arange(len(points)).reshape(nx+1, ny+1, nz+1)
    point_sets = {}
    for axis, name in enumerate("xyz"):
        point_sets[f"{name}_min"] = np.take(node_grid, 0, axis=axis).ravel()
        point_sets[f"{name}_max"] = np.take(node_grid, -1, axis=axis).ravel()
    point_sets["boundary"] = np.unique(np.concatenate(tuple(point_sets.values())))
    cells = [CellBlock("hexahedron", connectivity)]
    cell_sets = {}
    if include_boundary_faces:
        cell_grid = np.arange(nx*ny*nz).reshape(nx, ny, nz)
        specifications = (
            ("x_min", cell_grid[0, :, :].ravel(), (0, 3, 7, 4)),
            ("x_max", cell_grid[-1, :, :].ravel(), (1, 5, 6, 2)),
            ("y_min", cell_grid[:, 0, :].ravel(), (0, 4, 5, 1)),
            ("y_max", cell_grid[:, -1, :].ravel(), (3, 2, 6, 7)),
            ("z_min", cell_grid[:, :, 0].ravel(), (0, 1, 2, 3)),
            ("z_max", cell_grid[:, :, -1].ravel(), (4, 7, 6, 5)),
        )
        faces = []
        volume_count = connectivity.shape[0]
        for name, cell_indices, local_nodes in specifications:
            start = volume_count+len(faces)
            faces.extend(connectivity[cell_indices][:, local_nodes])
            cell_sets[name] = np.arange(start, volume_count+len(faces))
        cells.append(CellBlock("quad", np.asarray(faces, dtype=np.int64)))
        cell_sets["boundary"] = np.arange(volume_count, volume_count+len(faces))
    return MeshData(
        points=points,
        cells=tuple(cells),
        point_sets=point_sets,
        cell_sets=cell_sets,
    )


__all__ = ["create_structured_hex8_mesh"]
