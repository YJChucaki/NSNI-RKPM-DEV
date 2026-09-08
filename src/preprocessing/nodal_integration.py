"""Nodal integration data constructed from two-dimensional mesh topology."""

from __future__ import annotations

import numpy as np

from integration.nodal import NodalIntegrationData

from .mesh import MeshData


_CELL_CORNERS = {
    "triangle": 3,
    "quad": 4,
}


def _polygon_moments(
        polygon: np.ndarray,
        center: np.ndarray,
        ) -> tuple[float, np.ndarray, np.ndarray]:
    x, y = polygon[:, 0], polygon[:, 1]
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    cross = x*next_y-next_x*y
    signed_area = 0.5*np.sum(cross)
    if abs(signed_area) <= 1.0e-20:
        raise ValueError("mesh contains a zero-area integration subcell")
    if signed_area < 0.0:
        cross = -cross
        signed_area = -signed_area
    mean_x = np.sum((x+next_x)*cross)/(6.0*signed_area)
    mean_y = np.sum((y+next_y)*cross)/(6.0*signed_area)
    mean_xx = np.sum(
        (x*x+x*next_x+next_x*next_x)*cross)/(12.0*signed_area)
    mean_yy = np.sum(
        (y*y+y*next_y+next_y*next_y)*cross)/(12.0*signed_area)
    mean_xy = np.sum(
        (2.0*x*y+x*next_y+next_x*y+2.0*next_x*next_y)*cross
        )/(24.0*signed_area)
    first = np.array([mean_x-center[0], mean_y-center[1]])
    second = np.array([
        [mean_xx-2.0*center[0]*mean_x+center[0]**2,
         mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1]],
        [mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1],
         mean_yy-2.0*center[1]*mean_y+center[1]**2],
    ])
    return signed_area, first, second


def nodal_integration_from_mesh(mesh: MeshData) -> NodalIntegrationData:
    """Build a median-dual nodal quadrature from triangle/quad cells.

    Every element is split between its corner nodes using the element centroid
    and adjacent edge midpoints. The resulting control-volume area and its
    normalized first and second moments are accumulated about each node.
    """
    if not isinstance(mesh, MeshData):
        raise TypeError("mesh must be MeshData")
    if mesh.points.shape[1] != 2:
        raise ValueError("mesh nodal integration currently requires 2-D points")
    count = mesh.points.shape[0]
    volumes = np.zeros(count)
    raw_first = np.zeros((count, 2))
    raw_second = np.zeros((count, 2, 2))
    supported_blocks = 0
    for block in mesh.cells:
        corner_count = _CELL_CORNERS.get(block.cell_type)
        if corner_count is None:
            continue
        supported_blocks += 1
        for connectivity in block.connectivity:
            corners = np.asarray(connectivity[:corner_count], dtype=int)
            polygon = mesh.points[corners]
            centroid = np.mean(polygon, axis=0)
            for local_index, node in enumerate(corners):
                previous_point = polygon[(local_index-1) % corner_count]
                point = polygon[local_index]
                next_point = polygon[(local_index+1) % corner_count]
                subcell = np.array([
                    point,
                    0.5*(point+next_point),
                    centroid,
                    0.5*(previous_point+point),
                ])
                area, first, second = _polygon_moments(
                    subcell, mesh.points[node])
                volumes[node] += area
                raw_first[node] += area*first
                raw_second[node] += area*second
    if supported_blocks == 0:
        raise ValueError("mesh has no supported triangle or quadrilateral cells")
    indices = np.flatnonzero(volumes > 0.0)
    if indices.size != count:
        missing = np.flatnonzero(volumes <= 0.0)
        raise ValueError(
            "mesh contains nodes outside supported 2-D cells: "
            +", ".join(str(int(index)) for index in missing[:8]))
    first = np.zeros_like(raw_first)
    second = np.zeros_like(raw_second)
    first[indices] = raw_first[indices]/volumes[indices, None]
    second[indices] = raw_second[indices]/volumes[indices, None, None]
    second = 0.5*(second+second.swapaxes(1, 2))
    return NodalIntegrationData(indices, volumes, first, second)


def mesh_characteristic_spacing(mesh: MeshData) -> float:
    """Return the median unique corner-edge length of a two-dimensional mesh."""
    if not isinstance(mesh, MeshData):
        raise TypeError("mesh must be MeshData")
    edges: set[tuple[int, int]] = set()
    for block in mesh.cells:
        corner_count = _CELL_CORNERS.get(block.cell_type)
        if corner_count is None:
            continue
        for connectivity in block.connectivity:
            corners = connectivity[:corner_count]
            for index, first in enumerate(corners):
                second = corners[(index+1) % corner_count]
                edges.add(tuple(sorted((int(first), int(second)))))
    if not edges:
        raise ValueError("mesh has no supported 2-D cell edges")
    pairs = np.asarray(sorted(edges), dtype=int)
    lengths = np.linalg.norm(
        mesh.points[pairs[:, 1]]-mesh.points[pairs[:, 0]], axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("mesh contains an invalid cell edge")
    return float(np.median(lengths))


__all__ = ["mesh_characteristic_spacing", "nodal_integration_from_mesh"]
