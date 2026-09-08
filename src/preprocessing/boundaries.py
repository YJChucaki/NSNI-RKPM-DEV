"""Geometry-only boundary classification and constraint helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EssentialDofData:
    """Essential-boundary mask and the corresponding free/fixed DOF indices."""

    essential_bc_flag: np.ndarray
    dof_node_flag: np.ndarray
    nondof_ind: np.ndarray
    dof_ind: np.ndarray
    dof_node_ind: np.ndarray


def points_in_polygon(
        points: np.ndarray, vertices: np.ndarray, *, tolerance: float = 1.0e-10
        ) -> np.ndarray:
    """Return whether each 2-D point lies inside or on a polygon boundary.

    This replaces the legacy ``matplotlib.path.Path.contains_points`` use so
    boundary-condition construction does not require a plotting backend.
    """
    query = np.asarray(points, dtype=float)
    polygon = np.asarray(vertices, dtype=float)
    if query.ndim != 2 or query.shape[1] != 2:
        raise ValueError("points must have shape (count, 2)")
    if polygon.ndim != 2 or polygon.shape[1] != 2 or polygon.shape[0] < 3:
        raise ValueError("polygon vertices must have shape (count, 2), count >= 3")

    start = polygon
    end = np.roll(polygon, -1, axis=0)
    edge = end-start
    relative = query[:, None, :]-start[None, :, :]
    cross = edge[None, :, 0]*relative[:, :, 1]-edge[None, :, 1]*relative[:, :, 0]
    edge_length = np.linalg.norm(edge, axis=1)
    projection = np.sum(relative*edge[None, :, :], axis=2)
    on_edge = ((np.abs(cross) <= tolerance*np.maximum(edge_length, 1.0))
               & (projection >= -tolerance)
               & (projection <= np.sum(edge*edge, axis=1)+tolerance))

    y = query[:, None, 1]
    x = query[:, None, 0]
    y0, y1 = start[:, 1], end[:, 1]
    x0, x1 = start[:, 0], end[:, 0]
    crosses_ray = ((y0 > y) != (y1 > y))
    intersection_x = (x1-x0)*(y-y0)/(y1-y0+np.finfo(float).eps)+x0
    inside = np.logical_xor.reduce(crosses_ray & (x < intersection_x), axis=1)
    return inside | np.any(on_edge, axis=1)


def build_essential_dof_data(
        nodes: np.ndarray, dimension: int, boundary_vertices,
        boundary_coordinates, *, tolerance: float = 1.0e-10,
        ) -> EssentialDofData:
    """Build the legacy essential-boundary mask and degree-of-freedom arrays.

    ``boundary_vertices`` and ``boundary_coordinates`` are parallel sequences:
    each polygon constrains the coordinate indices supplied at the same position.
    The returned arrays retain the layout expected by the legacy PD and RKPM
    implementations.
    """
    point_array = np.asarray(nodes, dtype=float)
    if point_array.ndim != 2 or point_array.shape[1] != dimension:
        raise ValueError("nodes must have shape (count, dimension)")

    essential_bc_flag = np.zeros((point_array.shape[0], dimension), dtype=bool)
    for vertices, coordinates in zip(boundary_vertices, boundary_coordinates):
        contained = points_in_polygon(point_array, vertices, tolerance=tolerance)
        for coordinate in coordinates:
            if coordinate < 0 or coordinate >= dimension:
                raise ValueError("boundary coordinate index is outside the model dimension")
            essential_bc_flag[:, coordinate] |= contained

    dof_node_flag = ~essential_bc_flag
    return EssentialDofData(
        essential_bc_flag=essential_bc_flag,
        dof_node_flag=dof_node_flag,
        nondof_ind=np.flatnonzero(~dof_node_flag.ravel()),
        dof_ind=np.flatnonzero(dof_node_flag.ravel()),
        dof_node_ind=np.flatnonzero(dof_node_flag.any(axis=1)),
    )
