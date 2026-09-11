"""Nodal integration data constructed from mesh topology."""

from __future__ import annotations

import numpy as np

from integration.nodal import NodalIntegrationData

from .mesh import MeshData


_CELL_CORNERS = {
    "triangle": 3,
    "quad": 4,
}

_CELL_EDGES = {
    "triangle": ((0, 1), (1, 2), (2, 0)),
    "quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "tetra": ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)),
    "hexahedron": (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ),
}

_CELL_FACES = {
    "tetra": (
        (0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0),
    ),
    "hexahedron": (
        (0, 1, 2, 3), (4, 7, 6, 5),
        (0, 4, 5, 1), (1, 5, 6, 2),
        (2, 6, 7, 3), (3, 7, 4, 0),
    ),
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


def _tetrahedron_raw_moments(
        vertices: np.ndarray,
        ) -> tuple[float, np.ndarray, np.ndarray]:
    """Return volume and normalized global first/second tetra moments."""
    jacobian = np.column_stack((
        vertices[1]-vertices[0],
        vertices[2]-vertices[0],
        vertices[3]-vertices[0],
    ))
    volume = abs(float(np.linalg.det(jacobian)))/6.0
    if volume <= 1.0e-24:
        raise ValueError("mesh contains a zero-volume integration subcell")
    vertex_sum = np.sum(vertices, axis=0)
    first = vertex_sum/4.0
    second = (
        np.outer(vertex_sum, vertex_sum)+vertices.T @ vertices
    )/20.0
    return volume, first, second


def _nodal_integration_3d(mesh: MeshData) -> NodalIntegrationData:
    """Build a barycentric median-dual quadrature from tet4/hex8 cells."""
    count = mesh.points.shape[0]
    volumes = np.zeros(count)
    global_first = np.zeros((count, 3))
    global_second = np.zeros((count, 3, 3))
    supported_blocks = 0
    for block in mesh.cells:
        faces = _CELL_FACES.get(block.cell_type)
        if faces is None:
            continue
        supported_blocks += 1
        corner_count = 4 if block.cell_type == "tetra" else 8
        for connectivity in block.connectivity:
            corners = np.asarray(connectivity[:corner_count], dtype=int)
            vertices = mesh.points[corners]
            cell_center = np.mean(vertices, axis=0)
            for local_node, node in enumerate(corners):
                point = vertices[local_node]
                for face in faces:
                    if local_node not in face:
                        continue
                    position = face.index(local_node)
                    neighbors = (
                        face[(position-1) % len(face)],
                        face[(position+1) % len(face)],
                    )
                    face_center = np.mean(vertices[np.asarray(face)], axis=0)
                    for neighbor in neighbors:
                        edge_center = 0.5*(point+vertices[neighbor])
                        subcell = np.asarray((
                            point, edge_center, face_center, cell_center,
                        ))
                        volume, first, second = _tetrahedron_raw_moments(subcell)
                        volumes[node] += volume
                        global_first[node] += volume*first
                        global_second[node] += volume*second
    if supported_blocks == 0:
        raise ValueError("mesh has no supported tetrahedral or hexahedral cells")
    indices = np.flatnonzero(volumes > 0.0)
    if indices.size != count:
        missing = np.flatnonzero(volumes <= 0.0)
        raise ValueError(
            "mesh contains nodes outside supported 3-D cells: "
            +", ".join(str(int(index)) for index in missing[:8]))
    centroids = global_first/volumes[:, None]
    mean_second = global_second/volumes[:, None, None]
    relative_first = centroids-mesh.points
    relative_second = (
        mean_second
        - np.einsum("ni,nj->nij", mesh.points, centroids)
        - np.einsum("ni,nj->nij", centroids, mesh.points)
        + np.einsum("ni,nj->nij", mesh.points, mesh.points)
    )
    relative_second = 0.5*(relative_second+relative_second.swapaxes(1, 2))
    return NodalIntegrationData(
        indices, volumes, relative_first, relative_second)


def nodal_integration_from_mesh(mesh: MeshData) -> NodalIntegrationData:
    """Build a median-dual nodal quadrature from supported mesh cells.

    Two-dimensional triangle/quad cells are split using adjacent edge
    midpoints and the element centroid. Three-dimensional tet4/hex8 cells use
    the barycentric vertex--edge--face--cell subdivision. The returned first
    and second moments are normalized and measured about each mesh node.
    """
    if not isinstance(mesh, MeshData):
        raise TypeError("mesh must be MeshData")
    if mesh.points.shape[1] == 3:
        return _nodal_integration_3d(mesh)
    if mesh.points.shape[1] != 2:
        raise ValueError("mesh nodal integration requires 2-D or 3-D points")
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
    """Return the median unique corner-edge length of a supported mesh."""
    if not isinstance(mesh, MeshData):
        raise TypeError("mesh must be MeshData")
    edges: set[tuple[int, int]] = set()
    for block in mesh.cells:
        cell_edges = _CELL_EDGES.get(block.cell_type)
        if cell_edges is None:
            continue
        for connectivity in block.connectivity:
            for local_first, local_second in cell_edges:
                first = connectivity[local_first]
                second = connectivity[local_second]
                edges.add(tuple(sorted((int(first), int(second)))))
    if not edges:
        raise ValueError("mesh has no supported cell edges")
    pairs = np.asarray(sorted(edges), dtype=int)
    lengths = np.linalg.norm(
        mesh.points[pairs[:, 1]]-mesh.points[pairs[:, 0]], axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("mesh contains an invalid cell edge")
    return float(np.median(lengths))


__all__ = ["mesh_characteristic_spacing", "nodal_integration_from_mesh"]
