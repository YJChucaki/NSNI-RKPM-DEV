"""Background-cell Gauss quadrature constructed from reader-neutral meshes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from integration.background_cells import (
    BackgroundCell,
    GaussIntegrationData,
    tensor_product_gauss_rule,
)

from .mesh import MeshData
from .readers.gmsh import read_msh


_CELL_DIMENSION = {
    "vertex": 0,
    "line": 1,
    "line3": 1,
    "triangle": 2,
    "triangle6": 2,
    "quad": 2,
    "quad8": 2,
    "quad9": 2,
    "tetra": 3,
    "tetra10": 3,
    "hexahedron": 3,
    "hexahedron20": 3,
    "hexahedron27": 3,
    "wedge": 3,
    "wedge15": 3,
    "pyramid": 3,
    "pyramid13": 3,
}

_SUPPORTED_CORNERS = {
    "line": 2,
    "triangle": 3,
    "quad": 4,
    "tetra": 4,
    "hexahedron": 8,
}


def _simplex_rule(order: int, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Return degree-one or degree-two rules on a unit simplex."""
    if order not in (1, 2):
        raise ValueError(
            "triangle and tetrahedron Gauss rules currently support order 1 or 2")
    if dimension == 2:
        if order == 1:
            return np.array([[1.0/3.0, 1.0/3.0]]), np.array([0.5])
        return np.array([
            [1.0/6.0, 1.0/6.0],
            [2.0/3.0, 1.0/6.0],
            [1.0/6.0, 2.0/3.0],
        ]), np.full(3, 1.0/6.0)
    if dimension == 3:
        if order == 1:
            return np.array([[0.25, 0.25, 0.25]]), np.array([1.0/6.0])
        a = 0.5854101966249685
        b = 0.1381966011250105
        return np.array([
            [b, b, b], [a, b, b], [b, a, b], [b, b, a],
        ]), np.full(4, 1.0/24.0)
    raise ValueError("simplex dimension must be 2 or 3")


def _map_line(vertices: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    reference, weights = tensor_product_gauss_rule(order, 1)
    xi = reference[:, 0]
    points = 0.5*((1.0-xi[:, None])*vertices[0]
                  +(1.0+xi[:, None])*vertices[1])
    jacobian = 0.5*float(np.linalg.norm(vertices[1]-vertices[0]))
    return points, jacobian*weights


def _map_simplex(
        vertices: np.ndarray, order: int,
        ) -> tuple[np.ndarray, np.ndarray]:
    dimension = vertices.shape[1]
    reference, weights = _simplex_rule(order, dimension)
    jacobian = np.column_stack(
        [vertices[index]-vertices[0] for index in range(1, dimension+1)])
    determinant = abs(float(np.linalg.det(jacobian)))
    points = vertices[0]+reference @ jacobian.T
    return points, determinant*weights


def _tensor_shape(
        reference: np.ndarray, signs: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Return multilinear tensor-element shapes and reference gradients."""
    point_count, dimension = reference.shape
    node_count = signs.shape[0]
    values = np.ones((point_count, node_count))
    gradients = np.ones((point_count, node_count, dimension))
    for axis in range(dimension):
        factor = 0.5*(1.0+reference[:, axis, None]*signs[None, :, axis])
        values *= factor
        for derivative in range(dimension):
            gradients[:, :, derivative] *= (
                0.5*signs[None, :, axis] if axis == derivative else factor)
    return values, gradients


def _map_tensor(
        vertices: np.ndarray, order: int,
        ) -> tuple[np.ndarray, np.ndarray]:
    dimension = vertices.shape[1]
    reference, reference_weights = tensor_product_gauss_rule(order, dimension)
    signs = (np.array([
        [-1, -1], [1, -1], [1, 1], [-1, 1],
    ]) if dimension == 2 else np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ]))
    shapes, gradients = _tensor_shape(reference, signs)
    points = shapes @ vertices
    weights = np.empty(reference_weights.size)
    for point in range(reference_weights.size):
        jacobian = vertices.T @ gradients[point]
        weights[point] = reference_weights[point]*abs(float(np.linalg.det(jacobian)))
    return points, weights


def _cell_quadrature(
        cell_type: str, vertices: np.ndarray, order: int,
        ) -> tuple[np.ndarray, np.ndarray]:
    if cell_type == "line":
        return _map_line(vertices, order)
    if cell_type in ("triangle", "tetra"):
        return _map_simplex(vertices, order)
    if cell_type in ("quad", "hexahedron"):
        return _map_tensor(vertices, order)
    raise ValueError(f"unsupported Gauss background cell type: {cell_type!r}")


def gauss_integration_from_mesh(
        mesh: MeshData, order: int = 2, *, cell_set: str | None = None,
        number_of_nodes: int | None = None,
        ) -> GaussIntegrationData:
    """Build physical Gauss points and weights from Gmsh/``MeshData`` cells.

    Only elements whose topological dimension equals ``mesh.points``' spatial
    dimension are integrated, so boundary line/surface elements in a Gmsh file
    are ignored.  ``cell_set`` may name a Gmsh physical group exposed through
    :attr:`MeshData.cell_sets`.  ``number_of_nodes`` is the independent RKPM
    coefficient-node count; omit it when the background and RKPM meshes share
    the same nodes.

    Linear line, triangle, quadrilateral, tetrahedral and hexahedral elements
    are supported.  Higher-order and wedge/pyramid domain elements are rejected
    explicitly rather than being silently reduced to their corner geometry.
    """
    if not isinstance(mesh, MeshData):
        raise TypeError("mesh must be MeshData")
    if isinstance(order, bool) or int(order) != order or int(order) < 1:
        raise ValueError("order must be a positive integer")
    order = int(order)
    dimension = mesh.points.shape[1]
    selected = None
    if cell_set is not None:
        if cell_set not in mesh.cell_sets:
            raise KeyError(f"unknown mesh cell set: {cell_set!r}")
        selected = set(map(int, mesh.cell_sets[cell_set]))

    cells: list[BackgroundCell] = []
    global_cell = 0
    unsupported: set[str] = set()
    for block in mesh.cells:
        block_dimension = _CELL_DIMENSION.get(block.cell_type)
        for connectivity in block.connectivity:
            use = (block_dimension == dimension
                   and (selected is None or global_cell in selected))
            global_cell += 1
            if not use:
                continue
            corner_count = _SUPPORTED_CORNERS.get(block.cell_type)
            if corner_count is None:
                unsupported.add(block.cell_type)
                continue
            corners = np.asarray(connectivity[:corner_count], dtype=int)
            points, weights = _cell_quadrature(
                block.cell_type, mesh.points[corners], order)
            if not np.all(np.isfinite(weights)) or np.any(weights <= 1.0e-24):
                raise ValueError(
                    f"mesh contains a degenerate {block.cell_type} cell")
            cells.append(BackgroundCell(corners, points, weights))
    if unsupported:
        raise ValueError(
            "unsupported domain cell types for Gauss integration: "
            +", ".join(sorted(unsupported)))
    if not cells:
        suffix = "" if cell_set is None else f" in cell set {cell_set!r}"
        raise ValueError(
            f"mesh has no supported {dimension}-D cells{suffix}")
    model_node_count = (
        mesh.points.shape[0] if number_of_nodes is None else int(number_of_nodes))
    if model_node_count < 1:
        raise ValueError("number_of_nodes must be positive")
    return GaussIntegrationData(
        model_node_count, tuple(cells), background_node_count=mesh.points.shape[0])


def gauss_integration_from_msh(
        path: str | Path, order: int = 2, *, dimension: int | None = None,
        cell_set: str | None = None, number_of_nodes: int | None = None,
        ) -> tuple[MeshData, GaussIntegrationData]:
    """Read an ASCII Gmsh file and construct its background Gauss rule.

    The returned mesh contains the background geometry.  Pass the RKPM model's
    node count through ``number_of_nodes`` when its particles are independent
    of that mesh.
    """
    mesh = read_msh(path, dimension=dimension)
    return mesh, gauss_integration_from_mesh(
        mesh, order=order, cell_set=cell_set,
        number_of_nodes=number_of_nodes)


__all__ = ["gauss_integration_from_mesh", "gauss_integration_from_msh"]
