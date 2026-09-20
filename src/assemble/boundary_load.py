"""Natural loads on named mesh boundary groups."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from preprocessing.mesh import MeshData


def assemble_boundary_load(
    mesh: MeshData,
    physical_group: str,
    *,
    pressure: float | Callable[[np.ndarray], float] | None = None,
    traction: ArrayLike | Callable[[np.ndarray], ArrayLike] | None = None,
) -> np.ndarray:
    """Integrate a prescribed load over a 2D physical line group.

    Specify exactly one of ``pressure`` or ``traction``. Positive pressure
    acts into the material (``-p*n_out``); traction is a global (x, y) vector.
    Either may be a function evaluated at a quadrature point of shape (2,).
    The result is a flat, node-major force vector per unit out-of-plane
    thickness. Contributions from multiple groups can be added.

    Uses the actual two-node line connectivity in ``mesh.cell_sets``, linear
    edge shape functions and two-point Gauss integration. Pressure normals
    are oriented using the unique adjacent triangle or quadrilateral, so line
    ordering and orientation do not matter. Loads are prescribed on the input
    geometry, not follower loads, and are distributed to edge nodes (not
    projected through meshfree shape functions).
    """
    if mesh.points.shape[1] != 2:
        raise ValueError("boundary load assembly currently requires a 2D mesh")
    if (pressure is None) == (traction is None):
        raise ValueError("specify exactly one of pressure or traction")
    selected = mesh.cell_sets[physical_group]
    if len(selected) == 0:
        raise ValueError(f"boundary group {physical_group!r} is empty")

    edges = []
    offset = 0
    for block in mesh.cells:
        local = selected[(selected >= offset) &
                         (selected < offset + len(block.connectivity))] - offset
        if len(local):
            if block.cell_type != "line" or block.connectivity.shape[1] != 2:
                raise ValueError("boundary group must contain two-node lines only")
            edges.extend(block.connectivity[local])
        offset += len(block.connectivity)

    adjacent_centers = defaultdict(list)
    if pressure is not None:
        selected_edges = {tuple(sorted(edge)) for edge in edges}
        for block in mesh.cells:
            if block.cell_type not in ("triangle", "quad"):
                continue
            for cell in block.connectivity:
                for a, b in zip(cell, np.roll(cell, -1)):
                    key = tuple(sorted((a, b)))
                    if key in selected_edges:
                        adjacent_centers[key].append(mesh.points[cell].mean(axis=0))

    force = np.zeros_like(mesh.points)
    for edge in edges:
        coordinates = mesh.points[edge]
        tangent = coordinates[1] - coordinates[0]
        length = np.linalg.norm(tangent)
        if length == 0:
            raise ValueError("boundary group contains a zero-length line")
        if pressure is not None:
            centers = adjacent_centers[tuple(sorted(edge))]
            if len(centers) != 1:
                raise ValueError("pressure edge needs exactly one adjacent triangle or quad")
            inward = np.array([-tangent[1], tangent[0]]) / length
            if np.dot(inward, centers[0] - coordinates.mean(axis=0)) < 0:
                inward = -inward
        for xi in (-1 / np.sqrt(3), 1 / np.sqrt(3)):
            shape = np.array([(1 - xi) / 2, (1 + xi) / 2])
            point = shape @ coordinates
            if pressure is not None:
                value = pressure(point) if callable(pressure) else pressure
                load = float(value) * inward
            else:
                value = traction(point) if callable(traction) else traction
                load = np.asarray(value, dtype=float)
            if load.shape != (2,) or not np.all(np.isfinite(load)):
                raise ValueError("boundary traction must be a finite 2D vector")
            np.add.at(force, edge, shape[:, None] * load * length / 2)
    return force.reshape(-1)
