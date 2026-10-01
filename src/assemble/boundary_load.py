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
    """Integrate a prescribed load over a 2-D line or 3-D QUAD4 group.

    Specify exactly one of ``pressure`` or ``traction``. Positive pressure
    acts into the material (``-p*n_out``); traction is a global vector with
    the mesh dimension.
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
    if mesh.points.shape[1] == 3:
        return _assemble_quad4_boundary_load(
            mesh, physical_group, pressure=pressure, traction=traction)
    if mesh.points.shape[1] != 2:
        raise ValueError("boundary load assembly requires a 2-D or 3-D mesh")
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


_HEX8_FACES = (
    (0, 1, 2, 3), (4, 5, 6, 7),
    (0, 1, 5, 4), (1, 2, 6, 5),
    (2, 3, 7, 6), (3, 0, 4, 7),
)


def _assemble_quad4_boundary_load(
        mesh: MeshData, physical_group: str, *, pressure, traction) -> np.ndarray:
    """Integrate reference-configuration loads on selected QUAD4 faces."""
    if (pressure is None) == (traction is None):
        raise ValueError("specify exactly one of pressure or traction")
    if physical_group not in mesh.cell_sets:
        raise ValueError(f"unknown boundary group {physical_group!r}")
    selected = mesh.cell_sets[physical_group]
    if len(selected) == 0:
        raise ValueError(f"boundary group {physical_group!r} is empty")
    faces = []
    offset = 0
    for block in mesh.cells:
        local = selected[(selected >= offset) &
                         (selected < offset+len(block.connectivity))]-offset
        if len(local):
            if block.cell_type != "quad" or block.connectivity.shape[1] != 4:
                raise ValueError("3-D boundary group must contain QUAD4 faces only")
            faces.extend(block.connectivity[local])
        offset += len(block.connectivity)
    if not faces:
        raise ValueError("3-D boundary group contains no QUAD4 faces")

    adjacent_centers = defaultdict(list)
    selected_faces = {tuple(sorted(face)) for face in faces}
    for block in mesh.cells:
        if block.cell_type != "hexahedron" or block.connectivity.shape[1] != 8:
            continue
        for cell in block.connectivity:
            center = mesh.points[cell].mean(axis=0)
            for local_face in _HEX8_FACES:
                key = tuple(sorted(cell[list(local_face)]))
                if key in selected_faces:
                    adjacent_centers[key].append(center)

    signs = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    gauss = (-1./np.sqrt(3.), 1./np.sqrt(3.))
    force = np.zeros_like(mesh.points)
    for face in faces:
        coordinates = mesh.points[face]
        centers = adjacent_centers[tuple(sorted(face))]
        if len(centers) != 1:
            raise ValueError("boundary QUAD4 needs exactly one adjacent HEX8 element")
        for xi in gauss:
            for eta in gauss:
                reference = np.array([xi, eta])
                factors = 1.0+reference[None, :]*signs
                shape = np.prod(factors, axis=1)/4.0
                derivatives = np.column_stack((
                    signs[:, 0]*factors[:, 1]/4.0,
                    signs[:, 1]*factors[:, 0]/4.0,
                ))
                point = shape @ coordinates
                tangents = coordinates.T @ derivatives
                area_vector = np.cross(tangents[:, 0], tangents[:, 1])
                area = float(np.linalg.norm(area_vector))
                if not np.isfinite(area) or area <= 0.0:
                    raise ValueError("boundary group contains a degenerate QUAD4 face")
                if pressure is not None:
                    # Orient the area vector into the unique adjacent solid;
                    # positive pressure acts into the material.
                    if np.dot(area_vector, centers[0]-point) < 0.0:
                        area_vector = -area_vector
                    value = pressure(point) if callable(pressure) else pressure
                    load = float(value)*area_vector
                else:
                    value = traction(point) if callable(traction) else traction
                    traction_value = np.asarray(value, dtype=float)
                    if (traction_value.shape != (3,)
                            or not np.all(np.isfinite(traction_value))):
                        raise ValueError("boundary traction must be a finite 3D vector")
                    load = traction_value*area
                if not np.all(np.isfinite(load)):
                    raise ValueError("boundary pressure must be finite")
                np.add.at(force, face, shape[:, None]*load)
    return force.reshape(-1)
