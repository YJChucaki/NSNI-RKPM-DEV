"""Mesh metadata shared by the RKPM and FEM twist discretizations."""
from __future__ import annotations
import numpy as np
from core import ComputationalModel
from preprocessing import MeshData
from preprocessing.readers import read_msh
from twist_config import LOWER, UPPER, TWIST_RADIANS


def read_twist_mesh(mesh_path):
    source = read_msh(mesh_path, dimension=3)
    points = np.round(source.points, decimals=12)
    if not (np.allclose(points.min(axis=0), LOWER)
            and np.allclose(points.max(axis=0), UPPER)):
        raise ValueError("twist mesh must cover the configured bar domain")
    sets = dict(source.point_sets)
    boundary = []
    tolerance = 1.e-10*float(np.max(UPPER-LOWER))
    for component, name in enumerate("xyz"):
        for side, bound in (("min", LOWER), ("max", UPPER)):
            indices = np.flatnonzero(np.abs(points[:, component]-bound[component]) <= tolerance)
            sets[f"{name}_{side}"] = indices
            boundary.append(indices)
    sets["boundary"] = np.unique(np.concatenate(boundary))
    return MeshData(points, source.cells, sets, source.cell_sets)


def cartesian_metadata(points):
    axes = tuple(np.unique(points[:, axis]) for axis in range(3))
    if any(len(axis) < 2 for axis in axes) or np.prod(list(map(len, axes))) != len(points):
        return None, None
    indices = np.column_stack([np.searchsorted(axis, points[:, i])
                               for i, axis in enumerate(axes)])
    flat = np.ravel_multi_index(indices.T, tuple(map(len, axes)))
    if np.unique(flat).size != len(points):
        raise ValueError("twist mesh contains duplicate Cartesian grid nodes")
    return axes, indices


def top_target_displacement(
        model: ComputationalModel,
        load_factor: float,
        twist_radians: float = TWIST_RADIANS,
        ) -> np.ndarray:
    """Return the exact finite-rotation displacement of the top-face nodes."""
    theta = float(load_factor) * float(twist_radians)
    top = model.node_sets["z_max"]
    x = model.nodes[top, 0]
    y = model.nodes[top, 1]
    result = np.zeros((top.size, 3))
    result[:, 0] = x * (np.cos(theta) - 1.0) - y * np.sin(theta)
    result[:, 1] = x * np.sin(theta) + y * (np.cos(theta) - 1.0)
    return result
