"""Reference-configuration deformation-gradient reconstruction."""

from __future__ import annotations

import numpy as np


def embed_plane_strain(value: np.ndarray) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != (2, 2):
        raise ValueError("plane-strain tensor must have shape (2, 2)")
    result = np.zeros((3, 3))
    result[:2, :2] = array
    result[2, 2] = 1.0
    return result


def deformation_gradients(
        coefficients: np.ndarray, supports, reference_gradients,
        *, dimension: int) -> np.ndarray:
    """Return ``F`` at every quadrature point from RKPM coefficients.

    ``reference_gradients[q]`` contains ``G[I,A]`` for the support of point
    ``q``.  The supports are retained as an argument rather than inferred from
    local array ordering, which prevents a silent node permutation.
    """
    d = np.asarray(coefficients, dtype=float)
    dimension = int(dimension)
    if d.ndim != 2 or d.shape[1] != dimension or dimension not in (2, 3):
        raise ValueError("coefficients must have shape (num_nodes, 2 or 3)")
    if len(supports) != len(reference_gradients):
        raise ValueError("supports and reference_gradients must have equal lengths")
    result = np.empty((len(supports), 3, 3))
    for point, (support, gradients) in enumerate(zip(supports, reference_gradients)):
        node_ids = np.asarray(support, dtype=int).reshape(-1)
        G = np.asarray(gradients, dtype=float)
        if G.shape != (node_ids.size, dimension):
            raise ValueError(f"invalid reference gradients at point {point}")
        if np.any(node_ids < 0) or np.any(node_ids >= d.shape[0]):
            raise IndexError(f"support index out of range at point {point}")
        F_small = np.eye(dimension) + d[node_ids].T @ G
        result[point] = (embed_plane_strain(F_small)
                         if dimension == 2 else F_small)
    return result


__all__ = ["deformation_gradients", "embed_plane_strain"]
