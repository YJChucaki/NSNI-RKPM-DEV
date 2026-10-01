"""Reference-element conventions shared by mesh readers and approximations."""

from __future__ import annotations

import numpy as np


HEX8_REFERENCE_NODES = np.array([
    [-1.0, -1.0, -1.0],
    [ 1.0, -1.0, -1.0],
    [ 1.0,  1.0, -1.0],
    [-1.0,  1.0, -1.0],
    [-1.0, -1.0,  1.0],
    [ 1.0, -1.0,  1.0],
    [ 1.0,  1.0,  1.0],
    [-1.0,  1.0,  1.0],
])
HEX8_REFERENCE_NODES.setflags(write=False)


def validate_hex8_reference_nodes(reference_nodes) -> None:
    """Require an external HEX8 definition to use the canonical local order."""
    nodes = np.asarray(reference_nodes, dtype=float)
    if (nodes.shape != (8, 3) or not np.all(np.isfinite(nodes))
            or not np.allclose(
                nodes, HEX8_REFERENCE_NODES, rtol=0.0, atol=1.0e-14)):
        raise ValueError(
            "external HEX8 local-node order differs from the internal convention")


__all__ = ["HEX8_REFERENCE_NODES", "validate_hex8_reference_nodes"]
