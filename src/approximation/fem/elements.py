"""Reference-element definitions; no physical mapping or assembly."""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from core.elements import HEX8_REFERENCE_NODES

def hex8_shape_functions(
        reference_points: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate trilinear HEX8 shapes and reference gradients.

    The returned arrays have shapes ``(point, 8)`` and ``(point, 8, 3)``.
    Gradients use row-vector convention ``[dN/dxi, dN/deta, dN/dzeta]``.
    """
    points = np.asarray(reference_points, dtype=float)
    if (points.ndim != 2 or points.shape[1:] != (3,)
            or points.shape[0] == 0 or not np.all(np.isfinite(points))
            or np.any(np.abs(points) > 1.0+1.0e-12)):
        raise ValueError(
            "reference_points must be finite points in the HEX8 reference cell")
    factors = 1.0+points[:, None, :]*HEX8_REFERENCE_NODES[None, :, :]
    values = np.prod(factors, axis=2)/8.0
    gradients = np.empty((points.shape[0], 8, 3))
    for derivative in range(3):
        other = [axis for axis in range(3) if axis != derivative]
        gradients[:, :, derivative] = (
            HEX8_REFERENCE_NODES[None, :, derivative]
            * np.prod(factors[:, :, other], axis=2)/8.0)
    return values, gradients



def tet4_shape_functions(reference_points):
    points = np.asarray(reference_points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) == 0
            or not np.all(np.isfinite(points)) or np.any(points < -1.e-12)
            or np.any(points.sum(axis=1) > 1.+1.e-12)):
        raise ValueError("reference_points must lie in the unit tetrahedron")
    values = np.column_stack((1.-points.sum(axis=1), points))
    derivatives = np.tile(np.vstack((-np.ones(3), np.eye(3))), (len(points), 1, 1))
    return values, derivatives

@dataclass(frozen=True, eq=False)
class ElementDefinition:
    name: str
    cell_type: str
    reference_nodes: np.ndarray
    center: np.ndarray
    shape_functions: Callable

    def __post_init__(self):
        for name in ("reference_nodes", "center"):
            values = np.array(getattr(self, name), dtype=float, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)

    @property
    def node_count(self):
        return len(self.reference_nodes)

    @property
    def dimension(self):
        return self.reference_nodes.shape[1]

HEX8 = ElementDefinition("HEX8", "hexahedron", HEX8_REFERENCE_NODES,
                         np.zeros((1, 3)), hex8_shape_functions)
TET4 = ElementDefinition("TET4", "tetra", np.vstack((np.zeros(3), np.eye(3))),
                         np.full((1, 3), .25), tet4_shape_functions)
