"""VTU output for finite-element linear-elastic results."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from core import ComputationalModel
from .vtk import write_point_data_vtu_3d

if TYPE_CHECKING:
    from assemble.fem_elasticity import LinearElasticFields


def write_fem_linear_result_vtu(
        output: Path, model: ComputationalModel,
        displacement: np.ndarray, fields: "LinearElasticFields",
        *, title: str = "FEM linear elasticity") -> None:
    """Write nodal plotting fields and native element fields to VTU."""
    if not isinstance(model, ComputationalModel) or model.dimension != 3:
        raise TypeError("model must be a three-dimensional ComputationalModel")
    required = ("nodal_pressure", "nodal_stress", "element_pressure", "element_stress")
    if not all(hasattr(fields, name) for name in required):
        raise TypeError("fields must provide FEM nodal and element results")
    volume_cells = tuple(
        block for block in model.cells
        if getattr(block, "cell_type", None) in ("hexahedron", "tetra", "wedge", "pyramid"))
    displacement = np.asarray(displacement, dtype=float)
    if displacement.shape == (3*model.number_of_nodes,):
        displacement = displacement.reshape(-1, 3)
    write_point_data_vtu_3d(
        Path(output), model.nodes, displacement,
        fields.nodal_pressure, fields.nodal_stress, title,
        cells=volume_cells,
        cell_pressure=fields.element_pressure,
        cell_stress=fields.element_stress,
    )


__all__ = ["write_fem_linear_result_vtu"]
