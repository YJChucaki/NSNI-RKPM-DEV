"""Mesh and point-cloud input, model construction and neighbourhood search."""

from .boundaries import EssentialDofData, build_essential_dof_data, points_in_polygon
from .legacy_2d_geometry import (
    StructuredGrid2D,
    LegacyBondState2D,
    build_legacy_bond_state,
    create_structured_grid_2d,
    legacy_family_table,
    update_legacy_voronoi_volumes,
)
from .legacy_2d_state import (
    LegacyDiscretization2D,
    LegacyPreprocessedProblem2D,
    apply_legacy_discretization_2d,
    build_legacy_discretization_2d,
    prepare_legacy_problem_2d,
)
from .mesh import CellBlock, MeshData
from .model_builder import build_model
from .neighborhoods import radius_supports
from .nodal_integration import (
    mesh_characteristic_spacing,
    nodal_integration_from_mesh,
)
from .point_cloud import PointCloud
from .structured_box import StructuredBoxDiscretization, create_structured_box

__all__ = [
    "CellBlock",
    "EssentialDofData",
    "LegacyBondState2D",
    "LegacyDiscretization2D",
    "LegacyPreprocessedProblem2D",
    "StructuredGrid2D",
    "MeshData",
    "PointCloud",
    "StructuredBoxDiscretization",
    "build_model",
    "create_structured_box",
    "build_essential_dof_data",
    "build_legacy_bond_state",
    "build_legacy_discretization_2d",
    "apply_legacy_discretization_2d",
    "prepare_legacy_problem_2d",
    "create_structured_grid_2d",
    "legacy_family_table",
    "mesh_characteristic_spacing",
    "nodal_integration_from_mesh",
    "radius_supports",
    "points_in_polygon",
    "update_legacy_voronoi_volumes",
]
