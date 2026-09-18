"""Mesh and point-cloud input, model construction and neighbourhood search."""

from .boundaries import points_in_polygon
from .gauss_integration import (
    gauss_integration_from_mesh,
    gauss_integration_from_msh,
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
    "MeshData",
    "PointCloud",
    "StructuredBoxDiscretization",
    "build_model",
    "create_structured_box",
    "gauss_integration_from_mesh",
    "gauss_integration_from_msh",
    "mesh_characteristic_spacing",
    "nodal_integration_from_mesh",
    "radius_supports",
    "points_in_polygon",
]
