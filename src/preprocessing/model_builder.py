"""Conversion from preprocessing containers to a computational model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Mapping

import numpy as np

from core.conditions import BoundaryCondition
from core.loads import Load
from core.model import ComputationalModel
from integration.nodal import NodalIntegrationData
from .mesh import MeshData
from .point_cloud import PointCloud


def build_model(
        geometry: MeshData | PointCloud,
        *,
        surface_sets: Mapping[str, np.ndarray] | None = None,
        nodal_weights: np.ndarray | None = None,
        integration_data: NodalIntegrationData | None = None,
        boundary_conditions: Sequence[BoundaryCondition] = (),
        loads: Sequence[Load] = (),
        metadata: Mapping[str, Any] | None = None,
        ) -> ComputationalModel:
    """Build the solver-neutral model consumed by approximation modules."""
    if isinstance(geometry, MeshData):
        nodes = geometry.points
        cells: tuple[Any, ...] = geometry.cells
        node_sets = geometry.point_sets
    elif isinstance(geometry, PointCloud):
        nodes = geometry.points
        cells = ()
        node_sets = geometry.point_sets
    else:
        raise TypeError("geometry must be MeshData or PointCloud")
    return ComputationalModel(
        nodes=nodes,
        cells=cells,
        node_sets=node_sets,
        surface_sets={} if surface_sets is None else surface_sets,
        nodal_weights=nodal_weights,
        integration_data=integration_data,
        boundary_conditions=tuple(boundary_conditions),
        loads=tuple(loads),
        metadata={} if metadata is None else metadata,
    )
