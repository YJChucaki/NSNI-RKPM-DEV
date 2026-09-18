"""Solver-independent description of a discretized mechanics problem."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from integration.base import IntegrationScheme
from .conditions import BoundaryCondition
from .loads import Load


@dataclass(frozen=True)
class ComputationalModel:
    """Geometry and named model data produced by preprocessing.

    ``nodes`` always stores reference coordinates.  Optional topology,
    boundary sets, integration data, constraints and loads are deliberately
    represented without reference to RKPM so other approximation families can
    consume the same model.
    """

    nodes: np.ndarray
    cells: tuple[Any, ...] = ()
    node_sets: Mapping[str, np.ndarray] = field(default_factory=dict)
    surface_sets: Mapping[str, np.ndarray] = field(default_factory=dict)
    nodal_weights: np.ndarray | None = None
    integration_data: IntegrationScheme | None = None
    boundary_conditions: tuple[BoundaryCondition, ...] = ()
    loads: tuple[Load, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        nodes = np.asarray(self.nodes, dtype=float)
        if nodes.ndim != 2 or nodes.shape[1] not in (1, 2, 3):
            raise ValueError("nodes must have shape (count, dimension), dim=1..3")
        if nodes.shape[0] == 0 or not np.all(np.isfinite(nodes)):
            raise ValueError("nodes must be non-empty and finite")
        object.__setattr__(self, "nodes", nodes)

        normalized_sets: dict[str, np.ndarray] = {}
        for name, indices in self.node_sets.items():
            values = np.asarray(indices, dtype=int).reshape(-1)
            if values.size and (values.min() < 0 or values.max() >= len(nodes)):
                raise ValueError(f"node set {name!r} contains an invalid index")
            normalized_sets[str(name)] = values
        object.__setattr__(self, "node_sets", normalized_sets)

        normalized_surfaces: dict[str, np.ndarray] = {}
        for name, indices in self.surface_sets.items():
            values = np.asarray(indices, dtype=int)
            if np.any(values < 0):
                raise ValueError(f"surface set {name!r} contains a negative index")
            normalized_surfaces[str(name)] = values.copy()
        object.__setattr__(self, "surface_sets", normalized_surfaces)

        if self.nodal_weights is not None:
            nodal_weights = np.asarray(self.nodal_weights, dtype=float)
            if nodal_weights.shape != (len(nodes),):
                raise ValueError("nodal_weights must have one entry per model node")
            if not np.all(np.isfinite(nodal_weights)) or np.any(nodal_weights <= 0.0):
                raise ValueError("nodal_weights must be positive and finite")
            object.__setattr__(self, "nodal_weights", nodal_weights.copy())

        if self.integration_data is not None:
            if not isinstance(self.integration_data, IntegrationScheme):
                raise TypeError(
                    "integration_data must implement IntegrationScheme "
                    "(NodalIntegrationData or GaussIntegrationData)")
            if self.integration_data.number_of_nodes != len(nodes):
                raise ValueError("integration data must have one entry per model node")
            if self.integration_data.dimension != self.dimension:
                raise ValueError("integration-data dimension must match model nodes")

        conditions = tuple(self.boundary_conditions)
        for condition in conditions:
            if not isinstance(condition, BoundaryCondition):
                raise TypeError("boundary_conditions must contain DirichletCondition objects")
            if condition.node_set not in normalized_sets:
                raise ValueError(f"unknown boundary node set {condition.node_set!r}")
            if max(condition.components) >= self.dimension:
                raise ValueError("boundary component is outside the model dimension")
            condition.values_for(normalized_sets[condition.node_set].size)
        object.__setattr__(self, "boundary_conditions", conditions)

        loads = tuple(self.loads)
        for load in loads:
            if not isinstance(load, Load):
                raise TypeError("loads must contain BodyForce objects")
            if load.node_set is None:
                node_count = len(nodes)
            elif load.node_set in normalized_sets:
                node_count = normalized_sets[load.node_set].size
            else:
                raise ValueError(f"unknown load node set {load.node_set!r}")
            load.values_for(node_count, self.dimension)
        object.__setattr__(self, "loads", loads)

    @property
    def dimension(self) -> int:
        return int(self.nodes.shape[1])

    @property
    def number_of_nodes(self) -> int:
        return int(self.nodes.shape[0])
