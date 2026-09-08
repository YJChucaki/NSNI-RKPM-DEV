"""Compatibility adapters from historical solver geometry to typed assembly.

No assembler reads legacy solver attributes directly.  These functions are a
temporary migration boundary for benchmarks that have not yet constructed a
``ComputationalModel`` and ``RkpmApproximationData`` themselves.
"""

from __future__ import annotations

import numpy as np

from approximation.meshfree.geometry import RkpmApproximationData
from core.model import ComputationalModel
from integration.nodal import NodalIntegrationData


def _typed_geometry(
        geometry, *, supports_name: str, gradients_name: str,
        hessians_name: str, values_name: str | None,
        indices_name: str | None, first_moment_name: str,
        second_moment_name: str, evaluation_points_name: str | None = None,
        ) -> tuple[ComputationalModel, RkpmApproximationData]:
    nodes = np.asarray(geometry.nodes, dtype=float)
    count, dimension = nodes.shape
    indices = (np.arange(count, dtype=int) if indices_name is None else
               np.asarray(getattr(geometry, indices_name), dtype=int))
    volumes = np.asarray(geometry.integration_volume, dtype=float)
    first = np.asarray(getattr(geometry, first_moment_name), dtype=float)
    second = np.asarray(getattr(geometry, second_moment_name), dtype=float)
    integration = NodalIntegrationData(indices, volumes, first, second)
    model = ComputationalModel(nodes=nodes, integration_data=integration)
    values = None if values_name is None else getattr(geometry, values_name)
    evaluation_points = (nodes if evaluation_points_name is None else
                         np.asarray(getattr(geometry, evaluation_points_name), dtype=float))
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=evaluation_points,
        supports=getattr(geometry, supports_name),
        values=values,
        gradients=getattr(geometry, gradients_name),
        hessians=getattr(geometry, hessians_name),
    )
    if model.dimension != dimension:
        raise RuntimeError("legacy geometry dimension changed during conversion")
    return model, approximation


def total_lagrangian_from_legacy_2d(solver, material, **options):
    """Build a TL assembler from historical ``NSRKPMDEV`` attributes."""
    from .hyperelastic import TotalLagrangianRKPMAssembler
    model, approximation = _typed_geometry(
        solver,
        supports_name="rkpm_supports",
        values_name="rkpm_shape",
        gradients_name="rkpm_gradient",
        hessians_name="rkpm_hessian",
        indices_name="integration_node_ind",
        first_moment_name="integration_first_moment",
        second_moment_name="integration_second_moment",
    )
    return TotalLagrangianRKPMAssembler(
        model, approximation, material, **options)


def total_lagrangian_from_legacy_3d(solver, material, **options):
    """Build a TL assembler from historical ``RKPM3DBase`` attributes."""
    from .hyperelastic import TotalLagrangianRKPMAssembler
    model, approximation = _typed_geometry(
        solver,
        supports_name="supports",
        values_name="shapes" if hasattr(solver, "shapes") else None,
        gradients_name="gradients",
        hessians_name="hessians",
        indices_name="physical_indices",
        first_moment_name="integration_first_moment",
        second_moment_name="integration_second_moment",
    )
    return TotalLagrangianRKPMAssembler(
        model, approximation, material, **options)


def updated_lagrangian_from_centered_geometry(geometry, material, **options):
    """Build a UL assembler from a legacy centered-cell geometry object."""
    from .updated_lagrangian import UpdatedLagrangianRKPMAssembler
    count = len(geometry.integration_supports)
    first = getattr(geometry, "centered_first_moment", None)
    if first is None:
        first = np.zeros((count, np.asarray(geometry.nodes).shape[1]))
        geometry = _CenteredGeometryView(geometry, first)
    model, approximation = _typed_geometry(
        geometry,
        supports_name="integration_supports",
        values_name=("integration_shapes"
                     if hasattr(geometry, "integration_shapes") else None),
        gradients_name="integration_gradients",
        hessians_name="integration_hessians",
        indices_name=None,
        first_moment_name="centered_first_moment",
        second_moment_name="centered_second_moment",
        evaluation_points_name=("integration_points"
                                if hasattr(geometry, "integration_points") else None),
    )
    return UpdatedLagrangianRKPMAssembler(
        model, approximation, material, **options)


class _CenteredGeometryView:
    """Supply a zero centered first moment without mutating legacy geometry."""

    def __init__(self, geometry, first_moment):
        self._geometry = geometry
        self.centered_first_moment = first_moment

    def __getattr__(self, name):
        return getattr(self._geometry, name)
