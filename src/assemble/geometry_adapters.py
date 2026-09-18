"""Convert external geometry containers to typed assembly inputs.

These adapters are kept outside the numerical assemblers: they only map
attribute-based benchmark geometry to ``ComputationalModel`` and
``RkpmApproximationData``.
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
        raise RuntimeError("geometry dimension changed during conversion")
    return model, approximation


def total_lagrangian_from_legacy_2d(solver, material, **options):
    """Build a TL assembler from an attribute-based 2-D geometry object."""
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
    """Build a TL assembler from an attribute-based 3-D geometry object."""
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


__all__ = [
    "total_lagrangian_from_legacy_2d",
    "total_lagrangian_from_legacy_3d",
]
