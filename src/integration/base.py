"""Integration-scheme abstraction shared by all quadrature families.

Every integration data set carried by a
:class:`~core.model.ComputationalModel` describes *how* the weak-form volume
integrals are discretized.  Two families currently implement this contract:

``NodalIntegrationData``
    Direct nodal integration (DNI/NSNI) with normalized cell moments.
``GaussIntegrationData``
    Gauss quadrature over explicit background cells.

The model only relies on the invariants collected in
:class:`IntegrationScheme`, so it accepts either family without importing the
concrete payload.  Assemblers may additionally require the scheme-specific
data, for example nodal moments or background cells.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class IntegrationScheme(Protocol):
    """Structural contract every integration data set must satisfy.

    Attributes
    ----------
    scheme_name:
        Stable identifier used for diagnostics and scheme dispatch.
    number_of_nodes:
        Number of model nodes the data set is aligned with.  The model requires
        ``number_of_nodes == model.number_of_nodes``.
    dimension:
        Spatial dimension of the integrated domain; must match
        ``model.dimension``.
    integration_point_count:
        Total number of integration points in the scheme.
    """

    scheme_name: str
    number_of_nodes: int
    dimension: int
    integration_point_count: int


__all__ = ["IntegrationScheme"]
