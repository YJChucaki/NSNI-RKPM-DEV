"""Numerical integration and stabilization schemes.

Two integration families implement the common
:class:`~integration.base.IntegrationScheme` contract and can both be carried by
``ComputationalModel.integration_data``:

``NodalIntegrationData``
    Direct nodal integration with normalized cell moments.
``GaussIntegrationData``
    Gauss quadrature over explicit background cells.
"""

from .background_cells import (
    BackgroundCell,
    GaussIntegrationData,
    tensor_product_gauss_rule,
)
from .base import IntegrationScheme
from .nodal import NodalIntegrationData
from .quadrature import (
    QuadratureData,
    resolve_quadrature,
    validate_quadrature_evaluation,
)
from .selective import Hex8SelectiveIntegrationData

IntegrationData = NodalIntegrationData | GaussIntegrationData

__all__ = [
    "BackgroundCell",
    "GaussIntegrationData",
    "Hex8SelectiveIntegrationData",
    "IntegrationData",
    "IntegrationScheme",
    "NodalIntegrationData",
    "QuadratureData",
    "resolve_quadrature",
    "tensor_product_gauss_rule",
    "validate_quadrature_evaluation",
]
