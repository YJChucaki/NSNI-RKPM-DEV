"""Compound quadrature contract for HEX8 selective reduced integration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .background_cells import GaussIntegrationData, tensor_product_gauss_rule


@dataclass(frozen=True)
class Hex8SelectiveIntegrationData:
    """Paired 2x2x2 and center-point rules over the same HEX8 elements.

    This is an assembler configuration, not a single ``IntegrationScheme``:
    its two channels must remain separate so a constitutive term cannot be
    accidentally integrated twice.  ``full`` is also the rule used for body
    force integration and may be stored on ``ComputationalModel``.

    Physical points alone cannot certify a Gauss rule or its geometry.
    Callers must supply rules from a validated preprocessing provider (the
    Gmsh adapter validates the reference rules). This container checks their
    structural pairing and center consistency, not quadrature exactness.
    """

    full: GaussIntegrationData
    volumetric: GaussIntegrationData
    scheme_name: ClassVar[str] = "hex8-selective-8+1"

    def __post_init__(self) -> None:
        if not isinstance(self.full, GaussIntegrationData):
            raise TypeError("full must be GaussIntegrationData")
        if not isinstance(self.volumetric, GaussIntegrationData):
            raise TypeError("volumetric must be GaussIntegrationData")
        if self.full.dimension != 3 or self.volumetric.dimension != 3:
            raise ValueError("HEX8 selective integration requires three-dimensional rules")
        if self.full.number_of_nodes != self.volumetric.number_of_nodes:
            raise ValueError("selective rules must use the same model-node count")
        if self.full.background_node_count != self.volumetric.background_node_count:
            raise ValueError("selective rules must use the same background-node count")
        if len(self.full.cells) != len(self.volumetric.cells):
            raise ValueError("selective rules must contain the same ordered elements")

        for element, (full_cell, volumetric_cell) in enumerate(zip(
                self.full.cells, self.volumetric.cells)):
            if (full_cell.connectivity.size != 8
                    or volumetric_cell.connectivity.size != 8):
                raise ValueError("selective rules require eight-node cells")
            if not np.array_equal(
                    full_cell.connectivity, volumetric_cell.connectivity):
                raise ValueError(
                    f"selective-rule connectivity differs at element {element}")
            if full_cell.points.shape[0] != 8:
                raise ValueError("full HEX8 rule must contain eight points per element")
            if volumetric_cell.points.shape[0] != 1:
                raise ValueError(
                    "volumetric HEX8 rule must contain one center point per element")
            if np.unique(full_cell.points, axis=0).shape[0] != 8:
                raise ValueError("full HEX8 rule must contain eight distinct points")
            # Work in local coordinates; global translations only contribute
            # a few floating-point ulps, not a relative geometric tolerance.
            origin = full_cell.points[0]
            local_points = full_cell.points-origin
            scale = float(np.max(np.ptp(local_points, axis=0)))
            coordinate_scale = max(float(np.max(np.abs(full_cell.points))),
                                   float(np.max(np.abs(volumetric_cell.points))))
            tolerance = 1.0e-12*scale + 8.0*np.spacing(coordinate_scale)
            if np.any(np.abs(
                    (volumetric_cell.points[0]-origin)
                    - np.mean(local_points, axis=0)) > tolerance):
                raise ValueError(
                    "volumetric HEX8 point must be the center of its full rule")

    @property
    def channels(self):
        """H8R1 material-part/rule configuration; weights are in reference space."""
        return ((self.full, "deviatoric", tensor_product_gauss_rule(2, 3)[0], 1.0),
                (self.volumetric, "volumetric", np.zeros((1, 3)), 8.0))

    @property
    def number_of_nodes(self) -> int:
        return self.full.number_of_nodes

    @property
    def dimension(self) -> int:
        return 3

    @property
    def element_count(self) -> int:
        return len(self.full.cells)


__all__ = ["Hex8SelectiveIntegrationData"]
