"""Gmsh API adapter for first-order hexahedral preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from core.elements import HEX8_REFERENCE_NODES, validate_hex8_reference_nodes
from integration import (
    BackgroundCell,
    GaussIntegrationData,
    Hex8SelectiveIntegrationData,
)
from ..mesh import CellBlock, MeshData


GMSH_HEX8_ELEMENT_TYPE = 5


def _readonly(value, *, dtype) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class GmshHex8ReferenceRules:
    """Reference rules supplied by Gmsh for H8R1's two integration channels."""

    full_points: np.ndarray
    full_weights: np.ndarray
    volumetric_points: np.ndarray
    volumetric_weights: np.ndarray

    def __post_init__(self) -> None:
        for name in (
                "full_points", "full_weights",
                "volumetric_points", "volumetric_weights"):
            object.__setattr__(self, name, _readonly(
                getattr(self, name), dtype=float))
        expected = HEX8_REFERENCE_NODES/np.sqrt(3.0)
        if (self.full_points.shape != (8, 3)
                or self.full_weights.shape != (8,)
                or not np.all(np.isfinite(self.full_points))
                or not np.allclose(self.full_weights, 1.0, rtol=0.0, atol=1.0e-14)):
            raise ValueError("full reference rule must be the standard 2x2x2 Gauss rule")
        matches = np.all(np.isclose(
            self.full_points[:, None, :], expected[None, :, :],
            rtol=0.0, atol=1.0e-14), axis=2)
        if not (np.all(matches.sum(axis=0) == 1)
                and np.all(matches.sum(axis=1) == 1)):
            raise ValueError("full reference rule must be the standard 2x2x2 Gauss rule")
        if (self.volumetric_points.shape != (1, 3)
                or self.volumetric_weights.shape != (1,)
                or not np.allclose(self.volumetric_points, 0.0, rtol=0.0, atol=1.0e-14)
                or not np.allclose(self.volumetric_weights, 8.0, rtol=0.0, atol=1.0e-14)):
            raise ValueError("volumetric reference rule must be the center with weight 8")


@dataclass(frozen=True)
class GmshHex8Mesh:
    """Reader-neutral HEX8 mesh, original tags and H8R1 integration data."""

    mesh: MeshData
    node_tags: np.ndarray
    element_tags: np.ndarray
    integration: Hex8SelectiveIntegrationData
    reference_rules: GmshHex8ReferenceRules

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_tags", _readonly(
            self.node_tags, dtype=np.int64))
        object.__setattr__(self, "element_tags", _readonly(
            self.element_tags, dtype=np.int64))


def _gmsh_api(gmsh_api: Any | None):
    if gmsh_api is not None:
        return gmsh_api
    try:
        import gmsh
    except ImportError as error:
        raise ImportError(
            "Gmsh Python API is required; install the project 'mesh' extra") from error
    return gmsh


def _validate_gmsh_hex8_definition(gmsh_api) -> None:
    properties = gmsh_api.model.mesh.getElementProperties(
        GMSH_HEX8_ELEMENT_TYPE)
    if len(properties) != 6:
        raise RuntimeError("unexpected Gmsh getElementProperties result")
    _, dimension, order, node_count, coordinates, primary_node_count = properties
    reference_nodes = np.asarray(coordinates, dtype=float)
    if reference_nodes.size != 24:
        raise ValueError("Gmsh element type 5 did not return eight 3-D reference nodes")
    reference_nodes = reference_nodes.reshape(8, 3)
    if (int(dimension) != 3 or int(order) != 1 or int(node_count) != 8
            or int(primary_node_count) != 8):
        raise ValueError("Gmsh element type 5 is not a first-order eight-node hexahedron")
    validate_hex8_reference_nodes(reference_nodes)


def read_gmsh_hex8_reference_rules(
        gmsh_api: Any | None = None) -> GmshHex8ReferenceRules:
    """Read Gmsh's eight-point and center-point HEX8 reference rules.

    Gmsh names these rules ``Gauss2`` and ``Gauss0`` respectively.  The names
    denote its exactness convention, so their returned point counts are
    verified instead of inferred from their suffixes.
    """
    gmsh_api = _gmsh_api(gmsh_api)
    _validate_gmsh_hex8_definition(gmsh_api)
    full_coordinates, full_weights = gmsh_api.model.mesh.getIntegrationPoints(
        GMSH_HEX8_ELEMENT_TYPE, "Gauss2")
    volumetric_coordinates, volumetric_weights = (
        gmsh_api.model.mesh.getIntegrationPoints(
            GMSH_HEX8_ELEMENT_TYPE, "Gauss0"))
    full_points = np.asarray(full_coordinates, dtype=float).reshape(-1, 3)
    full_weights = np.asarray(full_weights, dtype=float).reshape(-1)
    volumetric_points = np.asarray(
        volumetric_coordinates, dtype=float).reshape(-1, 3)
    volumetric_weights = np.asarray(volumetric_weights, dtype=float).reshape(-1)
    return GmshHex8ReferenceRules(
        full_points=full_points,
        full_weights=full_weights,
        volumetric_points=volumetric_points,
        volumetric_weights=volumetric_weights,
    )


def _physical_integration(
        gmsh_api, reference_points, reference_weights,
        connectivity: np.ndarray, number_of_nodes: int,
        ) -> GaussIntegrationData:
    jacobians, determinants, coordinates = gmsh_api.model.mesh.getJacobians(
        GMSH_HEX8_ELEMENT_TYPE, np.asarray(reference_points).reshape(-1))
    element_count = connectivity.shape[0]
    point_count = np.asarray(reference_points).shape[0]
    jacobians = np.asarray(jacobians, dtype=float).reshape(
        element_count, point_count, 3, 3)
    determinants = np.asarray(determinants, dtype=float).reshape(
        element_count, point_count)
    coordinates = np.asarray(coordinates, dtype=float).reshape(
        element_count, point_count, 3)
    if (not np.all(np.isfinite(jacobians))
            or not np.all(np.isfinite(determinants))
            or not np.all(np.isfinite(coordinates))
            or np.any(determinants <= 0.0)):
        raise ValueError("Gmsh HEX8 mesh contains a non-positive Jacobian")
    weights = determinants*np.asarray(reference_weights, dtype=float)[None, :]
    return GaussIntegrationData(
        number_of_nodes=number_of_nodes,
        background_node_count=number_of_nodes,
        cells=tuple(
            BackgroundCell(connectivity[element], coordinates[element], weights[element])
            for element in range(element_count)
        ),
    )


def read_gmsh_hex8_mesh(gmsh_api: Any | None = None) -> GmshHex8Mesh:
    """Read a live Gmsh model's first-order HEX8 domain mesh.

    This adapter maps non-contiguous Gmsh node tags to the zero-based indices
    used by ``MeshData``, retaining only nodes used by HEX8. Non-HEX8 volume
    elements are rejected. Original node tags align with ``mesh.points`` and
    element tags align with integration cells; ``reference_rules`` retains the
    local point order used by both physical rules. Physical
    groups and boundary faces remain the responsibility of the existing mesh
    readers until their typed surface contract is implemented.
    """
    gmsh_api = _gmsh_api(gmsh_api)
    volume_types = gmsh_api.model.mesh.getElementTypes(dim=3)
    if any(int(kind) != GMSH_HEX8_ELEMENT_TYPE for kind in volume_types):
        raise ValueError("HEX8 reader requires exclusively first-order HEX8 volume elements")
    rules = read_gmsh_hex8_reference_rules(gmsh_api)
    node_tags, coordinates, _ = gmsh_api.model.mesh.getNodes()
    node_tags = np.asarray(node_tags, dtype=np.int64).reshape(-1)
    coordinates = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    element_tags, node_tags_by_element = gmsh_api.model.mesh.getElementsByType(
        GMSH_HEX8_ELEMENT_TYPE)
    element_tags = np.asarray(element_tags, dtype=np.int64).reshape(-1)
    node_tags_by_element = np.asarray(
        node_tags_by_element, dtype=np.int64).reshape(-1)
    if node_tags.size == 0 or coordinates.shape != (node_tags.size, 3):
        raise ValueError("Gmsh returned invalid node coordinates")
    if element_tags.size == 0 or node_tags_by_element.size != 8*element_tags.size:
        raise ValueError("Gmsh model contains no valid HEX8 elements")
    if np.unique(node_tags).size != node_tags.size:
        raise ValueError("Gmsh returned duplicate node tags")
    used = np.isin(node_tags, node_tags_by_element)
    node_tags = node_tags[used]
    coordinates = coordinates[used]
    node_index = {int(tag): index for index, tag in enumerate(node_tags)}
    try:
        connectivity = np.fromiter(
            (node_index[int(tag)] for tag in node_tags_by_element),
            dtype=np.int64, count=node_tags_by_element.size).reshape(-1, 8)
    except KeyError as error:
        raise ValueError("HEX8 connectivity references a missing Gmsh node") from error
    mesh = MeshData(
        points=coordinates,
        cells=(CellBlock("hexahedron", connectivity),),
    )
    full = _physical_integration(
        gmsh_api, rules.full_points, rules.full_weights,
        connectivity, mesh.points.shape[0])
    volumetric = _physical_integration(
        gmsh_api, rules.volumetric_points, rules.volumetric_weights,
        connectivity, mesh.points.shape[0])
    return GmshHex8Mesh(
        mesh=mesh,
        node_tags=node_tags,
        element_tags=element_tags,
        reference_rules=rules,
        integration=Hex8SelectiveIntegrationData(
            full=full, volumetric=volumetric),
    )


__all__ = [
    "GMSH_HEX8_ELEMENT_TYPE",
    "GmshHex8Mesh",
    "GmshHex8ReferenceRules",
    "read_gmsh_hex8_mesh",
    "read_gmsh_hex8_reference_rules",
]
