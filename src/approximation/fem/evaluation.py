"""Shared isoparametric finite-element evaluation and topology data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from approximation.result import ShapeFunctionData
from .elements import ElementDefinition, HEX8
from core.model import ComputationalModel


def _readonly(value, *, dtype) -> np.ndarray:
    """Copy caller-owned data before exposing an immutable contract view."""
    array = np.array(value, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


def _integer_array(value, *, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if (raw.dtype.kind not in "iuf" or not np.all(np.isfinite(raw))
            or np.any(raw != np.floor(raw))):
        raise ValueError(f"{name} must contain finite integers")
    return np.asarray(raw, dtype=np.int64)


@dataclass(frozen=True)
class FiniteElementTopology:
    """finite-element element connectivity aligned with model-node degrees of freedom."""

    connectivity: np.ndarray
    number_of_nodes: int
    model_cell_indices: np.ndarray | None = None
    element: ElementDefinition = HEX8

    def __post_init__(self) -> None:
        connectivity = _integer_array(
            self.connectivity, name="finite-element connectivity")
        number_of_nodes = int(self.number_of_nodes)
        if number_of_nodes < 1:
            raise ValueError("number_of_nodes must be positive")
        if connectivity.ndim != 2 or connectivity.shape[1] != self.element.node_count:
            raise ValueError("finite-element connectivity must match the element node count")
        if connectivity.shape[0] == 0:
            raise ValueError("finite-element topology must contain at least one element")
        if np.any(connectivity < 0) or np.any(connectivity >= number_of_nodes):
            raise ValueError("finite-element connectivity contains an invalid model-node index")
        if any(np.unique(row).size != self.element.node_count for row in connectivity):
            raise ValueError("each finite-element element must contain distinct local nodes")

        tags = self.model_cell_indices
        if tags is None:
            tags = np.arange(connectivity.shape[0], dtype=np.int64)
        else:
            tags = _integer_array(tags, name="finite-element model_cell_indices").reshape(-1)
            if tags.shape != (connectivity.shape[0],):
                raise ValueError(
                    "model_cell_indices must have one entry per finite-element element")
            if np.any(tags < 0) or np.unique(tags).size != tags.size:
                raise ValueError(
                    "model_cell_indices must be unique non-negative integers")

        object.__setattr__(self, "connectivity", _readonly(
            connectivity, dtype=np.int64))
        object.__setattr__(self, "number_of_nodes", number_of_nodes)
        object.__setattr__(self, "model_cell_indices", _readonly(
            tags, dtype=np.int64))

    @classmethod
    def from_model(cls, model: ComputationalModel, element: ElementDefinition = HEX8) -> "FiniteElementTopology":
        """Derive the finite-element topology from the model's existing cell blocks."""
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be ComputationalModel")
        if model.dimension != element.dimension:
            raise ValueError("finite-element topology requires a three-dimensional model")
        connectivities = []
        model_cell_indices = []
        global_cell = 0
        for block in model.cells:
            connectivity = np.asarray(getattr(block, "connectivity", ()), dtype=int)
            cell_count = connectivity.shape[0] if connectivity.ndim == 2 else 0
            if getattr(block, "cell_type", None) == element.cell_type:
                if connectivity.shape[1:] != (element.node_count,):
                    raise ValueError("cell blocks must match the element node count")
                connectivities.append(connectivity)
                model_cell_indices.extend(range(global_cell, global_cell+cell_count))
            global_cell += cell_count
        if not connectivities:
            raise ValueError("model contains no cells for the requested element definition")
        return cls(
            connectivity=np.concatenate(connectivities, axis=0),
            number_of_nodes=model.number_of_nodes,
            model_cell_indices=np.asarray(model_cell_indices, dtype=np.int64),
            element=element,
        )

    @property
    def element_count(self) -> int:
        return int(self.connectivity.shape[0])


@dataclass(frozen=True)
class FiniteElementApproximationData:
    """One evaluated finite-element rule, ready for a formulation or assembler.

    ``shape_data.gradients`` are physical gradients ``dN/dx``.  Reference
    gradients remain an implementation detail of the evaluator.
    ``element_indices[q]`` binds point ``q`` to one row of ``topology`` and its
    shape support must equal that row in the same local-node order.
    """

    topology: FiniteElementTopology
    evaluation_points: np.ndarray
    reference_points: np.ndarray
    element_indices: np.ndarray
    shape_data: ShapeFunctionData

    def __post_init__(self) -> None:
        if not isinstance(self.topology, FiniteElementTopology):
            raise TypeError("topology must be FiniteElementTopology")
        if not isinstance(self.shape_data, ShapeFunctionData):
            raise TypeError("shape_data must be ShapeFunctionData")

        points = np.asarray(self.evaluation_points, dtype=float)
        reference = np.asarray(self.reference_points, dtype=float)
        element_indices = _integer_array(
            self.element_indices, name="element_indices").reshape(-1)
        count = points.shape[0] if points.ndim == 2 else -1

        if count < 1 or points.shape != (count, self.topology.element.dimension) or not np.all(np.isfinite(points)):
            raise ValueError("evaluation_points must have finite shape (point, 3)")
        if (reference.shape != (count, self.topology.element.dimension)
                or not np.all(np.isfinite(reference))
                or np.any(np.abs(reference) > 1.0+1.0e-12)):
            raise ValueError(
                "reference_points must be finite points in the finite-element reference cell")
        self.topology.element.shape_functions(reference)
        if (element_indices.shape != (count,)
                or np.any(element_indices < 0)
                or np.any(element_indices >= self.topology.element_count)):
            raise ValueError("element_indices must identify one finite-element element per point")
        if len(self.shape_data) != count:
            raise ValueError("shape_data must have one entry per evaluation point")
        if self.shape_data.gradients is None:
            raise ValueError("finite-element shape_data must contain physical gradients")
        for point, element in enumerate(element_indices):
            support = self.shape_data.supports[point]
            values = self.shape_data.values[point]
            gradients = self.shape_data.gradients[point]
            expected = self.topology.connectivity[element]
            if not np.array_equal(support, expected):
                raise ValueError(
                    "each finite-element shape support must equal its element connectivity")
            if (values.shape != (self.topology.element.node_count,) or gradients.shape != (self.topology.element.node_count, self.topology.element.dimension)
                    or not np.all(np.isfinite(values))
                    or not np.all(np.isfinite(gradients))):
                raise ValueError("finite-element values and gradients must match the element definition")

        object.__setattr__(self, "evaluation_points", _readonly(points, dtype=float))
        object.__setattr__(self, "reference_points", _readonly(reference, dtype=float))
        object.__setattr__(self, "element_indices", _readonly(
            element_indices, dtype=np.int64))

    @property
    def supports(self):
        return self.shape_data.supports

    @property
    def values(self):
        return self.shape_data.values

    @property
    def gradients(self):
        return self.shape_data.gradients


@dataclass(frozen=True)
class FiniteElement:
    """Isoparametric finite-element evaluator for points with known element coordinates.

    ``evaluate_reference`` deliberately accepts reference coordinates rather
    than arbitrary physical points. If ``element_indices`` is omitted, the
    supplied rule is evaluated on every selected element in element-major order.
    Geometry is checked at the requested points, reference center and reference nodes.
    """

    maximum_jacobian_condition: float = 1.0e12
    element: ElementDefinition = HEX8

    def __post_init__(self) -> None:
        limit = float(self.maximum_jacobian_condition)
        if not np.isfinite(limit) or limit <= 1.0:
            raise ValueError("maximum_jacobian_condition must exceed one")
        object.__setattr__(self, "maximum_jacobian_condition", limit)

    def evaluate_reference(
            self,
            model: ComputationalModel,
            reference_points: np.ndarray,
            element_indices: np.ndarray | None = None,
            ) -> FiniteElementApproximationData:
        """Evaluate shapes and physical gradients at known local coordinates."""
        topology = FiniteElementTopology.from_model(model, self.element)
        reference = np.asarray(reference_points, dtype=float)
        # Reuse the public reference-cell validation and obtain the requested
        # values before expanding a common rule across elements.
        values, reference_gradients = self.element.shape_functions(reference)
        if element_indices is None:
            point_count = reference.shape[0]
            reference = np.tile(reference, (topology.element_count, 1))
            values = np.tile(values, (topology.element_count, 1))
            reference_gradients = np.tile(
                reference_gradients, (topology.element_count, 1, 1))
            element_indices = np.repeat(
                np.arange(topology.element_count, dtype=np.int64), point_count)
        else:
            element_indices = _integer_array(
                element_indices, name="element_indices").reshape(-1)
            if element_indices.shape != (reference.shape[0],):
                raise ValueError(
                    "element_indices must have one entry per reference point")
            if (np.any(element_indices < 0)
                    or np.any(element_indices >= topology.element_count)):
                raise ValueError("element_indices contains an invalid finite-element element")

        self._validate_geometry(model.nodes, topology, reference, element_indices)
        physical_points = np.empty_like(reference)
        physical_gradients = np.empty_like(reference_gradients)
        supports = []
        for point, element in enumerate(element_indices):
            support = topology.connectivity[element]
            coordinates = model.nodes[support]
            jacobian = coordinates.T @ reference_gradients[point]
            physical_points[point] = values[point] @ coordinates
            physical_gradients[point] = np.linalg.solve(
                jacobian.T, reference_gradients[point].T).T
            supports.append(support)
        shape_data = ShapeFunctionData(
            supports=tuple(supports),
            values=tuple(values),
            gradients=tuple(physical_gradients),
        )
        return FiniteElementApproximationData(
            topology=topology,
            evaluation_points=physical_points,
            reference_points=reference,
            element_indices=element_indices,
            shape_data=shape_data,
        )

    def _validate_geometry(
            self, nodes: np.ndarray, topology: FiniteElementTopology,
            requested_points: np.ndarray, element_indices: np.ndarray) -> None:
        base_points = np.vstack((self.element.center, self.element.reference_nodes))
        eps = np.finfo(float).eps
        for element, support in enumerate(topology.connectivity):
            selected = requested_points[element_indices == element]
            check_points = np.unique(
                np.vstack((base_points, selected)), axis=0)
            _, gradients = self.element.shape_functions(check_points)
            coordinates = nodes[support]
            for reference, gradient in zip(check_points, gradients):
                jacobian = coordinates.T @ gradient
                singular_values = np.linalg.svd(
                    jacobian, compute_uv=False)
                determinant = float(np.linalg.det(jacobian))
                scale = float(singular_values[0])
                tolerance = 128.0*eps*scale**self.element.dimension
                model_cell = int(topology.model_cell_indices[element])
                location = np.array2string(reference, precision=6)
                if determinant <= 0.0:
                    raise ValueError(
                        f"finite-element model cell {model_cell} has non-positive "
                        f"Jacobian at reference point {location}")
                if determinant <= tolerance or singular_values[-1] == 0.0:
                    raise ValueError(
                        f"finite-element model cell {model_cell} is geometrically "
                        f"degenerate at reference point {location}")
                condition = scale/float(singular_values[-1])
                if (not np.isfinite(condition)
                        or condition > self.maximum_jacobian_condition):
                    raise ValueError(
                        f"finite-element model cell {model_cell} has Jacobian condition "
                        f"{condition:.6g} at reference point {location}")
