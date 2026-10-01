"""Verify evaluated FEM geometry and physical quadrature in one shared place."""
import numpy as np
from .evaluation import FiniteElementTopology

def _point_tolerance(cell_points, evaluated) -> tuple[float, float]:
    local_scale = float(np.max(np.ptp(cell_points, axis=0)))
    if local_scale <= 0.0:
        raise ValueError("finite-element integration points have zero spatial extent")
    coordinate_scale = max(
        float(np.max(np.abs(cell_points))), float(np.max(np.abs(evaluated))))
    tolerance = 1.0e-12*local_scale+8.0*np.spacing(coordinate_scale)
    relative = (1.0e-10+32.0*np.finfo(float).eps
                * coordinate_scale/local_scale)
    return tolerance, relative

def validate_fem_quadrature(model, approximation, integration, reference_weights, expected_reference=None) -> None:
    topology = approximation.topology
    current_topology = FiniteElementTopology.from_model(model, topology.element)
    if (not np.array_equal(topology.connectivity, current_topology.connectivity)
            or not np.array_equal(topology.model_cell_indices,
                                  current_topology.model_cell_indices)):
        raise ValueError("finite-element topology differs from current model cells")
    if topology.number_of_nodes != model.number_of_nodes:
        raise ValueError("finite-element topology does not match model nodes")
    if len(integration.cells) != topology.element_count:
        raise ValueError("integration must contain one cell per finite-element element")
    points, _ = integration.flatten()
    if points.shape != approximation.evaluation_points.shape:
        raise ValueError("integration and approximation point counts differ")
    expected_elements = np.empty(points.shape[0], dtype=np.int64)
    for element, cell in enumerate(integration.cells):
        if not np.array_equal(cell.connectivity, topology.connectivity[element]):
            raise ValueError(
                f"integration connectivity differs at finite-element element {element}")
        point_slice = integration.cell_point_slice(element)
        reference = approximation.reference_points[point_slice]
        if expected_reference is not None:
            matches = np.all(np.isclose(reference[:, None, :], expected_reference[None, :, :],
                                       rtol=0., atol=1.e-14), axis=2)
            if (len(reference) != len(expected_reference) or not np.all(matches.sum(axis=0) == 1)
                    or not np.all(matches.sum(axis=1) == 1)):
                raise ValueError("integration configuration requires its standard Gauss points")
        expected_elements[point_slice] = element
        evaluated = approximation.evaluation_points[point_slice]
        tolerance, relative_tolerance = _point_tolerance(
            model.nodes[cell.connectivity], evaluated)
        if np.any(np.abs(cell.points-evaluated) > tolerance):
            raise ValueError(
                "integration and approximation coordinates or order differ")
        values, derivatives = topology.element.shape_functions(reference)
        coordinates = model.nodes[cell.connectivity]
        mapped = values @ coordinates
        if np.any(np.abs(mapped-evaluated) > tolerance):
            raise ValueError("finite-element evaluation is stale for current model geometry")
        jacobians = np.einsum("ai,qaj->qij", coordinates, derivatives)
        determinants = np.linalg.det(jacobians)
        if np.any(determinants <= 0.0) or not np.all(np.isfinite(determinants)):
            raise ValueError("current finite-element geometry has a non-positive Jacobian")
        gradients = np.linalg.solve(
            jacobians.transpose(0, 2, 1), derivatives.transpose(0, 2, 1)
        ).transpose(0, 2, 1)
        if not np.allclose(cell.weights, determinants*reference_weights[point_slice],
                           rtol=relative_tolerance, atol=0.0):
            raise ValueError("integration weights differ from current geometry")
        if (not np.allclose(approximation.values[point_slice], values,
                            rtol=1.0e-12, atol=1.0e-14)
                or not np.allclose(approximation.gradients[point_slice], gradients,
                                   rtol=relative_tolerance,
                                   atol=relative_tolerance*np.max(np.abs(gradients)))):
            raise ValueError("finite-element shape data is stale for current model geometry")
    if not np.array_equal(approximation.element_indices, expected_elements):
        raise ValueError("integration and approximation element order differs")
