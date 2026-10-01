"""P1 verification for trilinear HEX8 geometry and approximation."""

import unittest

import numpy as np

from approximation.fem import Hex8, hex8_shape_functions
from core import ComputationalModel, HEX8_REFERENCE_NODES
from integration import tensor_product_gauss_rule
from preprocessing import (
    build_model,
    create_structured_hex8_mesh,
    gauss_integration_from_mesh,
)
from preprocessing.mesh import CellBlock


class TestHex8ReferenceShapes(unittest.TestCase):
    def test_kronecker_partition_and_reference_gradient_sum(self):
        values, gradients = hex8_shape_functions(HEX8_REFERENCE_NODES)
        np.testing.assert_allclose(values, np.eye(8), atol=1.0e-15)
        points = np.vstack((np.zeros((1, 3)), HEX8_REFERENCE_NODES/3.0))
        values, gradients = hex8_shape_functions(points)
        np.testing.assert_allclose(values.sum(axis=1), 1.0, atol=1.0e-15)
        np.testing.assert_allclose(gradients.sum(axis=1), 0.0, atol=1.0e-15)

    def test_rejects_invalid_reference_points(self):
        for points in (np.zeros(3), [[1.01, 0.0, 0.0]], [[np.nan, 0.0, 0.0]]):
            with self.subTest(points=points):
                with self.assertRaises(ValueError):
                    hex8_shape_functions(points)


class TestHex8PhysicalEvaluation(unittest.TestCase):
    @staticmethod
    def model(coordinates):
        return ComputationalModel(
            nodes=np.asarray(coordinates, dtype=float),
            cells=(CellBlock("hexahedron", np.arange(8).reshape(1, 8)),),
        )

    def test_affine_mapping_and_linear_field_reproduction(self):
        transform = np.array([
            [1.2, 0.2, -0.1],
            [0.1, 0.8, 0.15],
            [0.0, 0.2, 1.1],
        ])
        shift = np.array([3.0, -2.0, 0.7])
        nodes = HEX8_REFERENCE_NODES @ transform.T+shift
        reference = np.array([
            [-0.7, 0.2, 0.4], [0.0, 0.0, 0.0], [0.6, -0.3, 0.1],
        ])
        data = Hex8().evaluate_reference(self.model(nodes), reference)
        np.testing.assert_allclose(data.evaluation_points,
                                   reference @ transform.T+shift, atol=2.0e-15)
        scalar_gradient = np.array([0.7, -1.3, 0.25])
        nodal_field = 2.4+nodes @ scalar_gradient
        for point, (values, gradients) in enumerate(zip(data.values, data.gradients)):
            expected = 2.4+data.evaluation_points[point] @ scalar_gradient
            np.testing.assert_allclose(values @ nodal_field, expected, atol=2.0e-15)
            np.testing.assert_allclose(gradients.T @ nodal_field,
                                       scalar_gradient, atol=2.0e-14)
            np.testing.assert_allclose(gradients.sum(axis=0), 0.0, atol=2.0e-15)

    def test_valid_nonaffine_distorted_element_reproduces_coordinates(self):
        nodes = 0.5*(HEX8_REFERENCE_NODES+1.0)
        nodes[6] += [0.18, -0.09, 0.12]
        reference, _ = tensor_product_gauss_rule(2, 3)
        data = Hex8().evaluate_reference(self.model(nodes), reference)
        for values, gradients, point in zip(
                data.values, data.gradients, data.evaluation_points):
            np.testing.assert_allclose(values @ nodes, point, atol=2.0e-15)
            np.testing.assert_allclose(gradients.T @ nodes, np.eye(3), atol=2.0e-14)

    def test_reports_inverted_and_ill_conditioned_elements(self):
        for transform, message in (
                (np.diag([-1.0, 1.0, 1.0]), "non-positive Jacobian"),
                (np.diag([1.0, 1.0, 1.0e-13]), "Jacobian condition")):
            with self.subTest(message=message):
                nodes = HEX8_REFERENCE_NODES @ transform.T
                with self.assertRaisesRegex(ValueError, message):
                    Hex8().evaluate_reference(self.model(nodes), [[0.0, 0.0, 0.0]])

    def test_explicit_element_indices_support_different_local_points(self):
        mesh = create_structured_hex8_mesh([0, 0, 0], [2, 1, 1], (2, 1, 1))
        model = build_model(mesh)
        reference = np.array([[0.0, 0.0, 0.0], [0.5, -0.5, 0.25]])
        data = Hex8().evaluate_reference(model, reference, [1, 0])
        np.testing.assert_array_equal(data.element_indices, [1, 0])
        np.testing.assert_allclose(data.evaluation_points,
                                   [[1.5, 0.5, 0.5], [0.75, 0.25, 0.625]])


class TestStructuredHex8Mesh(unittest.TestCase):
    def test_boundary_sets_are_independent_of_coordinate_scale(self):
        for size, origin in ((1.e-13, 0.), (1., 0.), (1., 1.e9)):
            with self.subTest(size=size, origin=origin):
                mesh = create_structured_hex8_mesh(
                    [origin]*3, [origin+size]*3, (2, 2, 2))
                for axis in "xyz":
                    self.assertEqual(len(mesh.point_sets[f"{axis}_min"]), 9)
                    self.assertEqual(len(mesh.point_sets[f"{axis}_max"]), 9)
                    self.assertEqual(len(np.intersect1d(
                        mesh.point_sets[f"{axis}_min"], mesh.point_sets[f"{axis}_max"])), 0)
                self.assertEqual(len(mesh.point_sets["boundary"]), 26)
                self.assertNotIn(13, mesh.point_sets["boundary"])

    def test_mesh_connectivity_sets_and_integration_offsets(self):
        mesh = create_structured_hex8_mesh(
            [-1.0, 2.0, 0.5], [3.0, 4.0, 2.5], (2, 1, 2))
        self.assertEqual(mesh.points.shape, (18, 3))
        self.assertEqual(mesh.cells[0].connectivity.shape, (4, 8))
        self.assertEqual(mesh.point_sets["x_min"].size, 6)
        self.assertEqual(mesh.point_sets["boundary"].size, 18)
        integration = gauss_integration_from_mesh(mesh, order=2)
        model = build_model(mesh, integration_data=integration)
        reference, _ = tensor_product_gauss_rule(2, 3)
        approximation = Hex8().evaluate_reference(model, reference)
        np.testing.assert_array_equal(
            approximation.element_indices, np.repeat(np.arange(4), 8))
        np.testing.assert_array_equal(
            integration.cell_point_offsets, [0, 8, 16, 24, 32])
        np.testing.assert_allclose(
            approximation.evaluation_points, integration.flatten()[0])
        self.assertAlmostEqual(integration.total_measure, 16.0)


if __name__ == "__main__":
    unittest.main()
