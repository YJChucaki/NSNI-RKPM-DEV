"""Checks for the integration-scheme abstraction and background-cell data."""

import unittest
from dataclasses import replace

import numpy as np

from core.model import ComputationalModel
from integration import (
    BackgroundCell,
    GaussIntegrationData,
    IntegrationScheme,
    NodalIntegrationData,
    QuadratureData,
    resolve_quadrature,
    tensor_product_gauss_rule,
)
from preprocessing import PointCloud, build_model


def _unit_square_cell(order: int = 2) -> BackgroundCell:
    """One background quad cell covering the unit square with 4 corner nodes."""
    reference_points, reference_weights = tensor_product_gauss_rule(order, 2)
    points = 0.5 + 0.5*reference_points
    weights = 0.25*reference_weights
    return BackgroundCell([0, 1, 2, 3], points, weights)


def _nodal_data(node_count: int = 2) -> NodalIntegrationData:
    zeros = np.zeros((node_count, 2))
    moments = np.zeros((node_count, 2, 2))
    return NodalIntegrationData(
        indices=np.arange(node_count),
        volumes=np.ones(node_count),
        first_moments=zeros,
        second_moments=moments,
    )


class TestGaussRule(unittest.TestCase):
    def test_two_dimensional_rule_is_exact_for_quadratics(self):
        points, weights = tensor_product_gauss_rule(2, 2)
        self.assertEqual(points.shape, (4, 2))
        self.assertEqual(weights.shape, (4,))
        self.assertAlmostEqual(float(np.sum(weights)), 4.0)
        self.assertAlmostEqual(
            float(np.sum(weights*points[:, 0]**2)), 4.0/3.0)
        self.assertAlmostEqual(
            float(np.sum(weights*points[:, 0]**2*points[:, 1]**2)), 4.0/9.0)

    def test_three_dimensional_rule_has_tensor_product_size(self):
        points, weights = tensor_product_gauss_rule(2, 3)
        self.assertEqual(points.shape, (8, 3))
        self.assertAlmostEqual(float(np.sum(weights)), 8.0)

    def test_rule_rejects_invalid_order_and_dimension(self):
        with self.assertRaises(ValueError):
            tensor_product_gauss_rule(0, 2)
        with self.assertRaises(ValueError):
            tensor_product_gauss_rule(1.5, 2)
        with self.assertRaises(ValueError):
            tensor_product_gauss_rule(True, 2)
        with self.assertRaises(ValueError):
            tensor_product_gauss_rule(2, 4)


class TestBackgroundCell(unittest.TestCase):
    def test_physical_measure_and_dimension(self):
        cell = _unit_square_cell()
        self.assertEqual(cell.dimension, 2)
        self.assertEqual(cell.points.shape, (4, 2))
        self.assertAlmostEqual(cell.measure, 1.0)

    def test_rejects_invalid_geometry(self):
        points = np.array([[0.5, 0.5]])
        with self.assertRaises(ValueError):
            BackgroundCell([], points, [1.0])
        with self.assertRaises(ValueError):
            BackgroundCell([0, -1], points, [1.0])
        with self.assertRaises(ValueError):
            BackgroundCell([0, 0], points, [1.0])
        with self.assertRaises(ValueError):
            BackgroundCell([0], points, [1.0, 2.0])
        with self.assertRaises(ValueError):
            BackgroundCell([0], points, [0.0])
        with self.assertRaises(ValueError):
            BackgroundCell([0], np.array([[0.5, 0.5, 0.5, 0.5]]), [1.0])


class TestGaussIntegrationData(unittest.TestCase):
    def test_satisfies_scheme_contract(self):
        data = GaussIntegrationData(
            number_of_nodes=4, cells=(_unit_square_cell(),))
        self.assertIsInstance(data, IntegrationScheme)
        self.assertEqual(data.scheme_name, "gauss-background-cells")
        self.assertEqual(data.number_of_nodes, 4)
        self.assertEqual(data.background_node_count, 4)
        self.assertEqual(data.dimension, 2)
        self.assertEqual(data.integration_point_count, 4)
        self.assertAlmostEqual(data.total_measure, 1.0)

    def test_rejects_invalid_cells(self):
        square = _unit_square_cell()
        line = BackgroundCell([0, 1], [[0.5]], [1.0])
        with self.assertRaises(ValueError):
            GaussIntegrationData(number_of_nodes=4, cells=())
        with self.assertRaises(TypeError):
            GaussIntegrationData(number_of_nodes=4, cells=("cell",))
        with self.assertRaises(ValueError):
            GaussIntegrationData(number_of_nodes=4, cells=(square, line))
        with self.assertRaises(ValueError):
            GaussIntegrationData(
                number_of_nodes=3,
                cells=(BackgroundCell([0, 1, 3], square.points, square.weights),))
        with self.assertRaises(ValueError):
            GaussIntegrationData(number_of_nodes=0, cells=(square,))

    def test_background_mesh_node_count_is_independent_of_model_nodes(self):
        data = GaussIntegrationData(
            number_of_nodes=7,
            cells=(_unit_square_cell(),),
            background_node_count=4,
        )
        self.assertEqual(data.number_of_nodes, 7)
        self.assertEqual(data.background_node_count, 4)

    def test_cell_offsets_preserve_flat_point_membership(self):
        first = _unit_square_cell(order=1)
        second = _unit_square_cell(order=2)
        data = GaussIntegrationData(
            number_of_nodes=4, cells=(first, second))

        np.testing.assert_array_equal(data.cell_point_offsets, [0, 1, 5])
        self.assertFalse(data.cell_point_offsets.flags.writeable)
        points, weights = data.flatten()
        np.testing.assert_allclose(
            points[data.cell_point_slice(0)], first.points)
        np.testing.assert_allclose(
            points[data.cell_point_slice(1)], second.points)
        np.testing.assert_allclose(
            weights[data.cell_point_slice(-1)], second.weights)


class TestModelIntegrationScheme(unittest.TestCase):
    def setUp(self):
        self.nodes = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def test_model_accepts_gauss_background_cells(self):
        data = GaussIntegrationData(
            number_of_nodes=4, cells=(_unit_square_cell(),))
        model = ComputationalModel(nodes=self.nodes, integration_data=data)
        self.assertIs(model.integration_data, data)

    def test_model_accepts_nodal_integration(self):
        data = _nodal_data(4)
        self.assertIsInstance(data, IntegrationScheme)
        self.assertEqual(data.scheme_name, "nodal")
        self.assertEqual(data.integration_point_count, 4)
        model = ComputationalModel(nodes=self.nodes, integration_data=data)
        self.assertIs(model.integration_data, data)

    def test_model_rejects_unknown_scheme_and_mismatched_data(self):
        with self.assertRaises(TypeError):
            ComputationalModel(nodes=self.nodes, integration_data=object())
        with self.assertRaises(ValueError):
            ComputationalModel(
                nodes=self.nodes,
                integration_data=GaussIntegrationData(
                    number_of_nodes=3, cells=(_unit_square_cell(),)))
        with self.assertRaises(ValueError):
            ComputationalModel(
                nodes=self.nodes,
                integration_data=GaussIntegrationData(
                    number_of_nodes=4,
                    cells=(BackgroundCell(
                        [0, 1], np.array([[0.5], [0.5]]), [0.5, 0.5]),)))

    def test_build_model_carries_gauss_data(self):
        cloud = PointCloud(self.nodes)
        data = GaussIntegrationData(
            number_of_nodes=4, cells=(_unit_square_cell(),))
        model = build_model(cloud, integration_data=data)
        self.assertIs(model.integration_data, data)


class TestQuadratureView(unittest.TestCase):
    def setUp(self):
        self.nodes = np.array(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def test_nodal_view_preserves_node_alignment(self):
        data = _nodal_data(4)
        quad = resolve_quadrature(self.nodes, data)
        self.assertIsInstance(quad, QuadratureData)
        self.assertTrue(quad.is_nodal)
        self.assertTrue(quad.supports_taylor_stabilization)
        self.assertEqual(quad.point_count, 4)
        np.testing.assert_array_equal(quad.points, self.nodes)
        np.testing.assert_array_equal(quad.active, np.arange(4))
        np.testing.assert_allclose(quad.weights, data.volumes)
        np.testing.assert_allclose(quad.first_moments, data.first_moments)
        self.assertIsNone(quad.cell_point_offsets)
        with self.assertRaisesRegex(ValueError, "no background-cell index"):
            quad.cell_point_slice(0)

    def test_gauss_view_flattens_cells_to_points(self):
        square = _unit_square_cell()
        data = GaussIntegrationData(number_of_nodes=4, cells=(square, square))
        quad = resolve_quadrature(self.nodes, data)
        self.assertFalse(quad.is_nodal)
        self.assertFalse(quad.supports_taylor_stabilization)
        self.assertEqual(quad.point_count, 8)
        np.testing.assert_array_equal(quad.cell_point_offsets, [0, 4, 8])
        self.assertEqual(quad.cell_point_slice(-1), slice(4, 8))
        np.testing.assert_array_equal(quad.active, np.arange(8))
        np.testing.assert_allclose(quad.weights.sum(), 2.0)
        np.testing.assert_allclose(quad.first_moments, 0.0)
        np.testing.assert_allclose(quad.second_moments, 0.0)
        np.testing.assert_allclose(quad.points[:4], square.points)

    def test_resolve_passes_through_existing_view(self):
        quad = resolve_quadrature(self.nodes, _nodal_data(4))
        self.assertIs(resolve_quadrature(self.nodes, quad), quad)

    def test_cell_offsets_reject_noninteger_and_invalid_partitions(self):
        quad = resolve_quadrature(self.nodes, GaussIntegrationData(
            number_of_nodes=4, cells=(_unit_square_cell(),)))
        for offsets in ([0, 1.9, 4], [0, np.nan, 4], [0, np.inf, 4],
                        [False, True], ["0", "4"], [0, 2**64],
                        [0, -1, 4], [0, 2, 2, 4], [1, 4], [0, 3],
                        [[0, 4]], []):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                replace(quad, cell_point_offsets=offsets)
        result = replace(quad, cell_point_offsets=[0.0, 2.0, 4.0])
        np.testing.assert_array_equal(result.cell_point_offsets, [0, 2, 4])
        self.assertFalse(result.cell_point_offsets.flags.writeable)

    def test_nodal_rule_can_supply_centered_control_volume_points(self):
        points = self.nodes + np.array([0.125, -0.25])
        base = _nodal_data(4)
        data = NodalIntegrationData(
            indices=base.indices,
            volumes=base.volumes,
            first_moments=base.first_moments,
            second_moments=base.second_moments,
            points=points,
        )
        quad = resolve_quadrature(self.nodes, data)
        np.testing.assert_allclose(quad.points, points)
        self.assertTrue(quad.is_nodal)

    def test_resolve_rejects_misaligned_nodal_data(self):
        with self.assertRaises(ValueError):
            resolve_quadrature(self.nodes[:2], _nodal_data(4))

    def test_quadrature_view_validates_arrays(self):
        with self.assertRaises(ValueError):
            QuadratureData(
                scheme_name="bad", is_nodal=False, dimension=2, point_count=1,
                points=np.zeros((1, 2)), weights=np.array([1.0]),
                active=np.array([0]), first_moments=np.zeros((1, 2)),
                second_moments=np.zeros((1, 1, 2)))
        with self.assertRaises(ValueError):
            QuadratureData(
                scheme_name="bad", is_nodal=False, dimension=2, point_count=1,
                points=np.zeros((1, 2)), weights=np.array([0.0]),
                active=np.array([0]), first_moments=np.zeros((1, 2)),
                second_moments=np.zeros((1, 2, 2)))


if __name__ == "__main__":
    unittest.main()
