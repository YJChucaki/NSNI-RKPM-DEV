"""Tests for the solver-independent two-dimensional RKPM approximation."""

import unittest

import numpy as np

from approximation.meshfree import (
    RKPM2D,
    RKPMOptions,
    mirrored_voronoi_particle_volumes_3d,
    mirrored_voronoi_particle_weights,
)
from core import ComputationalModel


def regular_model(points_per_axis=7):
    coordinates = np.linspace(-1.5, 1.5, points_per_axis)
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    nodes = np.column_stack((x.ravel(), y.ravel()))
    spacing = coordinates[1]-coordinates[0]
    return ComputationalModel(
        nodes=nodes,
        nodal_weights=np.full(nodes.shape[0], spacing**2),
    ), spacing


class TestRKPM2D(unittest.TestCase):
    def test_mirrored_voronoi_weights_are_uniform_at_box_boundary(self):
        coordinates = np.linspace(-1.0, 1.0, 3)
        x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
        nodes = np.column_stack((x.ravel(), y.ravel()))

        weights = mirrored_voronoi_particle_weights(
            nodes, (-1.0, 1.0, -1.0, 1.0))

        np.testing.assert_allclose(weights, 1.0, atol=1.0e-14)

    def test_mirrored_voronoi_volumes_are_uniform_at_box_boundary(self):
        coordinates = np.arange(3.0)
        grid = np.meshgrid(
            coordinates, coordinates, coordinates, indexing="ij")
        nodes = np.column_stack([component.ravel() for component in grid])

        volumes = mirrored_voronoi_particle_volumes_3d(
            nodes, (0.0, 2.0, 0.0, 2.0, 0.0, 2.0))

        np.testing.assert_allclose(volumes, 1.0, atol=1.0e-12)

    def test_evaluates_without_legacy_solver_state(self):
        model, spacing = regular_model()
        points = np.array([
            [-0.50, -0.50], [0.00, 0.00], [0.35, -0.20], [0.50, 0.50],
        ])
        result = RKPM2D(RKPMOptions(horizon=2.2*spacing)).evaluate(
            model, points)

        self.assertEqual(len(result.supports), len(points))
        self.assertEqual(result.evaluation_points.shape, (4, 2))
        self.assertEqual(result.moment_condition.shape, (4,))
        self.assertLess(result.diagnostics.partition, 1.0e-12)
        self.assertLess(result.diagnostics.linear, 1.0e-12)
        self.assertLess(result.diagnostics.gradient, 1.0e-11)
        for point, support, shape in zip(
                points, result.supports, result.values):
            np.testing.assert_allclose(np.sum(shape), 1.0, atol=1.0e-12)
            np.testing.assert_allclose(shape @ model.nodes[support], point, atol=1.0e-12)

    def test_quadratic_basis_reproduces_constant_hessian_identities(self):
        model, spacing = regular_model(points_per_axis=9)
        points = np.array([[-0.25, 0.10], [0.0, 0.0], [0.30, -0.20]])
        result = RKPM2D(RKPMOptions(
            horizon=3.1*spacing,
            order=2,
            kernel_geometry="tensor-product",
        )).evaluate(model, points)

        self.assertLess(result.diagnostics.partition, 1.0e-11)
        self.assertLess(result.diagnostics.linear, 1.0e-11)
        self.assertLess(result.diagnostics.constant_hessian, 1.0e-10)
        self.assertLess(result.diagnostics.linear_hessian, 1.0e-10)
        self.assertLess(result.diagnostics.hessian_symmetry, 1.0e-11)

    def test_default_points_are_model_nodes(self):
        model, spacing = regular_model()
        result = RKPM2D(RKPMOptions(horizon=2.5*spacing)).evaluate(model)
        np.testing.assert_allclose(result.evaluation_points, model.nodes)
        self.assertEqual(len(result.shape_data.values), model.number_of_nodes)

    def test_shape_fields_share_one_readonly_support_pool(self):
        model, spacing = regular_model()
        result = RKPM2D(RKPMOptions(horizon=2.5*spacing)).evaluate(
            model, np.array([[-0.5, 0.0], [0.0, 0.0], [0.5, 0.0]]))
        data = result.shape_data

        self.assertEqual(data.offsets.shape, (4,))
        np.testing.assert_array_equal(data.support_sizes, np.diff(data.offsets))
        for point in range(len(data)):
            selection = data.point_slice(point)
            self.assertTrue(np.shares_memory(
                data.supports[point], data.flat_supports))
            self.assertTrue(np.shares_memory(
                data.values[point], data.flat_values))
            self.assertTrue(np.shares_memory(
                data.gradients[point], data.flat_gradients))
            self.assertTrue(np.shares_memory(
                data.hessians[point], data.flat_hessians))
            np.testing.assert_array_equal(
                data.supports[point], data.flat_supports[selection])
        self.assertFalse(data.flat_supports.flags.writeable)
        self.assertFalse(data.flat_gradients.flags.writeable)
        with self.assertRaises(ValueError):
            data.supports[0][0] = -1

        self.assertTrue(np.shares_memory(
            result.implicit_gradients[0], result.flat_implicit_gradients))
        self.assertFalse(result.flat_implicit_gradients.flags.writeable)

    def test_rejects_wrong_dimension_and_ill_conditioned_support(self):
        model_1d = ComputationalModel(np.array([[0.0], [1.0]]))
        approximation = RKPM2D(RKPMOptions(horizon=1.0))
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            approximation.evaluate(model_1d)

        model_2d = ComputationalModel(np.array([
            [0.0, 0.0], [1.0, 0.0], [2.0, 0.0],
        ]))
        with self.assertRaises(np.linalg.LinAlgError):
            approximation.evaluate(model_2d, np.array([[1.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
