"""Tests for the method-neutral polynomial-reproduction checks."""

import unittest
from dataclasses import dataclass

import numpy as np

from approximation.meshfree import RKPM2D, RKPMOptions
from approximation.result import ShapeFunctionData
from core import ComputationalModel
from verification.consistency import (
    ConsistencyReport,
    ReproductionCondition,
    check_approximation,
    check_reproduction,
)


@dataclass(frozen=True)
class _Evaluation:
    """Minimal structural stand-in for the ApproximationEvaluation protocol."""

    evaluation_points: np.ndarray
    shape_data: ShapeFunctionData


def linear_patch_evaluation(values=(0.5, 0.5), gradients=(-0.5, 0.5)):
    """Two-node 1-D linear patch at x=0, exact to machine precision."""
    source = np.array([[-1.0], [1.0]])
    points = np.array([[0.0]])
    shape_data = ShapeFunctionData(
        supports=(np.array([0, 1]),),
        values=(np.array(values, dtype=float),),
        gradients=(np.array(gradients, dtype=float).reshape(2, 1),),
    )
    return _Evaluation(points, shape_data), source


def regular_model(points_per_axis=7):
    coordinates = np.linspace(-1.5, 1.5, points_per_axis)
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    nodes = np.column_stack((x.ravel(), y.ravel()))
    spacing = coordinates[1]-coordinates[0]
    return ComputationalModel(
        nodes=nodes,
        nodal_weights=np.full(nodes.shape[0], spacing**2),
    ), spacing


class TestConsistencyConditions(unittest.TestCase):
    def test_shape_data_packs_ragged_fields_with_shared_offsets(self):
        data = ShapeFunctionData(
            supports=(np.array([0, 2]), np.array([1, 2, 3])),
            values=(np.array([0.4, 0.6]), np.array([0.2, 0.3, 0.5])),
            gradients=(np.ones((2, 2)), np.full((3, 2), 2.0)),
            hessians=(np.ones((2, 2, 2)), np.full((3, 2, 2), 3.0)),
            third_derivatives=(
                np.ones((2, 2, 2, 2)),
                np.full((3, 2, 2, 2), 4.0)),
        )

        np.testing.assert_array_equal(data.offsets, [0, 2, 5])
        np.testing.assert_array_equal(data.support_sizes, [2, 3])
        self.assertEqual(data.point_slice(-1), slice(2, 5))
        for flat, views in (
                (data.flat_supports, data.supports),
                (data.flat_values, data.values),
                (data.flat_gradients, data.gradients),
                (data.flat_hessians, data.hessians),
                (data.flat_third_derivatives, data.third_derivatives)):
            self.assertFalse(flat.flags.writeable)
            self.assertTrue(all(np.shares_memory(view, flat) for view in views))

    def test_shape_data_rejects_fields_that_do_not_follow_support_offsets(self):
        supports = (np.array([0, 1]), np.array([2]),)
        values = (np.ones(2), np.ones(1))
        with self.assertRaisesRegex(ValueError, "gradients count"):
            ShapeFunctionData(
                supports=supports, values=values,
                gradients=(np.ones((2, 2)),))
        with self.assertRaisesRegex(ValueError, "point 1"):
            ShapeFunctionData(
                supports=supports, values=values,
                gradients=(np.ones((2, 2)), np.ones((2, 2))))

    def test_linear_patch_satisfies_every_condition(self):
        evaluation, source = linear_patch_evaluation()

        report = check_reproduction(evaluation, source, order=1)

        self.assertIsInstance(report, ConsistencyReport)
        self.assertEqual(report.derivative_levels, (0, 1))
        self.assertLess(report.maximum(), 1.0e-15)
        self.assertTrue(report.satisfied(1.0e-12))

    def test_partition_of_unity_is_named_and_localised(self):
        evaluation, source = linear_patch_evaluation()

        report = check_reproduction(
            evaluation, source, order=0, derivative_levels=(0,))

        names = set(report.summary())
        self.assertEqual(names, {"partition_of_unity"})
        condition = report.worst
        self.assertIsInstance(condition, ReproductionCondition)
        self.assertEqual(condition.name, "partition_of_unity")
        self.assertEqual(condition.level, 0)
        self.assertEqual(condition.worst_point, 0)
        self.assertEqual(condition.worst_location, (0.0,))

    def test_broken_partition_of_unity_is_detected(self):
        evaluation, source = linear_patch_evaluation(values=(0.6, 0.6))

        report = check_reproduction(evaluation, source, order=0)

        self.assertAlmostEqual(report.maximum(), 0.2, places=14)
        self.assertEqual(report.worst.name, "partition_of_unity")
        self.assertFalse(report.satisfied(1.0e-12))
        self.assertTrue(report.satisfied(0.25))

    def test_wrong_gradient_is_detected_at_derivative_level(self):
        evaluation, source = linear_patch_evaluation(gradients=(-1.0, 1.0))

        report = check_reproduction(evaluation, source, order=1)

        self.assertAlmostEqual(report.maximum(level=1), 1.0, places=14)
        self.assertLess(report.maximum(level=0), 1.0e-15)
        failing = {
            condition.name for condition in report.conditions
            if not condition.satisfied(1.0e-12)}
        self.assertEqual(failing, {"d[1]_field[1]"})

    def test_derivative_levels_follow_published_data(self):
        source = np.array([[-1.0], [1.0]])
        points = np.array([[0.0]])
        supports = (np.array([0, 1]),)
        values = (np.array([0.5, 0.5]),)

        without_derivatives = _Evaluation(
            points, ShapeFunctionData(supports=supports, values=values))
        with_gradients = _Evaluation(points, ShapeFunctionData(
            supports=supports, values=values,
            gradients=(np.array([[-0.5], [0.5]]),)))
        with_hessians = _Evaluation(points, ShapeFunctionData(
            supports=supports, values=values,
            gradients=(np.array([[-0.5], [0.5]]),),
            hessians=(np.zeros((2, 1, 1)),)))

        self.assertEqual(
            check_reproduction(without_derivatives, source).derivative_levels,
            (0,))
        self.assertEqual(
            check_reproduction(with_gradients, source).derivative_levels, (0, 1))
        self.assertEqual(
            check_reproduction(with_hessians, source).derivative_levels, (0, 1, 2))

    def test_requesting_unpublished_derivative_level_raises(self):
        source = np.array([[-1.0], [1.0]])
        evaluation = _Evaluation(
            np.array([[0.0]]),
            ShapeFunctionData(
                supports=(np.array([0, 1]),),
                values=(np.array([0.5, 0.5]),)))

        with self.assertRaises(ValueError):
            check_reproduction(evaluation, source, derivative_levels=(1,))

    def test_support_index_outside_source_points_raises(self):
        evaluation = _Evaluation(
            np.array([[0.0]]),
            ShapeFunctionData(
                supports=(np.array([0, 5]),),
                values=(np.array([0.5, 0.5]),)))

        with self.assertRaises(ValueError):
            check_reproduction(evaluation, np.array([[-1.0], [1.0]]))

    def test_mismatched_dimension_raises(self):
        evaluation = _Evaluation(
            np.array([[0.0, 0.0, 0.0]]),
            ShapeFunctionData(
                supports=(np.array([0, 1]),),
                values=(np.array([0.5, 0.5]),)))

        with self.assertRaises(ValueError):
            check_reproduction(evaluation, np.array([[-1.0], [1.0]]))

    def test_missing_protocol_attributes_raise(self):
        with self.assertRaises(TypeError):
            check_reproduction(object(), np.array([[-1.0], [1.0]]))


class TestRkpmReproduction(unittest.TestCase):
    def test_matches_rkpm_internal_diagnostics(self):
        model, spacing = regular_model()
        points = np.array([
            [-0.50, -0.50], [0.00, 0.00], [0.35, -0.20], [0.50, 0.50]])
        result = RKPM2D(RKPMOptions(horizon=2.2*spacing)).evaluate(model, points)

        report = check_reproduction(result, model.nodes, order=1)

        def level_max(level, predicate):
            return max(
                condition.maximum_error for condition in report.conditions
                if condition.level == level and predicate(condition))

        diagnostics = result.diagnostics
        # Both implementations differ only in summation order, so the residuals
        # agree to machine precision; an absolute floor is required because the
        # compared quantities are themselves at rounding level.
        np.testing.assert_allclose(
            report.summary()["partition_of_unity"], diagnostics.partition,
            rtol=1.0e-9, atol=1.0e-14)
        np.testing.assert_allclose(
            level_max(0, lambda c: any(c.field)), diagnostics.linear,
            rtol=1.0e-9, atol=1.0e-14)
        np.testing.assert_allclose(
            level_max(1, lambda c: any(c.field)), diagnostics.gradient,
            rtol=1.0e-9, atol=1.0e-14)
        np.testing.assert_allclose(
            level_max(2, lambda c: not any(c.field)),
            diagnostics.constant_hessian, rtol=1.0e-9, atol=1.0e-14)
        np.testing.assert_allclose(
            level_max(2, lambda c: sum(c.field) == 1),
            diagnostics.linear_hessian, rtol=1.0e-9, atol=1.0e-14)

    def test_linear_rkpm_passes_first_order_patch_test(self):
        model, spacing = regular_model()

        report = check_approximation(
            RKPM2D(RKPMOptions(horizon=2.2*spacing)), model, order=1)

        self.assertTrue(
            report.satisfied(1.0e-12),
            msg=f"linear RKPM failed its patch test:\n{report.describe(1.0e-12)}")
        self.assertEqual(set(report.by_level()), {0, 1, 2})

    def test_quadratic_rkpm_reproduces_second_order(self):
        model, spacing = regular_model(points_per_axis=11)
        interior = np.array([
            [-0.30, 0.30], [0.00, 0.00], [0.30, -0.15], [0.15, 0.15]])

        report = check_approximation(
            RKPM2D(RKPMOptions(horizon=3.0*spacing, order=2)),
            model, order=2, evaluation_points=interior)

        self.assertTrue(
            report.satisfied(1.0e-9),
            msg=f"quadratic RKPM failed second-order reproduction:\n"
                f"{report.describe(1.0e-9)}")

    def test_convenience_wrapper_matches_manual_pipeline(self):
        model, spacing = regular_model()
        options = RKPMOptions(horizon=2.2*spacing)

        wrapped = check_approximation(RKPM2D(options), model, order=1)
        manual = check_reproduction(
            RKPM2D(options).evaluate(model), model.nodes, order=1)

        self.assertEqual(wrapped.summary().keys(), manual.summary().keys())
        for name, error in manual.summary().items():
            np.testing.assert_allclose(
                wrapped.summary()[name], error, rtol=1.0e-12, atol=1.0e-18)

    def test_report_helpers_and_describe(self):
        model, spacing = regular_model()
        report = check_approximation(
            RKPM2D(RKPMOptions(horizon=2.2*spacing)), model, order=1)

        self.assertEqual(
            set(report.by_level()), set(report.derivative_levels))
        self.assertGreaterEqual(
            report.maximum(), report.maximum(level=1))
        self.assertEqual(
            report.maximum(), report.worst.maximum_error)
        self.assertIn("partition_of_unity", report.summary())
        self.assertIn("consistency order=1", report.describe())
        self.assertIn("partition_of_unity", report.describe(1.0e-12))

        with self.assertRaises(ValueError):
            report.maximum(level=7)


if __name__ == "__main__":
    unittest.main()
