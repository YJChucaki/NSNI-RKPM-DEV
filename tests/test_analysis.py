"""Tests for the unified model-to-solution linear analysis entry point."""

import unittest
from unittest.mock import Mock

import numpy as np
from scipy.sparse import csr_matrix

from analysis import LinearAnalysis, LinearAnalysisOptions
from approximation.meshfree import RKPM2D, RKPMOptions
from approximation.meshfree.geometry import RkpmApproximationData
from assemble import LinearSystem
from assemble.elasticity import LinearElasticRKPMAssembler
from core import BodyForce, ComputationalModel, DirichletCondition
from integration import BackgroundCell, GaussIntegrationData, NodalIntegrationData
from solvers import FixedDofConstraints


class IdentityApproximation:
    """Minimal interpolating approximation used to isolate orchestration."""

    def evaluate(self, model, evaluation_points=None):
        points = model.nodes if evaluation_points is None else evaluation_points
        supports = tuple(np.array([index]) for index in range(len(points)))
        return RkpmApproximationData.from_arrays(
            evaluation_points=points,
            supports=supports,
            values=tuple(np.ones(1) for _ in supports),
            gradients=tuple(np.zeros((1, model.dimension)) for _ in supports),
            hessians=tuple(
                np.zeros((1, model.dimension, model.dimension))
                for _ in supports),
        )


def identity_system(model, approximation):
    size = model.number_of_nodes*model.dimension
    return LinearSystem(csr_matrix(np.eye(size)), np.arange(1.0, size+1.0))


class TestLinearAnalysis(unittest.TestCase):
    def setUp(self):
        self.model = ComputationalModel(
            nodes=np.array([[0.0, 0.0], [1.0, 0.0]]),
            node_sets={"left": np.array([0])},
            boundary_conditions=(
                DirichletCondition("left", (0, 1), (0.0, 2.0)),
            ),
        )

    def test_lagrange_pipeline_returns_all_typed_stage_results(self):
        result = LinearAnalysis(
            self.model,
            IdentityApproximation(),
            identity_system,
        ).run()

        self.assertIs(result.model, self.model)
        self.assertIs(result.boundary_approximation, result.approximation)
        self.assertIsInstance(result.approximation, RkpmApproximationData)
        self.assertIsInstance(result.system, LinearSystem)
        np.testing.assert_allclose(result.field, [[0.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(result.solution.constraint_residual, 0.0)
        self.assertTrue(result.solution.converged)

    def test_direct_and_none_do_not_evaluate_boundary_nodes(self):
        for enforcement in ("direct", "none"):
            method = IdentityApproximation()
            method.evaluate = Mock(wraps=method.evaluate)
            result = LinearAnalysis(
                self.model, method, identity_system,
                evaluation_points=self.model.nodes[::-1],
                options=LinearAnalysisOptions(boundary_enforcement=enforcement),
            ).run()
            self.assertEqual(method.evaluate.call_count, 1)
            self.assertIsNone(result.boundary_approximation)

    def test_explicit_pipeline_solves_precomputed_approximation_and_system(self):
        approximation = IdentityApproximation().evaluate(self.model)
        system = identity_system(self.model, approximation)

        result = LinearAnalysis(self.model).solve(approximation, system)

        self.assertIs(result.approximation, approximation)
        self.assertIs(result.system, system)
        np.testing.assert_allclose(result.field, [[0.0, 2.0], [3.0, 4.0]])
        self.assertTrue(result.solution.converged)

    def test_callback_run_requires_both_legacy_pipeline_inputs(self):
        with self.assertRaisesRegex(ValueError, "run requires both"):
            LinearAnalysis(self.model).run()

    def test_direct_pipeline_merges_model_and_extra_fixed_dofs(self):
        result = LinearAnalysis(
            self.model,
            IdentityApproximation(),
            identity_system,
            options=LinearAnalysisOptions(boundary_enforcement="direct"),
            fixed=FixedDofConstraints(np.array([2]), np.array([8.0])),
        ).run()

        np.testing.assert_allclose(result.field, [[0.0, 2.0], [8.0, 4.0]])
        self.assertTrue(result.solution.converged)

    def test_penalty_pipeline_uses_the_same_model_conditions(self):
        result = LinearAnalysis(
            self.model,
            IdentityApproximation(),
            identity_system,
            options=LinearAnalysisOptions(
                boundary_enforcement="penalty",
                penalty_parameter=1.0e8,
            ),
        ).run()

        np.testing.assert_allclose(result.field[0], [0.0, 2.0], atol=3.0e-8)
        self.assertLess(np.linalg.norm(result.solution.constraint_residual), 3.0e-8)
        self.assertTrue(result.solution.converged)

    def test_explicit_solve_rejects_non_nodal_boundary_data(self):
        approximation = IdentityApproximation().evaluate(
            self.model, self.model.nodes[::-1])
        with self.assertRaisesRegex(ValueError, "evaluated at model nodes"):
            LinearAnalysis(self.model).solve(
                approximation, identity_system(self.model, approximation))

    def test_run_evaluates_boundary_nodes_separately(self):
        result = LinearAnalysis(
            self.model, IdentityApproximation(), identity_system,
            evaluation_points=self.model.nodes[::-1],
        ).run()
        np.testing.assert_allclose(result.boundary_approximation.evaluation_points,
                                   self.model.nodes)
        np.testing.assert_allclose(result.coefficient_field,
                                   [[0.0, 2.0], [3.0, 4.0]])

    def test_runs_real_rkpm_and_elasticity_assembly_through_one_entry(self):
        coordinates = np.linspace(-1.0, 1.0, 5)
        x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
        nodes = np.column_stack((x.ravel(), y.ravel()))
        count = nodes.shape[0]
        spacing = coordinates[1]-coordinates[0]
        integration = NodalIntegrationData(
            indices=np.arange(count),
            volumes=np.full(count, spacing**2),
            first_moments=np.zeros((count, 2)),
            second_moments=np.broadcast_to(
                np.eye(2)*(spacing**2/12.0), (count, 2, 2)),
        )
        left = np.flatnonzero(nodes[:, 0] == coordinates[0])
        model = ComputationalModel(
            nodes=nodes,
            node_sets={"left": left},
            nodal_weights=np.full(count, spacing**2),
            integration_data=integration,
            boundary_conditions=(
                DirichletCondition("left", (0, 1), 0.0),
            ),
            loads=(BodyForce(np.array([1.0, 0.0])),),
        )
        material = np.array([
            [2.0, 0.5, 0.0],
            [0.5, 2.0, 0.0],
            [0.0, 0.0, 0.75],
        ])

        def assemble(current_model, approximation):
            return LinearElasticRKPMAssembler(
                current_model,
                approximation,
                material,
                stabilization_material=material,
                stabilization_scale=1.0,
            ).assemble()

        result = LinearAnalysis(
            model,
            RKPM2D(RKPMOptions(horizon=2.5*spacing)),
            assemble,
        ).run()

        self.assertEqual(result.field.shape, (count, 2))
        self.assertLess(result.approximation.diagnostics.partition, 1.0e-11)
        self.assertTrue(result.solution.converged)
        self.assertLess(
            np.linalg.norm(result.solution.constraint_residual), 1.0e-9)

    def test_gauss_pipeline_uses_integration_points_by_default(self):
        nodes = np.array([[0.0], [1.0]])
        gauss_points = np.array([[0.2], [0.8]])
        model = ComputationalModel(
            nodes=nodes,
            integration_data=GaussIntegrationData(
                number_of_nodes=2,
                cells=(BackgroundCell([0, 1], gauss_points, [0.5, 0.5]),)),
        )
        result = LinearAnalysis(
            model, IdentityApproximation(), identity_system,
        ).run()
        np.testing.assert_allclose(
            result.approximation.evaluation_points, gauss_points)


if __name__ == "__main__":
    unittest.main()
