"""Unit tests for the updated-Lagrangian constraint and linear layers."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from solvers import (
    AlgebraicSolveResult,
    AlgebraicSystem,
    LinearSystemSolver,
    NonlinearConstraintHandler,
    PrescribedDofConstraints,
    ULPenaltyConstraints,
)


class TestPrescribedDofConstraints(unittest.TestCase):
    def test_callable_values_are_applied_at_each_load_factor(self):
        constraints = PrescribedDofConstraints(
            [2, 0], lambda factor: np.array([2.0 * factor, -factor]), 4)
        displacement = np.zeros(4)

        constraints.apply(displacement, 0.25)

        np.testing.assert_allclose(displacement, [-0.25, 0.0, 0.5, 0.0])
        np.testing.assert_array_equal(constraints.free_dofs, [1, 3])

    def test_invalid_callback_shape_is_rejected(self):
        constraints = PrescribedDofConstraints([0], lambda _: np.zeros(2), 1)
        with self.assertRaises(ValueError):
            constraints.values_at(1.0)


class TestNonlinearConstraintHandler(unittest.TestCase):
    def test_penalty_and_reduced_increment_system(self):
        penalty = ULPenaltyConstraints(
            csr_matrix([[1.0, 0.0, 1.0]]),
            lambda factor: np.array([factor]),
            10.0,
        )
        handler = NonlinearConstraintHandler(
            3, fixed_dofs=[0], prescribed_values=[2.0],
            penalty_constraints=penalty)

        displacement = handler.apply_prescribed_values(
            np.zeros((3, 1)), 0.5)
        residual = handler.apply_residual(
            np.array([1.0, 2.0, 3.0]), displacement.ravel(), 0.5)
        tangent = handler.apply_tangent(np.eye(3))
        system = handler.prepare_increment_system(tangent, residual)

        np.testing.assert_allclose(displacement.ravel(), [2.0, 0.0, 0.0])
        np.testing.assert_allclose(residual, [16.0, 2.0, 18.0])
        np.testing.assert_allclose(system.matrix.toarray(), [[1.0, 0.0], [0.0, 11.0]])
        np.testing.assert_allclose(system.right_hand_side, [-2.0, -18.0])

        updated = handler.update(displacement, [0.5, -1.0], 0.5, 0.5)
        np.testing.assert_allclose(updated.ravel(), [2.0, 0.25, -0.5])

    def test_fully_prescribed_system_has_empty_increment(self):
        handler = NonlinearConstraintHandler(
            2, fixed_dofs=[0, 1], prescribed_values=[1.0, 2.0])
        system = handler.prepare_increment_system(np.eye(2), [3.0, 4.0])

        self.assertEqual(system.matrix.shape, (0, 0))
        self.assertEqual(system.right_hand_side.size, 0)
        np.testing.assert_array_equal(handler.update(
            np.zeros(2), [], 1.0, 1.0), [1.0, 2.0])


class TestAlgebraicSolvers(unittest.TestCase):
    def test_equilibrated_solver_solves_linearized_system(self):
        system = AlgebraicSystem(
            csr_matrix([[4.0, 1.0], [1.0, 3.0]]), np.array([1.0, 2.0]))
        expected = np.linalg.solve(system.matrix.toarray(), system.right_hand_side)

        result = LinearSystemSolver(equilibrate=True).solve(system)
        self.assertIsInstance(result, AlgebraicSolveResult)
        np.testing.assert_allclose(result.solution, expected)
        self.assertTrue(result.converged)
        np.testing.assert_allclose(
            result.residual,
            system.matrix @ result.solution-system.right_hand_side,
        )

    def test_singular_linearized_system_is_reported(self):
        system = AlgebraicSystem(csr_matrix((2, 2)), np.ones(2))
        with self.assertRaises(np.linalg.LinAlgError):
            LinearSystemSolver(equilibrate=True).solve(system)

    def test_strongly_scaled_system_is_equilibrated(self):
        system = AlgebraicSystem(
            csr_matrix([[1.0e-12, 0.0], [0.0, 1.0e12]]),
            np.array([1.0e-12, 1.0e12]),
        )
        result = LinearSystemSolver(equilibrate=True).solve(system)

        np.testing.assert_allclose(result.solution, [1.0, 1.0])
        self.assertTrue(result.converged)

    def test_empty_equilibrated_system(self):
        result = LinearSystemSolver(equilibrate=True).solve(
            AlgebraicSystem(csr_matrix((0, 0)), np.zeros(0)))

        self.assertEqual(result.solution.size, 0)
        self.assertTrue(result.converged)


if __name__ == "__main__":
    unittest.main()
