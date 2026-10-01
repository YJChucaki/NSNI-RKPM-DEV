"""Tests for the solver-independent sparse linear solve layer."""

import importlib.util
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from assemble import LinearSystem
from core import ComputationalModel, DirichletCondition
from solvers import (
    AlgebraicSystem,
    FixedDofConstraints,
    LinearConstraints,
    LinearSystemSolver,
    KrylovLinearSystemSolver,
    PardisoLinearSystemSolver,
    PenaltyConstraints,
    TaichiLinearSystemSolver,
    build_rkpm_dirichlet_constraints,
    prepare_linear_system,
    recover_linear_solution,
)


def solve_physical(system, **constraint_data):
    prepared = prepare_linear_system(system, **constraint_data)
    algebraic = LinearSystemSolver().solve(prepared.system)
    return prepared, algebraic, recover_linear_solution(prepared, algebraic)


class TestLinearSystemSolver(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("pypardiso"), "Pardiso is not installed")
    def test_pardiso_solver_uses_requested_mkl_threads(self):
        import ctypes

        system = AlgebraicSystem(
            csr_matrix([[3.0, 1.0], [1.0, 2.0]]),
            np.array([7.0, 5.0]))
        solver = PardisoLinearSystemSolver(thread_count=2)
        result = solver.solve(system)
        get_threads = solver._solver.libmkl.MKL_Get_Max_Threads
        get_threads.restype = ctypes.c_int

        np.testing.assert_allclose(result.solution, [1.8, 1.6])
        self.assertEqual(get_threads(), 2)
        self.assertTrue(result.converged)

    @unittest.skipUnless(
        importlib.util.find_spec("taichi"), "Taichi is not installed")
    def test_taichi_solver_matches_dense_nonsymmetric_solution(self):
        system = AlgebraicSystem(
            csr_matrix([[3.0, 2.0], [-1.0, 4.0]]),
            np.array([7.0, 5.0]),
        )

        result = TaichiLinearSystemSolver(equilibrate=True).solve(system)

        np.testing.assert_allclose(
            result.solution,
            np.linalg.solve(system.matrix.toarray(), system.right_hand_side),
            rtol=1.0e-12, atol=1.0e-13,
        )
        self.assertTrue(result.converged)

    @unittest.skipUnless(
        importlib.util.find_spec("taichi"), "Taichi is not installed")
    def test_taichi_solver_handles_sparse_triplet_array_larger_than_one_block(self):
        size = 64
        matrix = csr_matrix(
            np.diag(np.full(size, 4.0))
            + np.diag(np.full(size - 1, -1.0), 1)
            + np.diag(np.full(size - 1, -1.0), -1))
        system = AlgebraicSystem(matrix, np.linspace(1.0, 2.0, size))

        result = TaichiLinearSystemSolver(equilibrate=True).solve(system)

        np.testing.assert_allclose(
            result.solution,
            np.linalg.solve(matrix.toarray(), system.right_hand_side),
            rtol=1.0e-11, atol=1.0e-12,
        )
        self.assertTrue(result.converged)

    def test_taichi_solver_validates_factorization_options(self):
        with self.assertRaisesRegex(ValueError, "solver_type"):
            TaichiLinearSystemSolver(solver_type="QR")
        with self.assertRaisesRegex(ValueError, "ordering"):
            TaichiLinearSystemSolver(ordering="NATURAL")

    @unittest.skipUnless(
        importlib.util.find_spec("taichi"), "Taichi is not installed")
    def test_taichi_solver_reports_singular_system(self):
        system = AlgebraicSystem(csr_matrix((2, 2)), np.ones(2))

        with self.assertRaisesRegex(np.linalg.LinAlgError, "factorization"):
            TaichiLinearSystemSolver().solve(system)

    def test_krylov_solver_matches_dense_solution(self):
        system = AlgebraicSystem(
            csr_matrix([[4.0, 1.0], [1.0, 3.0]]),
            np.array([1.0, 2.0]),
        )

        result = KrylovLinearSystemSolver().solve(system)

        np.testing.assert_allclose(
            result.solution,
            np.linalg.solve(system.matrix.toarray(), system.right_hand_side),
            rtol=1.0e-9, atol=1.0e-11,
        )
        self.assertTrue(result.converged)

    def test_unconstrained_sparse_system(self):
        system = LinearSystem(
            csr_matrix([[4.0, 1.0], [1.0, 3.0]]),
            np.array([1.0, 2.0]),
        )

        prepared = AlgebraicSystem(
            system.stiffness, system.external_force)
        result = LinearSystemSolver().solve(prepared)

        np.testing.assert_allclose(
            result.solution,
            np.linalg.solve(system.stiffness.toarray(), [1.0, 2.0]))
        self.assertTrue(result.converged)
        self.assertLess(result.relative_residual, 1.0e-14)

    def test_nonsymmetric_sparse_system(self):
        system = AlgebraicSystem(
            csr_matrix([[3.0, 2.0], [-1.0, 4.0]]),
            np.array([7.0, 5.0]),
        )

        result = LinearSystemSolver().solve(system)

        np.testing.assert_allclose(
            result.solution,
            np.linalg.solve(system.matrix.toarray(), system.right_hand_side),
        )
        self.assertTrue(result.converged)

    def test_algebraic_system_rejects_nonfinite_data(self):
        with self.assertRaisesRegex(ValueError, "matrix entries must be finite"):
            AlgebraicSystem(csr_matrix([[np.inf]]), np.ones(1))
        with self.assertRaisesRegex(ValueError, "right_hand_side must be finite"):
            AlgebraicSystem(csr_matrix([[1.0]]), np.array([np.nan]))

    def test_solver_requires_algebraic_system(self):
        with self.assertRaisesRegex(TypeError, "AlgebraicSystem"):
            LinearSystemSolver().solve(object())

    def test_fixed_dof_elimination_with_nonzero_value(self):
        system = LinearSystem(
            csr_matrix([[2.0, -1.0], [-1.0, 2.0]]),
            np.array([0.0, 3.0]),
        )
        fixed = FixedDofConstraints(np.array([0]), np.array([2.0]))

        _, _, result = solve_physical(system, fixed=fixed)

        np.testing.assert_allclose(result.coefficients, [2.0, 2.5])
        self.assertTrue(result.converged)

    def test_fully_prescribed_system_needs_no_sparse_solve(self):
        system = LinearSystem(csr_matrix(np.eye(2)), np.array([7.0, 8.0]))
        fixed = FixedDofConstraints(np.array([0, 1]), np.array([2.0, 3.0]))

        prepared, algebraic, result = solve_physical(system, fixed=fixed)

        np.testing.assert_allclose(result.coefficients, [2.0, 3.0])
        self.assertEqual(prepared.system.matrix.shape, (0, 0))
        self.assertEqual(algebraic.solution.size, 0)
        self.assertTrue(result.converged)

    def test_multiplier_constraint(self):
        system = LinearSystem(csr_matrix(np.eye(2)), np.array([2.0, 0.0]))
        constraint = LinearConstraints(
            csr_matrix([[1.0, 1.0]]), np.array([1.0]))

        _, _, result = solve_physical(system, constraints=constraint)

        np.testing.assert_allclose(result.coefficients, [1.5, -0.5])
        np.testing.assert_allclose(result.multipliers, [0.5])
        np.testing.assert_allclose(result.constraint_residual, 0.0, atol=1.0e-15)
        self.assertTrue(result.converged)

    def test_penalty_constraint(self):
        system = LinearSystem(csr_matrix(np.eye(2)), np.array([2.0, 0.0]))
        penalty = PenaltyConstraints(
            csr_matrix([[1.0, 1.0]]), np.array([1.0]), 1.0e6)

        _, _, result = solve_physical(
            system, penalty_constraints=penalty)

        self.assertTrue(result.converged)
        self.assertLess(abs(result.constraint_residual[0]), 1.0e-5)
        np.testing.assert_allclose(
            result.equilibrium_residual, 0.0, atol=2.0e-10)

    def test_rkpm_constraints_are_built_from_typed_data(self):
        model = ComputationalModel(
            nodes=np.array([[0.0, 0.0], [1.0, 0.0]]),
            node_sets={"left": np.array([0])},
            boundary_conditions=(
                DirichletCondition("left", (0,), 3.0),
            ),
        )
        approximation = RkpmApproximationData.from_arrays(
            evaluation_points=model.nodes,
            supports=(np.array([0, 1]), np.array([0, 1])),
            values=(np.array([0.75, 0.25]), np.array([0.25, 0.75])),
            gradients=(np.zeros((2, 2)), np.zeros((2, 2))),
            hessians=(np.zeros((2, 2, 2)), np.zeros((2, 2, 2))),
        )

        constraints = build_rkpm_dirichlet_constraints(
            model, approximation, field_dimension=2)

        np.testing.assert_allclose(
            constraints.matrix.toarray(), [[0.75, 0.0, 0.25, 0.0]])
        np.testing.assert_allclose(constraints.values, [3.0])

    def test_fixed_dofs_and_exact_constraints(self):
        system = LinearSystem(csr_matrix(np.eye(2)), np.zeros(2))
        fixed = FixedDofConstraints(np.array([0]), np.array([2.0]))
        constraints = LinearConstraints(
            csr_matrix([[1.0, 1.0]]), np.array([5.0]))

        _, _, result = solve_physical(
            system, fixed=fixed, constraints=constraints)

        np.testing.assert_allclose(result.coefficients, [2.0, 3.0])
        np.testing.assert_allclose(result.constraint_residual, 0.0)

    def test_fixed_dofs_and_penalty_constraints(self):
        system = LinearSystem(csr_matrix(np.eye(2)), np.zeros(2))
        fixed = FixedDofConstraints(np.array([0]), np.array([2.0]))
        penalty = PenaltyConstraints(
            csr_matrix([[1.0, 1.0]]), np.array([5.0]), 1.0e8)

        _, _, result = solve_physical(
            system, fixed=fixed, penalty_constraints=penalty)

        self.assertAlmostEqual(result.coefficients[0], 2.0)
        self.assertLess(abs(result.constraint_residual[0]), 1.0e-7)

    def test_inactive_constraint_satisfied_by_fixed_dof_is_removed(self):
        system = LinearSystem(csr_matrix(np.eye(1)), np.zeros(1))
        fixed = FixedDofConstraints(np.array([0]), np.array([2.0]))
        constraints = LinearConstraints(csr_matrix([[1.0]]), np.array([2.0]))

        prepared, _, result = solve_physical(
            system, fixed=fixed, constraints=constraints)

        self.assertEqual(prepared.system.matrix.shape, (0, 0))
        np.testing.assert_allclose(result.constraint_residual, 0.0)

    def test_fixed_dof_conflicting_with_constraint_is_rejected(self):
        system = LinearSystem(csr_matrix(np.eye(1)), np.zeros(1))
        fixed = FixedDofConstraints(np.array([0]), np.array([2.0]))
        constraints = LinearConstraints(csr_matrix([[1.0]]), np.array([3.0]))

        with self.assertRaisesRegex(ValueError, "conflict"):
            prepare_linear_system(
                system, fixed=fixed, constraints=constraints)

    def test_singular_system_is_reported(self):
        system = AlgebraicSystem(csr_matrix((2, 2)), np.ones(2))
        with self.assertRaisesRegex(np.linalg.LinAlgError, "singular"):
            LinearSystemSolver().solve(system)


if __name__ == "__main__":
    unittest.main()
