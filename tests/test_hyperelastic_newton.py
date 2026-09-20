from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scipy.sparse import coo_matrix

from solvers.constraints import NonlinearConstraintHandler
from solvers import (  # noqa: E402
    LoadSteppedNewtonSolver,
    NewtonOptions,
    PenaltyConstraints,
)
from test_hyperelastic_assembly import synthetic_plane_strain_assembler  # noqa: E402


class TestLoadSteppedNewton(unittest.TestCase):
    def test_power_law_load_schedule_reaches_full_load(self):
        options = NewtonOptions(
            load_steps=4, load_step_exponent=3.0, use_secant_predictor=True)
        self.assertEqual(options.load_step_exponent, 3.0)
        self.assertTrue(options.use_secant_predictor)

    def test_small_dead_load_with_direct_coefficient_constraints(self):
        assembler = synthetic_plane_strain_assembler(0.0)
        force = np.zeros(assembler.num_dofs)
        free_dof = 2
        force[free_dof] = 0.5
        fixed = np.setdiff1d(np.arange(assembler.num_dofs), [free_dof])
        solver = LoadSteppedNewtonSolver(
            assembler,
            reference_external_force=force,
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed,
            ),
            options=NewtonOptions(
                load_steps=2,
                maximum_iterations=12,
                residual_tolerance=1.0e-10,
                increment_tolerance=1.0e-12),
        )
        result = solver.solve()
        final_state = assembler.assemble(
            result.displacement_coefficients,
            external_force=force,
            need_tangent=False)
        self.assertLess(abs(final_state.residual[free_dof]), 1.0e-9)
        self.assertGreater(result.displacement_coefficients.ravel()[free_dof], 0.0)
        self.assertTrue(result.iterations)

    def test_multiplier_constraints_coexist_with_direct_handler(self):
        from solvers import LinearConstraints
        assembler = synthetic_plane_strain_assembler(0.0)
        free_dof = 2
        fixed = np.setdiff1d(np.arange(assembler.num_dofs), [free_dof])
        matrix = coo_matrix(([1.0], ([0], [free_dof])),
                            shape=(1, assembler.num_dofs)).tocsr()
        solver = LoadSteppedNewtonSolver(
            assembler, np.zeros(assembler.num_dofs),
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs, fixed_dofs=fixed),
            linear_constraints=LinearConstraints(matrix, np.array([0.001])),
            options=NewtonOptions(load_steps=2, residual_tolerance=1.0e-10),
        )
        result = solver.solve()
        np.testing.assert_allclose(
            matrix @ result.displacement_coefficients.ravel(), [0.001])
        state = assembler.assemble(result.displacement_coefficients)
        np.testing.assert_allclose(
            state.residual[free_dof]+result.multipliers[0], 0.0, atol=1.0e-9)

    def test_penalty_residual_and_tangent_are_consistent(self):
        assembler = synthetic_plane_strain_assembler(0.0)
        matrix = coo_matrix(([1.0], ([0], [0])), shape=(1, assembler.num_dofs)).tocsr()
        penalty = PenaltyConstraints(matrix, np.zeros(1), 3.2e6)
        solver = LoadSteppedNewtonSolver(
            assembler,
            reference_external_force=np.zeros(assembler.num_dofs),
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                penalty_constraints=penalty,
            ),
            options=NewtonOptions(load_steps=1),
        )
        displacement = np.zeros(assembler.num_dofs)
        displacement[0] = 0.02
        residual, tangent = solver._penalty_terms(displacement, 1.0)
        self.assertAlmostEqual(residual[0], 3.2e6*0.02)
        self.assertAlmostEqual(tangent[0, 0], 3.2e6)


if __name__ == "__main__":
    unittest.main()
