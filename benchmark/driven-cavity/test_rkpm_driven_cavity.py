"""Regression tests for the three near-incompressible driven-cavity programs."""

import unittest

import numpy as np

from rkpm_driven_cavity_common import boundary_errors, build_problem


class TestRKPMDrivenCavity(unittest.TestCase):
    def test_all_three_solvers_apply_the_cavity_boundary_conditions(self):
        lid_displacement = 0.05
        for solver_name in ("NIRKPM", "NSRKPM", "NSRKPMDEV"):
            with self.subTest(solver=solver_name):
                problem = build_problem(
                    solver_name,
                    refinement=0,
                    base_spacing=0.5,
                    poisson_ratio=0.4999,
                    lid_displacement=lid_displacement,
                )
                problem.setup_problem()
                self.assertTrue(np.allclose(problem.body_force, 0.0))
                problem.solve()
                top_error, fixed_error = boundary_errors(
                    problem, extent=1.0,
                    lid_displacement=lid_displacement)
                self.assertTrue(np.isfinite(problem.disp_eval).all())
                self.assertLess(top_error, 1.0e-8)
                self.assertLess(fixed_error, 1.0e-8)
                self.assertLess(problem.relative_residual_norm, 1.0e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

