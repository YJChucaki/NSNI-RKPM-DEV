"""Regression checks for legacy 2-D manufactured solutions."""

from types import SimpleNamespace
import unittest

import numpy as np

from verification.legacy_2d import apply_manufactured_solution


def _problem(name, coefficients):
    points = np.array([[-0.4, 0.3], [0.2, -0.5], [0.7, 0.4]])
    return SimpleNamespace(
        exact_problem_info=(name, coefficients), ref_pos=points,
        num_nodes=points.shape[0], nDim=2, bulk_modulus=100.0,
        shear_modulus=40.0, dx=0.1, dy=0.1, LyP=1.0, LxP=1.0,
        young_modulus=100.0, poisson_ratio=0.25)


class TestLegacyManufacturedSolutions(unittest.TestCase):
    def test_exponential_exact_fields(self):
        problem = _problem("exponential", np.array([0.2, -0.1]))
        apply_manufactured_solution(problem)
        scale = np.exp(problem.ref_pos[:, 0]+problem.ref_pos[:, 1])
        np.testing.assert_allclose(problem.disp_ex, np.column_stack((0.2*scale, -0.1*scale)))
        self.assertEqual(problem.stress_ex.shape, (3, 2, 2))
        self.assertEqual(problem.body_force.shape, (3, 2))

    def test_quadratic_exact_fields_have_affine_body_force(self):
        linear = np.array([[0.1, -0.2], [0.3, 0.4]])
        quadratic = np.array([[[0.2, 0.1], [0.1, -0.3]], [[-0.2, 0.4], [0.4, 0.1]]])
        problem = _problem("quadratic", (linear, quadratic))
        apply_manufactured_solution(problem)
        expected = np.einsum("ij,pj->pi", linear, problem.ref_pos)+np.einsum(
            "ijk,pj,pk->pi", quadratic, problem.ref_pos, problem.ref_pos)
        np.testing.assert_allclose(problem.disp_ex, expected)
        np.testing.assert_allclose(problem.body_force, np.broadcast_to(problem.body_force[0], (3, 2)))

    def test_sinusoidal_exact_fields(self):
        problem = _problem("sinusoidal", np.array([0.3]))
        apply_manufactured_solution(problem)
        x, y = problem.ref_pos[:, 0], problem.ref_pos[:, 1]
        np.testing.assert_allclose(problem.disp_ex[:, 0], 0.3*np.sin(np.pi*x/2)*np.cos(np.pi*y/2))
        np.testing.assert_allclose(problem.disp_ex[:, 1], 0.3*np.cos(np.pi*x/2)*np.sin(np.pi*y/2))
        self.assertTrue(np.all(np.isfinite(problem.body_force)))

    def test_sin_exp_exact_fields(self):
        coefficients = np.array([0.2, -0.15, -0.15, 0.1])
        problem = _problem("sin-exp", coefficients)
        apply_manufactured_solution(problem)
        x, y = problem.ref_pos[:, 0], problem.ref_pos[:, 1]
        expected_x = coefficients[0]*np.sin(np.pi*x/2)*np.cos(np.pi*y/2)+coefficients[1]*np.exp(x+y)
        expected_y = coefficients[2]*np.cos(np.pi*x/2)*np.sin(np.pi*y/2)+coefficients[3]*np.exp(x+y)
        np.testing.assert_allclose(problem.disp_ex, np.column_stack((expected_x, expected_y)))
        self.assertTrue(np.all(np.isfinite(problem.stress_ex)))
        self.assertTrue(np.all(np.isfinite(problem.body_force)))
