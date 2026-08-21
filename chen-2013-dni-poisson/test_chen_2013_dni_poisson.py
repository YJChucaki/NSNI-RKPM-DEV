"""Focused checks for the Chen et al. DNI Poisson reproduction."""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from chen_2013_dni_poisson import ScalarDNIRKPM, midpoint_nodal_areas
from analyze_stiffness_operator_accuracy import (
    assemble_gauss_reference, relative_difference)


class TestChenDNI(unittest.TestCase):
    def test_midpoint_areas(self):
        coordinates = np.linspace(-1.0, 1.0, 6)
        x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
        nodes = np.column_stack((x.ravel(), y.ravel()))
        areas = midpoint_nodal_areas(nodes, 0.4)
        self.assertAlmostEqual(float(np.sum(areas)), 4.0, places=14)
        self.assertEqual(np.count_nonzero(np.isclose(areas, 0.04)), 4)
        self.assertEqual(np.count_nonzero(np.isclose(areas, 0.08)), 16)
        self.assertEqual(np.count_nonzero(np.isclose(areas, 0.16)), 16)

    def test_shape_gradient_matches_existing_implementation(self):
        problem = ScalarDNIRKPM(6, kernel="existing-radial")
        problem.setup()
        point = np.array([0.13, -0.27])
        support, shape, gradient, _ = problem.shape_gradient_at(point)
        existing = problem.rk._rkpm_shape_at(point, support)
        np.testing.assert_allclose(shape, existing[0], rtol=2e-13, atol=2e-13)
        np.testing.assert_allclose(
            gradient, existing[1], rtol=2e-12, atol=2e-12)
        self.assertLess(abs(np.sum(shape)-1.0), 1e-12)
        np.testing.assert_allclose(
            problem.nodes[support].T @ gradient, np.eye(2),
            rtol=2e-11, atol=2e-11)
        np.testing.assert_allclose(problem.rk.vol, problem.h**2)
        self.assertFalse(np.allclose(problem.areas, problem.rk.vol))

    def test_tensor_product_kernel_has_square_support(self):
        problem = ScalarDNIRKPM(6, kernel="paper-tensor-product")
        problem.setup()
        a = problem.support_factor*problem.h
        center = np.array([0.0, 0.0])
        relative = np.array([
            [0.99*a, 0.99*a],
            [1.01*a, 0.0],
            [0.0, 1.01*a],
        ])
        weights = problem.rk._kernel_with_derivatives(relative)[0]
        self.assertGreater(weights[0], 0.0)
        self.assertEqual(weights[1], 0.0)
        self.assertEqual(weights[2], 0.0)
        support, shape, gradient, _ = problem.shape_gradient_at(center)
        self.assertLess(abs(np.sum(shape)-1.0), 1e-12)
        np.testing.assert_allclose(
            problem.nodes[support].T @ gradient, np.eye(2),
            rtol=2e-11, atol=2e-11)

    def test_default_penalty_enforces_reconstructed_boundary(self):
        problem = ScalarDNIRKPM(6, method="NIRKPM")
        problem.setup()
        problem.solve()
        self.assertEqual(problem.boundary_enforcement, "penalty")
        self.assertEqual(problem.penalty_parameter, 1.0e4)
        self.assertLess(problem.boundary_reconstruction_error, 1.0e-5)
        self.assertLess(problem.relative_residual, 1.0e-10)

    def test_raw_stiffness_components_use_one_rk_approximation(self):
        problem = ScalarDNIRKPM(6, method="NSRKPM")
        problem.setup()
        difference = (
            problem.stiffness-problem.base_stiffness
            - problem.stabilization_stiffness)
        self.assertLess(np.linalg.norm(difference.toarray()), 1.0e-14)

        direct = ScalarDNIRKPM(6, method="NIRKPM")
        direct.setup()
        np.testing.assert_allclose(
            direct.stiffness.toarray(), problem.base_stiffness.toarray(),
            rtol=0.0, atol=0.0)

    def test_gauss_reference_is_symmetric_and_quadrature_converges(self):
        problem = ScalarDNIRKPM(6, method="NSRKPM")
        problem.setup()
        reference_4 = assemble_gauss_reference(problem, 4)
        reference_6 = assemble_gauss_reference(problem, 6)
        np.testing.assert_allclose(reference_6, reference_6.T, atol=1.0e-14)
        self.assertLess(relative_difference(reference_4, reference_6), 1.0e-3)


if __name__ == "__main__":
    unittest.main()
