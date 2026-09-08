"""Focused checks for the Chen et al. DNI Poisson reproduction."""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from chen_2013_dni_poisson import (
    ScalarDNIRKPM, adjacent_rates, exact_gradient, exact_solution,
    midpoint_nodal_areas, nested_perturbed_grid, source, source_gradient,
    source_hessian)
from analyze_stiffness_operator_accuracy import (
    assemble_gauss_reference, relative_difference)


class TestChenDNI(unittest.TestCase):
    def test_adjacent_rates_support_non_doubling_grids(self):
        h = np.array([0.05, 1.0/30.0])
        np.testing.assert_allclose(
            adjacent_rates(h**2, h)[1], 2.0, atol=1.0e-15)

    def test_manufactured_solution_and_source(self):
        points = np.array([
            [0.5, 0.25],
            [-0.25, -0.125],
            [1.0, 0.37],
        ])
        x, y = points[:, 0], points[:, 1]
        expected = np.sin(np.pi*x)*np.sin(np.pi*y)/(2.0*np.pi**2)
        expected_gradient = np.column_stack((
            np.cos(np.pi*x)*np.sin(np.pi*y)/(2.0*np.pi),
            np.sin(np.pi*x)*np.cos(np.pi*y)/(2.0*np.pi),
        ))
        expected_source = np.sin(np.pi*x)*np.sin(np.pi*y)
        np.testing.assert_allclose(exact_solution(points), expected)
        np.testing.assert_allclose(source(points), expected_source)
        np.testing.assert_allclose(
            source_gradient(points),
            np.pi*np.column_stack((
                np.cos(np.pi*x)*np.sin(np.pi*y),
                np.sin(np.pi*x)*np.cos(np.pi*y),
            )))
        expected_source_hessian = np.empty((points.shape[0], 2, 2))
        expected_source_hessian[:, 0, 0] = -np.pi**2*expected_source
        expected_source_hessian[:, 1, 1] = -np.pi**2*expected_source
        expected_source_hessian[:, 0, 1] = (
            np.pi**2*np.cos(np.pi*x)*np.cos(np.pi*y))
        expected_source_hessian[:, 1, 0] = expected_source_hessian[:, 0, 1]
        np.testing.assert_allclose(
            source_hessian(points), expected_source_hessian)
        np.testing.assert_allclose(exact_gradient(points), expected_gradient)
        self.assertAlmostEqual(float(exact_solution(points[-1:])[0]), 0.0)

    def test_midpoint_areas(self):
        coordinates = np.linspace(-1.0, 1.0, 6)
        x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
        nodes = np.column_stack((x.ravel(), y.ravel()))
        areas = midpoint_nodal_areas(nodes, 0.4)
        self.assertAlmostEqual(float(np.sum(areas)), 4.0, places=14)
        self.assertEqual(np.count_nonzero(np.isclose(areas, 0.04)), 4)
        self.assertEqual(np.count_nonzero(np.isclose(areas, 0.08)), 16)
        self.assertEqual(np.count_nonzero(np.isclose(areas, 0.16)), 16)

    def test_nested_nonuniform_grid_and_voronoi_areas(self):
        coarse = nested_perturbed_grid(6, beta=0.2, seed=7)
        refined = nested_perturbed_grid(11, beta=0.2, seed=7)
        np.testing.assert_allclose(refined[:, ::2, ::2], coarse)
        coordinates = np.linspace(-1.0, 1.0, 6)
        uniform_x, uniform_y = np.meshgrid(
            coordinates, coordinates, indexing="ij")
        self.assertGreater(
            np.max(np.abs(coarse[0, 1:-1, 1:-1]
                          - uniform_x[1:-1, 1:-1])), 0.0)
        np.testing.assert_allclose(coarse[0, 0, :], -1.0)
        np.testing.assert_allclose(coarse[1, :, -1], 1.0)
        problem = ScalarDNIRKPM(
            6, method="NIRKPM", mesh_type="nonuniform",
            perturbation_beta=0.2, random_seed=7)
        problem.setup()
        self.assertAlmostEqual(float(np.sum(problem.areas)), 4.0, places=12)
        self.assertGreater(problem.characteristic_h, problem.h)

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

    def test_direct_eliminates_boundary_coefficients(self):
        problem = ScalarDNIRKPM(6, method="NIRKPM")
        problem.setup()
        problem.solve("direct")
        self.assertEqual(problem.boundary_enforcement, "direct")
        self.assertIsNone(problem.penalty_parameter)
        prescribed = exact_solution(problem.nodes[problem.boundary_mask])
        np.testing.assert_allclose(
            problem.coefficients[problem.boundary_mask], prescribed,
            atol=0.0, rtol=0.0)
        self.assertLess(problem.relative_residual, 1.0e-10)

    def test_lagrange_uses_independent_linear_solver(self):
        problem = ScalarDNIRKPM(6, method="NIRKPM")
        problem.setup()

        problem.solve("lagrange")

        self.assertTrue(problem.linear_solve_result.converged)
        self.assertEqual(problem.boundary_enforcement, "lagrange")
        self.assertLess(problem.boundary_reconstruction_error, 1.0e-12)
        self.assertLess(problem.relative_residual, 1.0e-10)

    def test_penalty_uses_independent_linear_solver(self):
        problem = ScalarDNIRKPM(6, method="NIRKPM")
        problem.setup()

        problem.solve("penalty", penalty_parameter=1.0e8)

        self.assertTrue(problem.linear_solve_result.converged)
        self.assertEqual(problem.boundary_enforcement, "penalty")
        self.assertLess(problem.boundary_reconstruction_error, 1.0e-6)
        self.assertLess(problem.relative_residual, 1.0e-8)

    def test_gauss_load_is_selected_and_independent_of_method(self):
        direct = ScalarDNIRKPM(
            6, method="NIRKPM", load_integration="gauss",
            load_gauss_order=6)
        direct.setup()
        stabilized = ScalarDNIRKPM(
            6, method="NITI-SO", load_integration="gauss",
            load_gauss_order=6)
        stabilized.setup()
        np.testing.assert_allclose(
            direct.force, stabilized.force, rtol=0.0, atol=0.0)
        self.assertGreater(
            np.linalg.norm(direct.force-direct.nodal_force), 0.0)

    def test_method_specific_taylor_load_only_changes_niti_so(self):
        direct = ScalarDNIRKPM(
            6, method="NIRKPM", load_integration="niti-so-taylor")
        direct.setup()
        np.testing.assert_allclose(
            direct.force, direct.nodal_force, rtol=0.0, atol=0.0)
        niti_so = ScalarDNIRKPM(
            6, method="NITI-SO", load_integration="niti-so-taylor")
        niti_so.setup()
        self.assertGreater(
            np.linalg.norm(niti_so.force-niti_so.nodal_force), 0.0)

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

        niti = ScalarDNIRKPM(6, method="NITI")
        niti.setup()
        np.testing.assert_allclose(
            niti.stiffness.toarray(),
            (problem.base_stiffness
             + problem.first_order_taylor_stiffness).toarray(),
            rtol=0.0, atol=1.0e-15)
        np.testing.assert_allclose(
            problem.stabilization_stiffness.toarray(),
            (problem.first_order_taylor_stiffness
             + problem.second_order_taylor_stiffness).toarray(),
            rtol=0.0, atol=1.0e-15)

        niti_so = ScalarDNIRKPM(6, method="NITI-SO")
        niti_so.setup()
        np.testing.assert_allclose(
            niti_so.stiffness.toarray(),
            (problem.base_stiffness
             + problem.first_order_taylor_stiffness
             + problem.complete_second_order_taylor_stiffness).toarray(),
            rtol=0.0, atol=2.0e-14)
        self.assertGreater(
            np.linalg.norm(
                problem.complete_second_order_taylor_stiffness.toarray()),
            0.0)

    def test_gauss_reference_is_symmetric_and_quadrature_converges(self):
        problem = ScalarDNIRKPM(6, method="NSRKPM")
        problem.setup()
        reference_4 = assemble_gauss_reference(problem, 4)
        reference_6 = assemble_gauss_reference(problem, 6)
        np.testing.assert_allclose(reference_6, reference_6.T, atol=1.0e-14)
        self.assertLess(relative_difference(reference_4, reference_6), 1.0e-3)

    def test_niti_so_reduces_to_centered_square_formula(self):
        problem = ScalarDNIRKPM(11, method="NITI-SO")
        problem.setup()
        node = int(np.argmin(np.linalg.norm(problem.nodes, axis=1)))
        self.assertLess(np.linalg.norm(problem.nodes[node]), 1.0e-14)
        np.testing.assert_allclose(problem.first_moments[node], 0.0, atol=1e-15)
        np.testing.assert_allclose(
            problem.second_moments[node],
            (problem.h**2/12.0)*np.eye(2), atol=1e-15)
        gradient = problem.rk.rkpm_gradient[node]
        hessian = problem.rk.rkpm_hessian[node]
        third = problem.rk.rkpm_third_derivative[node]
        image_formula = np.zeros((gradient.shape[0], gradient.shape[0]))
        for direction in range(2):
            b_a = hessian[:, :, direction]
            b_aa = third[:, :, direction, direction]
            image_formula += (problem.h**4/24.0)*(
                b_aa @ gradient.T + 2.0*b_a @ b_a.T
                + gradient @ b_aa.T)
        general_formula = np.zeros_like(image_formula)
        for a in range(2):
            for b in range(2):
                general_formula += 0.5*problem.h**2*problem.second_moments[
                    node, a, b]*(
                        third[:, :, a, b] @ gradient.T
                        + hessian[:, :, a] @ hessian[:, :, b].T
                        + hessian[:, :, b] @ hessian[:, :, a].T
                        + gradient @ third[:, :, a, b].T)
        np.testing.assert_allclose(
            general_formula, image_formula, rtol=2e-14, atol=2e-14)


if __name__ == "__main__":
    unittest.main()
