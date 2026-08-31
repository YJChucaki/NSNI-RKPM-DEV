"""Small deterministic verification for the NSRKPMDEV formulation."""

import unittest

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
import nsni_pd_libs as ns


def make_problem(order=1, kernel_geometry='radial',
                 stabilization_scale=1.0, pressure_projection_scale=1.0):
    dx = 0.5
    extent = 1.0
    ghost = order+1
    outer = extent+ghost*dx
    polygons = np.array([
        [(-outer, -outer), (-extent, -outer), (-extent, outer), (-outer, outer), (-outer, -outer)],
        [(extent, -outer), (outer, -outer), (outer, outer), (extent, outer), (extent, -outer)],
        [(-outer, -outer), (outer, -outer), (outer, -extent), (-outer, -extent), (-outer, -outer)],
        [(-outer, extent), (outer, extent), (outer, outer), (-outer, outer), (-outer, extent)],
    ])
    coordinates = np.tile(np.array([0, 1]), (4, 1))
    return ns.NSRKPMDEV_PPS(
        square_length_x_negative=extent,
        square_length_x_positive=extent,
        square_length_y_negative=extent,
        square_length_y_positive=extent,
        base_grid_spacing_x=dx,
        base_grid_spacing_y=dx,
        Num_refinement=0,
        horizon=(2.01 if order == 1 else 2.51)*dx,
        Num_fictitious_layers_in_x_negative=ghost,
        Num_fictitious_layers_in_x_positive=ghost,
        Num_fictitious_layers_in_y_negative=ghost,
        Num_fictitious_layers_in_y_positive=ghost,
        Grid_perturbation_scale=0.0,
        Young_modulus=1e5,
        Poisson_ratio=0.3,
        Exact_problem_info=('sinusoidal', np.array([1.0])),
        Influence_function='B-spline',
        Max_possible_neighbors=100,
        List_of_vertices_for_bc=polygons,
        List_of_coordinates_for_bc=coordinates,
        Convergence_criterion=1e-8,
        Max_solver_iterations=1,
        order_of_accuracy=order,
        Steps_btw_jacobian_eval=1,
        Use_linearized_model=True,
        Stabilization_scale=stabilization_scale,
        Kernel_geometry=kernel_geometry,
        Pressure_projection_scale=pressure_projection_scale,
    )


class TestNSRKPMDEV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = make_problem()
        cls.problem.setup_problem()

    def test_rkpm_reproduction(self):
        diagnostics = self.problem.shape_function_diagnostics()
        self.assertLess(diagnostics['partition_error'], 1e-11)
        self.assertLess(diagnostics['linear_reproduction_error'], 1e-11)
        self.assertLess(diagnostics['gradient_reproduction_error'], 1e-9)

    def test_stiffness_is_symmetric(self):
        difference = self.problem.stiffness-self.problem.stiffness.T
        error = 0.0 if difference.nnz == 0 else np.max(np.abs(difference.data))
        self.assertLess(error, 1e-8)

    def test_pressure_projection_stabilization(self):
        stiffness = self.problem.pressure_projection_stiffness
        self.assertGreater(stiffness.nnz, 0)
        difference = stiffness-stiffness.T
        symmetry_error = (
            0.0 if difference.nnz == 0
            else np.max(np.abs(difference.data)))
        self.assertLess(symmetry_error, 1e-8)

        rng = np.random.default_rng(20260831)
        coefficients = rng.standard_normal(2*self.problem.num_nodes)
        energy_twice = coefficients @ (stiffness @ coefficients)
        self.assertGreaterEqual(energy_twice, -1e-8)

        # Any affine displacement has constant volumetric strain.  Partition
        # of unity therefore makes its pressure fluctuation exactly zero.
        affine_gradient = np.array([[0.2, -0.1], [0.3, 0.4]])
        affine_displacement = (
            self.problem.nodes @ affine_gradient.T
            + np.array([0.7, -0.2]))
        pressure_fluctuation = (
            self.problem.pressure_projection_operator
            @ affine_displacement.ravel())
        pressure_scale = (
            self.problem.bulk_modulus
            * max(1.0, abs(np.trace(affine_gradient))))
        self.assertLess(
            np.linalg.norm(pressure_fluctuation, ord=np.inf),
            1e-10*pressure_scale)

        expected_tau = np.zeros(self.problem.num_nodes)
        indices = self.problem.integration_node_ind
        expected_tau[indices] = (
            self.problem.pressure_projection_scale
            * self.problem.integration_volume[indices]
            / self.problem.bulk_modulus)
        np.testing.assert_allclose(
            self.problem.pressure_projection_tau, expected_tau,
            rtol=1e-14, atol=0.0)

    def test_pressure_projection_scale_controls_only_new_term(self):
        without_projection = make_problem(pressure_projection_scale=0.0)
        without_projection.setup_problem()
        difference = self.problem.stiffness-without_projection.stiffness
        error = difference-self.problem.pressure_projection_stiffness
        max_error = 0.0 if error.nnz == 0 else np.max(np.abs(error.data))
        reference = np.max(np.abs(
            self.problem.pressure_projection_stiffness.data))
        self.assertLess(max_error, 1e-11*reference)
        self.assertEqual(without_projection.pressure_projection_stiffness.nnz, 0)

    def test_quadratic_basis_and_hessian(self):
        problem = make_problem(order=2)
        problem.setup_problem()
        center = np.argmin(np.sum(problem.nodes*problem.nodes, axis=1))
        support = problem.rkpm_supports[center]
        x_coordinate_squared = problem.nodes[support, 0]**2
        value = problem.rkpm_shape[center] @ x_coordinate_squared
        gradient = x_coordinate_squared @ problem.rkpm_gradient[center]
        hessian = np.einsum('i,ijk->jk', x_coordinate_squared, problem.rkpm_hessian[center])
        self.assertAlmostEqual(value, 0.0, places=11)
        np.testing.assert_allclose(gradient, np.zeros(2), atol=1e-9)
        np.testing.assert_allclose(hessian, np.array([[2.0, 0.0], [0.0, 0.0]]), atol=1e-8)

    def test_tensor_product_square_support_and_reproduction(self):
        problem = make_problem(kernel_geometry='tensor-product')
        problem.setup_problem()
        diagnostics = problem.shape_function_diagnostics()
        self.assertLess(diagnostics['partition_error'], 1e-11)
        self.assertLess(diagnostics['linear_reproduction_error'], 1e-11)
        self.assertLess(diagnostics['gradient_reproduction_error'], 1e-9)
        self.assertLess(diagnostics['constant_hessian_reproduction_error'], 1e-8)
        a = problem.horizon
        relative = np.array([[0.99*a, 0.99*a], [1.01*a, 0.0]])
        weight = problem._kernel_with_derivatives(relative)[0]
        self.assertGreater(weight[0], 0.0)
        self.assertEqual(weight[1], 0.0)

    def test_linear_solve(self):
        self.problem.solve()
        self.assertTrue(np.isfinite(self.problem.disp_eval).all())
        self.assertLess(self.problem.relative_residual_norm, 1e-10)
        self.assertTrue(np.isfinite(self.problem.eval_L2_error_disp()))


if __name__ == '__main__':
    unittest.main(verbosity=2)
