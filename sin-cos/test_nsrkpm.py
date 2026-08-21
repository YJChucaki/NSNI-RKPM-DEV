"""Small deterministic verification for the fully stabilized NSRKPM formulation."""

import unittest

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nsni_pd_libs as ns
from nsrkpm_run_sin_cos import build_problem


def make_problem(order=1):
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
    return ns.NSRKPM(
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
        Stabilization_scale=1.0,
    )


class TestNSRKPM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = make_problem()
        cls.problem.setup_problem()

    def test_rkpm_reproduction(self):
        diagnostics = self.problem.shape_function_diagnostics()
        self.assertLess(diagnostics['partition_error'], 1e-11)
        self.assertLess(diagnostics['linear_reproduction_error'], 1e-11)
        self.assertLess(diagnostics['gradient_reproduction_error'], 1e-9)
        self.assertLess(diagnostics['implicit_gradient_reproduction_error'], 1e-9)
        self.assertLess(diagnostics['implicit_constant_gradient_error'], 1e-11)
        self.assertLess(diagnostics['constant_hessian_reproduction_error'], 1e-9)
        self.assertLess(diagnostics['linear_hessian_reproduction_error'], 1e-9)
        self.assertLess(diagnostics['hessian_symmetry_error'], 1e-11)

    def test_stiffness_is_symmetric(self):
        difference = self.problem.stiffness-self.problem.stiffness.T
        error = 0.0 if difference.nnz == 0 else np.max(np.abs(difference.data))
        self.assertLess(error, 1e-8)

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

    def test_linear_solve(self):
        self.problem.solve()
        self.assertTrue(np.isfinite(self.problem.disp_eval).all())
        self.assertLess(self.problem.relative_residual_norm, 1e-10)
        self.assertTrue(np.isfinite(self.problem.eval_L2_error_disp()))


class TestRKPMExplicitDerivativesNoGhost(unittest.TestCase):
    """Check exact RKPM derivatives for the requested no-ghost setup."""

    @classmethod
    def setUpClass(cls):
        cls.problem = build_problem(
            ns.NSRKPMDEV, refinement=0, nu_value=0.3,
            horizon_factor=1.8, ghost_layer=False,
            gradient_mode='explicit')
        cls.problem.setup_problem()

    def test_constant_and_linear_derivative_reproduction(self):
        identity = np.eye(2)
        zero_hessian = np.zeros((2, 2, 2))
        for node, support in enumerate(self.problem.rkpm_supports):
            gradient = self.problem.rkpm_gradient[node]
            hessian = self.problem.rkpm_hessian[node]
            np.testing.assert_allclose(np.sum(gradient, axis=0), 0.0, atol=1e-11)
            np.testing.assert_allclose(
                self.problem.nodes[support].T @ gradient, identity, atol=1e-11)
            np.testing.assert_allclose(np.sum(hessian, axis=0), 0.0, atol=1e-10)
            reproduced_linear_hessian = np.einsum(
                'ia,ijk->ajk', self.problem.nodes[support], hessian)
            np.testing.assert_allclose(
                reproduced_linear_hessian, zero_hessian, atol=1e-10)

    def test_gradient_and_hessian_against_finite_differences(self):
        targets = (np.array([0.0, 0.0]),
                   np.array([-1.0, 0.0]),
                   np.array([-1.0, -1.0]))
        step = 1.0e-6*self.problem.dx
        for target in targets:
            node = np.argmin(np.sum((self.problem.nodes-target)**2, axis=1))
            point = self.problem.nodes[node]
            support = self.problem.rkpm_supports[node]
            _, gradient, hessian, _, _ = self.problem._rkpm_shape_at(
                point, support)
            gradient_fd = np.zeros_like(gradient)
            hessian_fd = np.zeros_like(hessian)
            for direction in range(2):
                increment = np.zeros(2)
                increment[direction] = step
                plus = self.problem._rkpm_shape_at(point+increment, support)
                minus = self.problem._rkpm_shape_at(point-increment, support)
                gradient_fd[:, direction] = (plus[0]-minus[0])/(2*step)
                hessian_fd[:, :, direction] = (plus[1]-minus[1])/(2*step)
            gradient_relative_error = (
                np.linalg.norm(gradient-gradient_fd)
                / np.linalg.norm(gradient_fd))
            hessian_relative_error = (
                np.linalg.norm(hessian-hessian_fd)
                / np.linalg.norm(hessian_fd))
            self.assertLess(gradient_relative_error, 1e-7)
            self.assertLess(hessian_relative_error, 2e-6)
            np.testing.assert_allclose(
                hessian, hessian.transpose(0, 2, 1), atol=1e-11)


if __name__ == '__main__':
    unittest.main(verbosity=2)
