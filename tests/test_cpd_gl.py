"""Checks for Galerkin-based correspondence peridynamics (CPD-GL)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from approximation import meshfree as ns


def _boundary_polygons(spacing):
    tolerance = spacing/3.0
    polygons = np.array([
        [[-1-tolerance, -1-tolerance], [-1+tolerance, -1-tolerance],
         [-1+tolerance, 1+tolerance], [-1-tolerance, 1+tolerance],
         [-1-tolerance, -1-tolerance]],
        [[1-tolerance, -1-tolerance], [1+tolerance, -1-tolerance],
         [1+tolerance, 1+tolerance], [1-tolerance, 1+tolerance],
         [1-tolerance, -1-tolerance]],
        [[-1-tolerance, -1-tolerance], [1+tolerance, -1-tolerance],
         [1+tolerance, -1+tolerance], [-1-tolerance, -1+tolerance],
         [-1-tolerance, -1-tolerance]],
        [[-1-tolerance, 1-tolerance], [1+tolerance, 1-tolerance],
         [1+tolerance, 1+tolerance], [-1-tolerance, 1+tolerance],
         [-1-tolerance, 1-tolerance]],
    ])
    coordinates = np.tile(np.array([0, 1]), (4, 1))
    return polygons, coordinates


def _problem(perturbation=0.20, with_boundary=True):
    exact_gradient = np.array([[0.02, -0.01], [0.03, 0.015]])
    if with_boundary:
        polygons, coordinates = _boundary_polygons(0.5)
    else:
        polygons, coordinates = np.array([]), np.array([])
    problem = ns.CPDGL(
        square_length_x_negative=1.0,
        square_length_x_positive=1.0,
        square_length_y_negative=1.0,
        square_length_y_positive=1.0,
        base_grid_spacing_x=0.5,
        base_grid_spacing_y=0.5,
        Num_refinement=0,
        horizon=1.01,
        Num_fictitious_layers_in_x_negative=0,
        Num_fictitious_layers_in_x_positive=0,
        Num_fictitious_layers_in_y_negative=0,
        Num_fictitious_layers_in_y_positive=0,
        Grid_perturbation_scale=perturbation,
        Young_modulus=1.0e5,
        Poisson_ratio=0.3,
        Exact_problem_info=('linear', exact_gradient),
        Max_possible_neighbors=100,
        List_of_vertices_for_bc=polygons,
        List_of_coordinates_for_bc=coordinates,
        order_of_accuracy=1,
        Use_linearized_model=True)
    problem.setup_problem()
    return problem, exact_gradient


def test_cpd_gl_name_and_old_cpd_cv_name_are_removed():
    assert ns.CPD_GL is ns.CPDGL
    assert not hasattr(ns, 'CPDCV')
    assert not hasattr(ns, 'CPD_CV')


def test_gradient_shape_matches_document_formula():
    problem, _ = _problem(with_boundary=False)
    expected = np.einsum(
        'lk,jlm,ijm,ij,ij->ijk',
        problem.Q_hat,
        problem.M_inv,
        problem.Q,
        problem.influence_state,
        problem.neighbor_vol)
    np.testing.assert_allclose(problem.Psi_gradient, expected)


def test_affine_gradient_reproduction_on_nonuniform_grid():
    problem, exact_gradient = _problem(with_boundary=False)
    problem.disp[:] = problem.disp_ex
    problem.compute_deformation_gradient_at_node_level()
    np.testing.assert_allclose(
        problem.disp_grad,
        np.broadcast_to(exact_gradient, problem.disp_grad.shape),
        atol=1.0e-14)


def test_stiffness_is_symmetric_on_nonuniform_grid():
    problem, _ = _problem(with_boundary=False)
    difference = problem.stiffness-problem.stiffness.T
    scale = np.max(np.abs(problem.stiffness.data))
    asymmetry = 0.0 if difference.nnz == 0 else np.max(np.abs(difference.data))
    assert asymmetry/scale < 1.0e-14


def test_stiffness_matches_sum_of_local_b_transpose_c_b_terms():
    problem, _ = _problem(with_boundary=False)
    dense = np.zeros(problem.stiffness.shape)
    for center, (support, B) in enumerate(zip(
            problem.galerkin_supports, problem.galerkin_B)):
        local = problem.vol[center]*(B.T @ problem.C_MAT_VOIGT @ B)
        dofs = np.empty(2*support.size, dtype=int)
        dofs[0::2] = 2*support
        dofs[1::2] = 2*support+1
        dense[np.ix_(dofs, dofs)] += local
    np.testing.assert_allclose(problem.stiffness.toarray(), dense)


def test_internal_force_tangent_and_rigid_translation():
    problem, _ = _problem(with_boundary=False)
    random = np.random.default_rng(123)
    displacement = random.normal(scale=1.0e-4, size=problem.disp.shape)
    internal = problem.compute_internal_force(displacement)
    epsilon = 1.0e-7
    direction = random.normal(size=problem.disp.shape)
    finite_difference = (
        problem.compute_internal_force(displacement+epsilon*direction)
        - internal)/epsilon
    exact_directional_tangent = (
        problem.stiffness @ direction.ravel()).reshape(problem.disp.shape)
    np.testing.assert_allclose(
        finite_difference, exact_directional_tangent, rtol=1.0e-10, atol=1.0e-7)

    translation = np.tile(np.array([0.4, -0.7]), (problem.num_nodes, 1))
    translation_force = problem.compute_internal_force(translation)
    scale = np.max(np.abs(problem.stiffness.data))
    assert np.max(np.abs(translation_force))/scale < 1.0e-14


def test_dirichlet_solve_constraints_and_free_residual():
    problem, _ = _problem(with_boundary=True)
    problem.solve()
    fixed = problem.nondof_ind
    np.testing.assert_allclose(
        problem.disp.ravel()[fixed], problem.disp_ex.ravel()[fixed])
    assert problem.residual_norm < 1.0e-8


def test_relative_l2_and_h1_errors_are_zero_for_exact_nodal_solution():
    problem, _ = _problem(with_boundary=False)
    problem.disp[:] = problem.disp_ex
    problem.disp_gradient_ex = np.broadcast_to(
        np.array([[0.02, -0.01], [0.03, 0.015]]),
        (problem.num_nodes, 2, 2)).copy()
    assert problem.eval_L2_error_disp() < 1.0e-14
    assert problem.eval_H1_error_disp() < 1.0e-14
