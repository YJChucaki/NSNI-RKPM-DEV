"""Unit tests for migrated legacy 2-D infrastructure helpers."""

from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from approximation.kernels import radial_bspline
from approximation.legacy_2d import QSsolver2D
from approximation.meshfree.kernels import radial_bspline as meshfree_radial_bspline
from data_io.legacy_text import write_legacy_2d_results
from postprocessing.legacy_2d import save_legacy_2d_results
from postprocessing import (
    displacement_magnitude,
    hydrostatic_pressure,
    recover_field,
    recover_field_gradient,
)
from postprocessing.metrics import (
    convergence_rate,
    displacement_error_metrics,
    l2_error,
    relative_l2_error,
    rms_error,
)
from preprocessing.boundaries import build_essential_dof_data
from preprocessing.legacy_2d_geometry import build_legacy_bond_state
from preprocessing.legacy_2d_state import prepare_legacy_problem_2d
from solvers.legacy_2d import (
    build_finite_difference_jacobian_sparsity,
    build_linearized_jacobian_sparsity,
)


def _sparsity_problem():
    families = np.array([
        [0, 1, 2, 3],
        [1, 2, 3, 0],
    ])
    fixed = np.array([1, 6])
    return SimpleNamespace(
        nDim=2,
        num_nodes=4,
        num_neighbors=families.shape[0],
        families=families,
        nondof_ind=fixed,
        dof_ind=np.array([index for index in range(8) if index not in fixed]),
    )


def _expected_pairs(problem, hops):
    pairs = {(int(dof), int(dof)) for dof in problem.nondof_ind}
    free = set(problem.dof_ind.tolist())
    for column in problem.dof_ind:
        reachable = {int(column)//problem.nDim}
        for _ in range(hops):
            reachable = {
                int(problem.families[neighbor, node])
                for node in reachable
                for neighbor in range(problem.num_neighbors)
            }
        for node in reachable:
            for coordinate in range(problem.nDim):
                row = node*problem.nDim+coordinate
                if row in free:
                    pairs.add((row, int(column)))
    return pairs


class TestLegacyBoundaryDofs(unittest.TestCase):
    def test_builder_and_compatibility_wrapper_share_the_same_dof_layout(self):
        nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        vertices = [np.array([[-0.1, -0.1], [0.1, -0.1], [0.1, 1.1], [-0.1, 1.1]])]
        data = build_essential_dof_data(nodes, 2, vertices, [[0]])
        np.testing.assert_array_equal(data.essential_bc_flag[:, 0], [True, False, True, False])
        np.testing.assert_array_equal(data.essential_bc_flag[:, 1], [False, False, False, False])
        np.testing.assert_array_equal(data.nondof_ind, [0, 4])
        np.testing.assert_array_equal(data.dof_ind, [1, 2, 3, 5, 6, 7])

        problem = SimpleNamespace(
            nodes=nodes, nDim=2, list_of_vertices_for_bc=vertices,
            list_of_coordinates_for_bc=[[0]])
        QSsolver2D.set_bc(problem)
        np.testing.assert_array_equal(problem.essential_bc_flag, data.essential_bc_flag)
        np.testing.assert_array_equal(problem.dof_ind, data.dof_ind)


class TestLegacyJacobianSparsity(unittest.TestCase):
    def test_linearized_sparsity_matches_two_hop_family_reachability(self):
        problem = _sparsity_problem()
        build_linearized_jacobian_sparsity(problem)
        actual = set(zip(problem.jac_row.tolist(), problem.jac_col.tolist()))
        self.assertSetEqual(actual, _expected_pairs(problem, hops=2))

    def test_finite_difference_sparsity_matches_three_hop_family_reachability(self):
        problem = _sparsity_problem()
        build_finite_difference_jacobian_sparsity(problem)
        actual = set(zip(problem.jac_row.tolist(), problem.jac_col.tolist()))
        self.assertSetEqual(actual, _expected_pairs(problem, hops=3))


class TestLegacyBondState(unittest.TestCase):
    def test_builder_preserves_padded_neighbour_layout_and_compatibility_wrapper(self):
        positions = np.array([[0.0, 0.0], [1.0, 0.0]])
        families = np.array([[0, 1], [1, 1]])
        family_mask = np.array([[0, 1], [1, -1]])
        volumes = np.array([2.0, 3.0])
        state = build_legacy_bond_state(positions, families, family_mask, volumes)

        np.testing.assert_allclose(state.ref_pos_state, [
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 0.0], [0.0, 0.0]],
        ])
        np.testing.assert_allclose(state.neighbor_vol, [[2.0, 3.0], [3.0, 3.0]])
        np.testing.assert_allclose(state.ref_pos_state_dx[:, :, 0], [[-1.0, -1.0], [-1.0, 0.0]])
        np.testing.assert_allclose(state.ref_pos_state_dy[:, :, 1], [[-1.0, -1.0], [-1.0, 0.0]])
        np.testing.assert_allclose(state.ref_mag_state_inv, [[0.0, 0.0], [1.0, 0.0]])

        problem = SimpleNamespace(
            ref_pos=positions, families=families, familiesdx=family_mask,
            vol=volumes)
        QSsolver2D.initialize_bond_data(problem)
        np.testing.assert_allclose(problem.ref_pos_state, state.ref_pos_state)
        np.testing.assert_allclose(problem.neighbor_vol, state.neighbor_vol)


class TestLegacyPreprocessingEntryPoint(unittest.TestCase):
    def test_preprocessing_builds_and_attaches_complete_discretization(self):
        problem = SimpleNamespace(
            LxN=1.0, LxP=1.0, LyN=1.0, LyP=1.0,
            dx_base=1.0, dy_base=1.0, num_refinement=0,
            num_fictitious_layers_in_x_negative=1,
            num_fictitious_layers_in_x_positive=1,
            num_fictitious_layers_in_y_negative=1,
            num_fictitious_layers_in_y_positive=1,
            grid_perturbation_scale=0.0, horizon=2.0,
            max_possible_neighbors=16, nDim=2,
            list_of_vertices_for_bc=[], list_of_coordinates_for_bc=[],
        )

        prepared = prepare_legacy_problem_2d(problem)

        self.assertEqual(problem.num_nodes, prepared.discretization.number_of_nodes)
        self.assertIs(problem.nodes, prepared.discretization.nodes)
        self.assertEqual(problem.ref_pos_state.shape[:2], problem.families.shape)
        self.assertEqual(problem.essential_bc_flag.shape, (problem.num_nodes, 2))


class TestSharedInfluenceKernel(unittest.TestCase):
    def test_legacy_self_bonds_are_excluded_while_rkpm_origin_is_retained(self):
        relative = np.array([[0.0, 0.0], [0.25, 0.0], [0.0, 0.75]])
        weight, gradient, hessian = radial_bspline(relative, 1.0)
        legacy_weight, legacy_gradient, legacy_hessian = radial_bspline(
            relative, 1.0, exclude_origin=True)
        meshfree_weight, meshfree_gradient, meshfree_hessian = meshfree_radial_bspline(
            relative, 1.0)
        self.assertAlmostEqual(weight[0], 2.0/3.0)
        self.assertEqual(legacy_weight[0], 0.0)
        np.testing.assert_allclose(legacy_weight[1:], weight[1:])
        np.testing.assert_allclose(legacy_gradient, gradient)
        np.testing.assert_allclose(legacy_hessian, hessian)
        np.testing.assert_allclose(meshfree_weight, weight)
        np.testing.assert_allclose(meshfree_gradient, gradient)
        np.testing.assert_allclose(meshfree_hessian, hessian)

        problem = SimpleNamespace(
            influence_function="B-spline", ref_pos_state=relative.reshape(3, 1, 2),
            nDim=2, horizon=1.0)
        QSsolver2D.evaluate_influence_state(problem)
        np.testing.assert_allclose(problem.influence_state.ravel(), legacy_weight)
        np.testing.assert_allclose(
            np.column_stack((problem.influence_statedx.ravel(),
                             problem.influence_statedy.ravel())),
            legacy_gradient)


class TestLegacyResultExport(unittest.TestCase):
    def test_export_writes_historical_files_and_compatibility_wrapper(self):
        problem = SimpleNamespace(
            disp=np.array([[0.1, 0.2], [0.3, 0.4]]),
            ref_pos=np.array([[0.0, 0.0], [1.0, 0.0]]),
            disp_ex=np.array([[0.0, 0.0], [0.5, 0.0]]),
            eval_L2_error_disp=lambda: 1.25,
            eval_RMS_error_disp=lambda: 0.75,
        )
        with TemporaryDirectory() as directory:
            write_legacy_2d_results(problem, directory)
            root = Path(directory)
            np.testing.assert_allclose(np.loadtxt(root/"disp.txt"), problem.disp)
            np.testing.assert_allclose(np.loadtxt(root/"nodes.txt"), problem.ref_pos)
            np.testing.assert_allclose(np.loadtxt(root/"exact.txt"), problem.disp_ex)
            self.assertEqual((root/"L2_error_disp.txt").read_text(), "1.25")
            self.assertEqual((root/"RMS_error_disp.txt").read_text(), "0.75")

            save_legacy_2d_results(problem, directory)
            self.assertEqual((root/"L2_error_disp.txt").read_text(), "1.25")
            QSsolver2D.save_data_to_file(problem, directory)
            self.assertEqual((root/"L2_error_disp.txt").read_text(), "1.25")


class TestPublicPostprocessing(unittest.TestCase):
    def test_canonical_displacement_metrics_match_rkpm_storage_convention(self):
        problem = SimpleNamespace(
            disp_eval=np.array([[1.0, 0.0], [2.0, 0.0]]),
            disp_ex=np.array([[1.0, 0.0], [1.0, 0.0]]),
            integration_node_ind=np.array([0, 1]),
            integration_volume=np.array([1.0, 3.0]),
        )
        result = displacement_error_metrics(problem)
        self.assertAlmostEqual(result['l2'], np.sqrt(3.0) / 2.0)
        self.assertAlmostEqual(result['rms'], 0.5)

    def test_legacy_meshfree_import_emits_deprecation_warning(self):
        script = 'import approximation.meshfree.legacy'
        env = dict(os.environ, PYTHONPATH='src')
        completed = subprocess.run(
            [sys.executable, '-W', 'always::DeprecationWarning', '-c', script],
            cwd=Path(__file__).resolve().parents[1], env=env,
            capture_output=True, text=True, check=True)
        self.assertIn('deprecated', completed.stderr.lower())

    def test_legacy_grid_plot_accepts_per_dof_flags(self):
        import matplotlib
        matplotlib.use("Agg")
        from benchmark.legacy_2d_plotting import plot_grid

        nodes = np.array([[0.0, 0.0], [1.0, 0.0],
                          [0.0, 1.0], [1.0, 1.0]])
        flags = np.zeros((4, 2), dtype=bool)
        flags[0, 0] = True
        figure = plot_grid(nodes, flags, np.empty((0, 2)))
        self.assertEqual(len(figure.axes[0].lines), 2)
        self.assertEqual(len(figure.axes[0].lines[0].get_xdata()), 3)
        self.assertEqual(len(figure.axes[0].lines[1].get_xdata()), 1)
        figure.clear()

        problem = SimpleNamespace(
            nodes=nodes, essential_bc_flag=flags, nodes_bc=np.empty((0, 2)))
        figure = QSsolver2D.plot_grid(problem)
        self.assertEqual(len(figure.axes[0].lines), 2)
        figure.clear()

    def test_field_recovery_and_derived_fields(self):
        supports = np.array([[0, 1], [1, 2]])
        shapes = np.array([[0.25, 0.75], [0.5, 0.5]])
        coefficients = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        np.testing.assert_allclose(
            recover_field(supports, shapes, coefficients),
            [[2.5, 3.5], [4.0, 5.0]])
        np.testing.assert_allclose(
            displacement_magnitude([[3.0, 4.0], [5.0, 12.0]]), [5.0, 13.0])
        stress = np.array([[[2.0, 0.0], [0.0, 4.0]],
                           [[-2.0, 0.0], [0.0, 0.0]]])
        np.testing.assert_allclose(hydrostatic_pressure(stress), [-3.0, 1.0])
        np.testing.assert_allclose(
            hydrostatic_pressure(stress, compression_positive=False), [3.0, -1.0])

    def test_field_gradient_recovery(self):
        supports = (np.array([0, 1]), np.array([1, 2]))
        gradients = (
            np.array([[-1.0, 0.5], [1.0, -0.5]]),
            np.array([[-2.0, 1.0], [2.0, -1.0]]),
        )
        coefficients = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]])
        expected = np.array([
            [[2.0, -1.0], [3.0, -1.5]],
            [[8.0, -4.0], [12.0, -6.0]],
        ])
        np.testing.assert_allclose(
            recover_field_gradient(supports, gradients, coefficients), expected)

    def test_statistics_support_vector_fields_and_weights(self):
        actual = np.array([[1.0, 2.0], [3.0, 4.0]])
        expected = np.zeros_like(actual)
        weights = np.array([2.0, 1.0])
        self.assertAlmostEqual(l2_error(actual, expected, weights), np.sqrt(35.0))
        self.assertAlmostEqual(rms_error(actual, expected), np.sqrt(7.5))
        self.assertAlmostEqual(relative_l2_error(np.zeros_like(actual), actual), 1.0)
        np.testing.assert_allclose(
            convergence_rate([1.0, 0.25, 0.0625], [1.0, 2.0, 4.0]), [2.0, 2.0])

    def test_public_import_does_not_load_matplotlib(self):
        source_root = str(Path(__file__).resolve().parents[1] / "src")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = source_root
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys; import postprocessing; "
             "assert 'matplotlib' not in sys.modules"],
            check=False, capture_output=True, text=True, env=environment)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pd_and_meshfree_imports_do_not_load_matplotlib(self):
        source_root = str(Path(__file__).resolve().parents[1] / "src")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = source_root
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys; from approximation import PD, meshfree; "
             "assert 'matplotlib' not in sys.modules"],
            check=False, capture_output=True, text=True, env=environment)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
