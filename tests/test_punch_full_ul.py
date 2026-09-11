from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/"benchmark"/"punch_updated_lagrangian_full"
sys.path.insert(0, str(CASE/"main"))
sys.path.insert(0, str(ROOT/"src"))

import run_punch as punch  # noqa: E402


class TestPunchSrcFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = punch.CaseConfig(
            mesh_path=CASE/"msh"/"punch_tet4_uniform_5.msh",
            method="NSRKPMDEV",
            pressure=1.0,
            boundary_enforcement="direct",
            assembly_backend="python",
        )
        cls.setup = punch.build_setup(cls.config)

    def test_structured_grid_and_centered_cells(self):
        disc = self.setup.disc
        self.assertEqual(disc.grid_shape, (5, 5, 3))
        self.assertEqual(self.setup.model.number_of_nodes, 75)
        self.assertEqual(self.setup.model.cells[0].cell_type, "tetra")
        self.assertEqual(
            self.setup.model.cells[0].connectivity.shape, (192, 4))
        self.assertAlmostEqual(float(np.sum(disc.integration.volumes)), 4.0)
        np.testing.assert_allclose(
            disc.integration.first_moments, 0.0, atol=1.0e-15)
        self.assertTrue(np.all(disc.integration.volumes > 0.0))

    def test_rkpm_reproduces_linear_fields_and_derivatives(self):
        err = self.setup.approx_ip.diagnostics
        self.assertLess(err.partition, 1.0e-12)
        self.assertLess(err.linear, 1.0e-12)
        self.assertLess(err.gradient, 1.0e-11)
        self.assertLess(err.constant_hessian, 1.0e-11)
        self.assertLess(err.linear_hessian, 1.0e-10)

    def test_pressure_patch_has_exact_area_and_resultant(self):
        self.assertGreater(self.setup.loaded_nodes.size, 0)
        self.assertAlmostEqual(self.setup.loaded_area, 1.0, places=13)
        f = self.setup.f_unit.reshape(-1, 3)
        np.testing.assert_allclose(
            np.sum(f, axis=0), [0.0, 0.0, -1.0], atol=1.0e-12)
        nonzero_nodes = np.flatnonzero(np.linalg.norm(f, axis=1) > 0.0)
        np.testing.assert_array_equal(nonzero_nodes, self.setup.loaded_nodes)

    def test_rkpm_load_application_remains_selectable(self):
        config = punch.CaseConfig(
            mesh_path=CASE/"msh"/"punch_tet4_uniform_5.msh",
            method="NSRKPMDEV",
            pressure=1.0,
            external_load_application="rkpm",
            boundary_enforcement="direct",
            assembly_backend="python",
        )
        setup = punch.build_setup(config)
        direct_force = self.setup.f_unit.reshape(-1, 3)
        rkpm_force = setup.f_unit.reshape(-1, 3)
        np.testing.assert_allclose(
            np.sum(rkpm_force, axis=0), [0.0, 0.0, -1.0], atol=1.0e-12)
        self.assertFalse(np.allclose(rkpm_force, direct_force))

    def test_boundary_conditions_are_owned_by_typed_model(self):
        names = [bc.node_set for bc in self.setup.model.boundary_conditions]
        self.assertEqual(names, ["z_min", "z_max"])
        self.assertEqual(self.setup.constraints.fixed_dofs.size, 75)
        self.assertEqual(self.setup.constraints.free_dofs.size, 150)

    def test_reference_state_assembles_directly(self):
        u = np.zeros((self.setup.model.number_of_nodes, 3))
        state = self.setup.assembler.assemble(u, need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-11)
        self.assertEqual(state.tangent.shape, (225, 225))
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)

    def test_newton_log_uses_pressure_and_clear_convergence_status(self):
        residual = punch.ULNewtonResidual(
            load_step=1,
            load_factor=0.25,
            iteration=3,
            residual_norm=1.0e-12,
            relative_residual=1.0e-13,
            minimum_jacobian=0.9,
            converged=True,
        )
        line = punch.format_newton_residual("NSRKPMDEV", 320.0, residual)
        self.assertIn("p=80.000000 MPa", line)
        self.assertIn("converged", line)
        self.assertNotIn("assembling tangent", line)

    def test_tangent_is_the_directional_derivative_of_the_residual(self):
        X = self.setup.model.nodes
        finite_deformation = X @ np.array([
            [0.02, 0.01, 0.0],
            [0.0, -0.015, 0.005],
            [0.0, 0.0, -0.03],
        ]).T
        rng = np.random.default_rng(20260904)
        direction = rng.standard_normal(X.shape)
        direction /= np.linalg.norm(direction)
        step = 2.0e-7

        for name, displacement in (
                ("reference", np.zeros_like(X)),
                ("finite deformation", finite_deformation)):
            with self.subTest(state=name):
                state = self.setup.assembler.assemble(
                    displacement, need_tangent=True)
                residual_plus = self.setup.assembler.assemble(
                    displacement+step*direction,
                    need_tangent=False).residual
                residual_minus = self.setup.assembler.assemble(
                    displacement-step*direction,
                    need_tangent=False).residual
                numerical = (residual_plus-residual_minus)/(2.0*step)
                analytical = state.tangent @ direction.ravel()
                relative_error = (
                    np.linalg.norm(numerical-analytical)
                    / np.linalg.norm(numerical))
                self.assertLess(relative_error, 1.0e-7)

    def test_affine_deformation_gradient_recovery(self):
        X = self.setup.model.nodes
        A = np.diag([0.02, -0.01, -0.03])
        c = np.array([0.1, -0.2, 0.05])
        u = X@A.T+c
        u_node, _, J, _, _ = punch.recover_state(self.setup, u)
        np.testing.assert_allclose(u_node, u, atol=2.0e-13)
        np.testing.assert_allclose(J, np.linalg.det(np.eye(3)+A), atol=2.0e-13)

    def test_nonzero_load_uses_src_newton_continuation(self):
        config = punch.CaseConfig(
            mesh_path=CASE/"msh"/"punch_tet4_uniform_5.msh",
            pressure=0.01,
            boundary_enforcement="direct",
            assembly_backend="python",
            iteration_method="newton",
            load_steps=1,
            max_iterations=20,
            residual_tolerance=1.0e-9,
            initial_load_increment=0.5,
            maximum_load_increment=0.5,
        )
        result = punch.run_case(config)
        self.assertEqual(result.accepted_steps, 2)
        self.assertEqual(result.rejected_steps, 0)
        self.assertLess(result.history[-1].relative_residual, 1.0e-9)
        self.assertGreater(result.compression_percent, 0.0)
        self.assertGreater(float(np.min(result.J)), 0.0)

    def test_nonzero_load_can_use_arc_length_continuation(self):
        config = punch.CaseConfig(
            mesh_path=CASE/"msh"/"punch_tet4_uniform_5.msh",
            method="NSRKPMDEV",
            pressure=0.001,
            boundary_enforcement="direct",
            assembly_backend="python",
            iteration_method="arc_length",
            load_steps=1,
            max_iterations=20,
            residual_tolerance=1.0e-9,
            arc_length=0.05,
            arc_load_scale=1.0,
            arc_constraint_tolerance=1.0e-9,
            initial_load_increment=1.0,
            maximum_load_increment=1.0,
        )

        result = punch.run_case(config)

        self.assertEqual(result.accepted_steps, 1)
        self.assertEqual(result.rejected_steps, 0)
        self.assertLess(result.history[-1].relative_residual, 1.0e-9)
        self.assertGreater(result.compression_percent, 0.0)
        self.assertGreater(float(np.min(result.J)), 0.0)

    def test_adaptive_load_growth_uses_actual_milestone_increment(self):
        """A milestone-truncated step must drive the next predictor and step."""
        config = punch.CaseConfig(
            mesh_path=CASE/"msh"/"punch_tet4_uniform_5.msh",
            iteration_method="newton",
            initial_load_increment=0.6,
            maximum_load_increment=1.0,
            target_newton_iterations=4,
        )
        setup = type("Setup", (), {
            "config": config,
            "model": type("Model", (), {"number_of_nodes": 1})(),
        })()
        calls = []

        def fake_solve(_setup, trial_u, _p_ref, λ_start, λ_stop):
            calls.append((trial_u.copy(), λ_start, λ_stop))
            iteration = punch.ULNewtonIteration(
                load_step=0, load_factor=λ_stop, iteration=4,
                residual_norm=0.0, relative_residual=0.0,
                increment_norm=0.0, step_length=1.0, minimum_jacobian=1.0)
            return punch.ULNewtonResult(
                np.full((1, 3), λ_stop), (iteration,))

        with patch.object(punch, "solve_load_segment", fake_solve):
            _, _, accepted, rejected = punch.continue_load(
                setup, 1.0, 0.0, 1.5, output_load_factors=(0.5,))

        self.assertEqual((accepted, rejected), (3, 0))
        np.testing.assert_allclose(
            [(start, stop) for _, start, stop in calls],
            [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5)])
        np.testing.assert_allclose(calls[1][0], np.full((1, 3), 1.0))

    def test_result_writer_uses_compact_fields_and_common_vtk(self):
        n = self.setup.model.number_of_nodes
        zero_u = np.zeros((n, 3))
        result = punch.CaseResult(
            config=self.config,
            setup=self.setup,
            u=zero_u,
            u_node=zero_u,
            u_ip=zero_u,
            J=np.ones(n),
            σ=np.zeros((n, 3, 3)),
            pressure=np.zeros(n),
            history=(),
            accepted_steps=0,
            rejected_steps=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = punch.save_case_result(result, Path(directory))
            self.assertTrue((folder/"fields.npz").is_file())
            self.assertTrue((folder/"newton_history.csv").is_file())
            vtu = (folder/"displacement_pressure_fields.vtu").read_text(
                encoding="ascii")
            summary = json.loads((folder/"summary.json").read_text())
        self.assertIn("type=\"UnstructuredGrid\"", vtu)
        self.assertIn("Name=\"displacement\"", vtu)
        self.assertIn("Name=\"hydrostatic_pressure\"", vtu)
        self.assertEqual(summary["framework"], "src-only")
        self.assertEqual(summary["formulation"], "updated_lagrangian_spatial_3d")
        self.assertEqual(summary["model_fraction"], "full")
        self.assertEqual(Path(summary["mesh"]).name, "punch_tet4_uniform_5.msh")
        self.assertEqual(summary["full_level"], 4)
        self.assertEqual(summary["stabilization_mode"], "isochoric")
        self.assertAlmostEqual(
            summary["top_center_uz_mm"], 0.0, places=14)
        self.assertEqual(summary["continued_from_pressure_mpa"], 0.0)

    def test_active_case_code_has_no_legacy_dependency(self):
        forbidden = (
            "rkpm3d_common",
            "incompressible-block-3d",
            "updated_lagrangian_from_centered_geometry",
        )
        active = (
            CASE/"run_punch_full_ul.py",
            CASE/"main"/"run_punch.py",
            CASE/"generate_mesh"/"generate_punch_grid.py",
            CASE/"plot"/"plot_level_convergence.py",
            CASE/"plot"/"plot_results.py",
            CASE/"plot"/"plot_validated_reference_comparison.py",
            CASE/"plot"/"summarize_results.py",
            CASE/"plot"/"plot_nodes.py",
        )
        source = "\n".join(path.read_text(encoding="utf-8") for path in active)
        for name in forbidden:
            self.assertNotIn(name, source)

    def test_second_stage_names_have_no_compatibility_aliases(self):
        self.assertNotIn("level", punch.CaseConfig.__dataclass_fields__)
        self.assertNotIn("grid_level", punch.CaseConfig.__dataclass_fields__)
        self.assertIn("mesh_path", punch.CaseConfig.__dataclass_fields__)
        self.assertFalse(hasattr(punch.PunchSetup, "approximation"))
        self.assertFalse(hasattr(punch.PunchSetup, "reconstruction"))
        self.assertFalse(hasattr(punch.PunchSetup, "penalty_parameter"))
        self.assertFalse(hasattr(punch, "build_model_and_approximations"))


if __name__ == "__main__":
    unittest.main()
