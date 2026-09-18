from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/"benchmark"/"punch_updated_lagrangian_full"
sys.path.insert(0, str(CASE/"main"))
sys.path.insert(0, str(ROOT/"src"))

import run_punch as punch  # noqa: E402
import output_punch as output  # noqa: E402


class TestPunchSrcFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = replace(
            punch.build_case_input(
                CASE/"msh"/"punch_tet4_uniform_5.msh", "NSRKPMDEV"),
            assembly_backend="python",
        )
        cls.boundary = replace(
            punch.BOUNDARY_CONDITIONS,
            enforcement="direct",
            load_application="direct",
        )
        cls.imported = punch.import_punch(cls.config)
        cls.setup = punch.apply_boundary_conditions_and_loads(
            cls.imported, cls.boundary)

    def test_import_stage_only_builds_boundary_groups(self):
        self.assertEqual(self.imported.model.boundary_conditions, ())
        self.assertFalse(hasattr(self.imported, "constraints"))
        self.assertFalse(hasattr(self.imported, "f_unit"))
        self.assertIn("z_min", self.imported.model.node_sets)
        self.assertIn("z_max", self.imported.model.node_sets)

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
        boundary = replace(self.boundary, load_application="rkpm")
        setup = punch.apply_boundary_conditions_and_loads(
            self.imported, boundary)
        direct_force = self.setup.f_unit.reshape(-1, 3)
        rkpm_force = setup.f_unit.reshape(-1, 3)
        np.testing.assert_allclose(
            np.sum(rkpm_force, axis=0), [0.0, 0.0, -1.0], atol=1.0e-12)
        self.assertFalse(np.allclose(rkpm_force, direct_force))

    def test_boundary_conditions_are_owned_by_typed_model(self):
        names = [bc.node_set for bc in self.setup.model.boundary_conditions]
        self.assertEqual(names, ["z_min", "z_max"])
        self.assertEqual(
            self.setup.model.boundary_conditions[0].components, (punch.UZ,))
        self.assertEqual(
            self.setup.model.boundary_conditions[1].components,
            (punch.UX, punch.UY))
        self.assertEqual(self.boundary.pressure_node_set, "z_max")
        self.assertEqual(
            self.boundary.pressure_direction, (0.0, 0.0, -1.0))
        self.assertEqual(self.setup.constraints.fixed_dofs.size, 75)
        self.assertEqual(self.setup.constraints.free_dofs.size, 150)

    def test_declared_boundary_set_must_exist_in_mesh(self):
        boundary = replace(
            self.boundary,
            displacement=(
                punch.DirichletCondition("missing_support", (punch.UZ,), 0.0),
            ),
        )
        with self.assertRaisesRegex(
                ValueError, "missing required boundary node sets"):
            punch.apply_boundary_conditions_and_loads(
                self.imported, boundary)

    def test_pressure_direction_must_be_a_unit_vector(self):
        with self.assertRaisesRegex(ValueError, "unit 3-vector"):
            replace(self.boundary, pressure_direction=(0.0, 0.0, -2.0))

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
        with patch.object(punch, "terminal_log") as terminal_log:
            punch.make_residual_logger("NSRKPMDEV", 320.0)(residual)
        line = terminal_log.call_args.args[0]
        self.assertIn("p=80.000000 MPa", line)
        self.assertIn("converged", line)
        self.assertNotIn("assembling tangent", line)

    def test_case_setup_log_exposes_mechanics_and_numerics(self):
        with patch.object(punch, "terminal_log") as terminal_log:
            punch.log_case_setup(self.setup, 320.0, punch.NEWTON)
        lines = [call.args[0] for call in terminal_log.call_args_list]
        message = "\n".join(lines)
        self.assertIn("grid=5x5x3", message)
        self.assertIn("μ=80.194 MPa", message)
        self.assertIn("κ=400890 MPa", message)
        self.assertIn("target_pressure=320 MPa", message)
        self.assertIn("stabilization=isochoric", message)
        self.assertIn("linear=Pardiso", message)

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
        u_node, _, J, _, _ = output.recover_state(self.setup, u)
        np.testing.assert_allclose(u_node, u, atol=2.0e-13)
        np.testing.assert_allclose(J, np.linalg.det(np.eye(3)+A), atol=2.0e-13)

    def test_nonzero_load_uses_src_newton_continuation(self):
        control = replace(
            punch.NEWTON,
            maximum_iterations=20,
            residual_tolerance=1.0e-9,
            initial_load_increment=0.5,
            maximum_load_increment=0.5,
        )
        solution = punch.solve_punch(
            self.setup, 0.01, control, reference_pressure=0.01)
        result = output.recover_case_result(self.setup, solution)
        self.assertEqual(result.accepted_steps, 2)
        self.assertEqual(result.rejected_steps, 0)
        self.assertLess(result.history[-1].relative_residual, 1.0e-9)
        self.assertGreater(result.compression_percent, 0.0)
        self.assertGreater(float(np.min(result.J)), 0.0)

    def test_adaptive_load_growth_uses_actual_milestone_increment(self):
        """A milestone-truncated step must drive the next predictor and step."""
        control = replace(
            punch.NEWTON,
            initial_load_increment=0.6,
            maximum_load_increment=1.0,
            target_newton_iterations=4,
        )
        setup = type("Setup", (), {
            "case": type("Case", (), {"μ": 1.0, "κ": 1.0})(),
            "model": type("Model", (), {"number_of_nodes": 1})(),
        })()
        calls = []

        def fake_solve(
                _setup, trial_u, _p_ref, λ_start, λ_stop,
                _control, _residual_callback):
            calls.append((trial_u.copy(), λ_start, λ_stop))
            iteration = punch.ULNewtonIteration(
                load_step=0, load_factor=λ_stop, iteration=4,
                residual_norm=0.0, relative_residual=0.0,
                increment_norm=0.0, step_length=1.0, minimum_jacobian=1.0)
            return punch.ULNewtonResult(
                np.full((1, 3), λ_stop), (iteration,))

        with patch.object(punch, "solve_equilibrium_increment", fake_solve):
            _, _, accepted, rejected = punch.solve_adaptive_load_path(
                setup, 1.0, 0.0, 1.0, control,
                required_load_factors=(0.5,))

        self.assertEqual((accepted, rejected), (2, 0))
        np.testing.assert_allclose(
            [(start, stop) for _, start, stop in calls],
            [(0.0, 0.5), (0.5, 1.0)])
        np.testing.assert_allclose(calls[1][0], np.full((1, 3), 1.0))

    def test_adaptive_continuation_does_not_retry_unrelated_runtime_errors(self):
        setup = type("Setup", (), {
            "case": type("Case", (), {"μ": 1.0, "κ": 1.0})(),
            "model": type("Model", (), {"number_of_nodes": 1})(),
        })()
        control = replace(punch.NEWTON, initial_load_increment=0.5)
        calls = []

        def fail(*args):
            calls.append(args)
            raise RuntimeError("backend initialization failed")

        with patch.object(punch, "solve_equilibrium_increment", fail):
            with self.assertRaisesRegex(RuntimeError, "backend initialization"):
                punch.solve_adaptive_load_path(
                    setup, 1.0, 0.0, 1.0, control)
        self.assertEqual(len(calls), 1)

    def test_newton_control_rejects_nonprogressing_increment(self):
        with self.assertRaisesRegex(ValueError, "initial_load_increment"):
            replace(punch.NEWTON, initial_load_increment=0.0)

    def test_solve_punch_rejects_load_factor_above_one(self):
        with self.assertRaisesRegex(ValueError, "reference_pressure"):
            punch.solve_punch(
                self.setup, 2.0, punch.NEWTON, reference_pressure=1.0)

    def test_pvd_uses_only_current_run_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            stale = folder / "step_0001_p00001.000000MPa.vtu"
            current = folder / "step_0001_p00002.000000MPa.vtu"
            stale.touch()
            current.touch()
            output.write_load_step_pvd(folder, [current])
            collection = (folder / "load_steps.pvd").read_text(
                encoding="ascii")
        self.assertIn(current.name, collection)
        self.assertNotIn(stale.name, collection)

    def test_result_writer_uses_compact_fields_and_common_vtk(self):
        n = self.setup.model.number_of_nodes
        zero_u = np.zeros((n, 3))
        solution = punch.SolveResult(
            displacement=zero_u,
            history=(),
            accepted_steps=0,
            rejected_steps=0,
            reference_pressure_mpa=1.0,
            initial_load_factor=0.0,
            final_load_factor=1.0,
            control=punch.NEWTON,
        )
        result = output.CaseResult(
            setup=self.setup,
            solution=solution,
            u_node=zero_u,
            u_ip=zero_u,
            J=np.ones(n),
            σ=np.zeros((n, 3, 3)),
            pressure=np.zeros(n),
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
        self.assertNotIn("level", punch.PunchInput.__dataclass_fields__)
        self.assertNotIn("grid_level", punch.PunchInput.__dataclass_fields__)
        self.assertIn("mesh_path", punch.PunchInput.__dataclass_fields__)
        self.assertFalse(hasattr(punch.PunchSetup, "approximation"))
        self.assertFalse(hasattr(punch.PunchSetup, "reconstruction"))
        self.assertFalse(hasattr(punch.PunchSetup, "penalty_parameter"))
        self.assertFalse(hasattr(punch, "build_model_and_approximations"))


if __name__ == "__main__":
    unittest.main()
