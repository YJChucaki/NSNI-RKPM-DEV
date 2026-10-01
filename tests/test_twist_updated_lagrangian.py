"""Focused checks for the src-only square-bar finite-torsion benchmark."""

from pathlib import Path
from dataclasses import fields
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmark" / "twist_updated_lagrangian"
TEST_MESH = CASE / "msh" / "twist_tet4_uniform_3x3x5.msh"
sys.path.insert(0, str(CASE))
sys.path.insert(0, str(CASE / "main"))
sys.path.insert(0, str(ROOT / "src"))

import run_twist as twist  # noqa: E402
import find_twist_limits as limits  # noqa: E402
from assemble import UpdatedLagrangianRKPMAssembler  # noqa: E402
from export_twist_vtk_series import (  # noqa: E402
    export_vtk_series,
    load_load_step_fields,
    save_load_step_fields,
)
from solvers import PardisoLinearSystemSolver  # noqa: E402


class TestTwistSrcFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = twist.CaseConfig(
            mesh_path=TEST_MESH,
            method="NIRKPM",
            boundary_enforcement="penalty",
            assembly_backend="taichi_cpu",
            write_load_step_vtk=False,
        )
        cls.setup = twist.build_setup(cls.config)

    def test_gmsh_model_and_centered_cells(self):
        disc = self.setup.discretization
        self.assertEqual(disc.grid_shape, (3, 3, 5))
        self.assertEqual(self.setup.model.number_of_nodes, 45)
        self.assertEqual(len(disc.geometry.cells), 1)
        self.assertEqual(disc.geometry.cells[0].cell_type, "tetra")
        self.assertEqual(disc.geometry.cells[0].connectivity.shape, (96, 4))
        self.assertAlmostEqual(float(np.sum(disc.integration.volumes)), 6.0)
        np.testing.assert_allclose(
            disc.integration.first_moments, 0.0, atol=1.0e-15)
        self.assertTrue(np.all(disc.integration.volumes > 0.0))

    def test_rkpm_reproduces_linear_fields_and_derivatives(self):
        errors = self.setup.approx_ip.diagnostics
        self.assertLess(errors.partition, 1.0e-12)
        self.assertLess(errors.linear, 1.0e-12)
        self.assertLess(errors.gradient, 1.0e-11)
        self.assertLess(errors.constant_hessian, 1.0e-11)
        self.assertLess(errors.linear_hessian, 1.0e-10)

    def test_boundary_conditions_are_owned_by_typed_model(self):
        conditions = self.setup.model.boundary_conditions
        self.assertEqual([item.node_set for item in conditions], ["z_min", "z_max"])
        self.assertEqual([item.components for item in conditions], [(0, 1, 2)] * 2)
        self.assertEqual(
            self.setup.constraints.penalty_constraints.matrix.shape,
            (54, 135),
        )

    def test_full_turn_and_quarter_turn_targets(self):
        full = twist.top_target_displacement(self.setup.model, 1.0)
        self.assertAlmostEqual(twist.TWIST_RADIANS, 2.0 * np.pi)
        self.assertLess(float(np.max(np.abs(full))), 1.0e-12)
        quarter = twist.top_target_displacement(self.setup.model, 0.25)
        top = self.setup.model.node_sets["z_max"]
        rotated = self.setup.model.nodes[top, :2] + quarter[:, :2]
        expected = np.column_stack((
            -self.setup.model.nodes[top, 1],
            self.setup.model.nodes[top, 0],
        ))
        np.testing.assert_allclose(rotated, expected, atol=1.0e-12)
        values = self.setup.constraints.penalty_constraints.target(0.25)
        np.testing.assert_allclose(
            values[self.setup.bottom_row_count:].reshape(-1, 3), quarter)

    def test_reference_state_assembles_with_taichi(self):
        self.assertEqual(self.setup.assembler.assembly_backend_used, "taichi_cpu")
        state = self.setup.assembler.assemble(
            np.zeros((self.setup.model.number_of_nodes, 3)),
            need_tangent=True,
        )
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-10)
        self.assertEqual(state.tangent.shape, (135, 135))
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)

    def test_taichi_decoupled_material_matches_reference_backend(self):
        reference = UpdatedLagrangianRKPMAssembler(
            self.setup.model,
            self.setup.approx_ip,
            self.setup.material,
            stabilization_mode="none",
            stabilization_scale=0.0,
            assembly_backend="python",
        )
        displacement = self.setup.model.nodes @ np.array([
            [0.005, 0.002, 0.0],
            [-0.001, -0.003, 0.001],
            [0.0, 0.0, 0.002],
        ]).T
        expected = reference.assemble(displacement, need_tangent=True)
        actual = self.setup.assembler.assemble(displacement, need_tangent=True)
        np.testing.assert_allclose(
            actual.residual, expected.residual, rtol=2.0e-11, atol=2.0e-8)
        np.testing.assert_allclose(
            actual.tangent.toarray(), expected.tangent.toarray(),
            rtol=2.0e-11, atol=2.0e-7)
        self.assertAlmostEqual(
            actual.minimum_jacobian, expected.minimum_jacobian, places=12)

    def test_stabilized_decoupled_tangent_stays_in_taichi(self):
        displacement = self.setup.model.nodes @ np.array([
            [0.005, 0.002, 0.0],
            [-0.001, -0.003, 0.001],
            [0.0, 0.0, 0.002],
        ]).T
        for mode in ("full", "isochoric"):
            with self.subTest(mode=mode):
                reference = UpdatedLagrangianRKPMAssembler(
                    self.setup.model,
                    self.setup.approx_ip,
                    self.setup.material,
                    stabilization_mode=mode,
                    stabilization_scale=1.0,
                    assembly_backend="python",
                )
                taichi = UpdatedLagrangianRKPMAssembler(
                    self.setup.model,
                    self.setup.approx_ip,
                    self.setup.material,
                    stabilization_mode=mode,
                    stabilization_scale=1.0,
                    assembly_backend="taichi_cpu",
                )
                expected = reference.assemble(displacement, need_tangent=True)
                with mock.patch.object(
                        taichi, "_assemble_reference",
                        side_effect=AssertionError(
                            "stabilized twist tangent fell back")):
                    actual = taichi.assemble(displacement, need_tangent=True)
                np.testing.assert_allclose(
                    actual.residual, expected.residual,
                    rtol=2.0e-11, atol=2.0e-8)
                np.testing.assert_allclose(
                    actual.tangent.toarray(), expected.tangent.toarray(),
                    rtol=2.0e-8, atol=2.0e-5)
                self.assertAlmostEqual(
                    actual.minimum_jacobian,
                    expected.minimum_jacobian, places=12)

    def test_pardiso_is_the_mandatory_linear_solver(self):
        self.assertIsInstance(twist.build_linear_solver(), PardisoLinearSystemSolver)
        with self.assertRaisesRegex(ValueError, "requires a Taichi backend"):
            twist.CaseConfig(mesh_path=TEST_MESH, assembly_backend="python")

    def test_case_configuration_uses_mesh_path_only(self):
        names = {field.name for field in fields(twist.CaseConfig)}
        self.assertIn("mesh_path", names)
        self.assertTrue({"nx", "ny", "nz"}.isdisjoint(names))
        self.assertEqual(self.config.mesh_path, TEST_MESH.resolve())

    def test_unstructured_gmsh_mesh_uses_element_nodal_cells(self):
        try:
            from benchmark.twist_updated_lagrangian.generate_mesh.generate_twist_grid import (
                generate_mesh,
            )
        except ModuleNotFoundError as error:
            self.skipTest(f"optional Gmsh dependency is unavailable: {error}")
        with tempfile.TemporaryDirectory() as directory:
            mesh_path = generate_mesh(
                Path(directory)/"twist_tet4_nonuniform_3x3x5.msh",
                (3, 3, 5), "tet4", "nonuniform")
            disc = twist.import_mesh(mesh_path)

        self.assertFalse(disc.is_structured)
        self.assertIsNone(disc.grid_shape)
        self.assertIsNone(disc.grid_indices)
        self.assertEqual(len(disc.geometry.cells), 1)
        self.assertEqual(disc.geometry.cells[0].cell_type, "tetra")
        self.assertAlmostEqual(float(np.sum(disc.integration.volumes)), 6.0)
        self.assertTrue(np.all(disc.integration.volumes > 0.0))
        np.testing.assert_allclose(disc.integration.first_moments, 0.0)
        self.assertGreater(len(disc.geometry.point_sets["z_min"]), 0)
        self.assertGreater(len(disc.geometry.point_sets["z_max"]), 0)

    def test_limit_search_stops_after_minimum_increment_failure(self):
        options = limits.LimitSearchOptions(
            initial_increment_degrees=0.25,
            maximum_increment_degrees=0.25,
            minimum_increment_degrees=0.25,
            write_vtu=False,
        )
        config = twist.CaseConfig(
            mesh_path=TEST_MESH,
            method="NIRKPM",
            twist_radians=np.radians(limits.REFERENCE_ANGLE_DEGREES),
            write_load_step_vtk=False,
        )

        def fail_segment(*_):
            raise RuntimeError("synthetic nonconvergence")

        result = limits.search_method_limit(
            config, options, segment_solver=fail_segment)
        self.assertEqual(result.status, "limit_found")
        self.assertEqual(result.last_converged_angle_degrees, 0.0)
        self.assertEqual(result.first_failed_angle_degrees, 0.25)
        self.assertEqual(result.angular_uncertainty_degrees, 0.25)
        self.assertEqual(result.rejected_trials, 1)
        self.assertEqual(result.failure_category, "newton")
        self.assertEqual(result.trials[0].failure_category, "newton")
        self.assertIn("synthetic nonconvergence", result.failure_reason)
        with tempfile.TemporaryDirectory() as directory:
            folder = limits.save_limit_result(
                result, options, Path(directory))
            summary = json.loads(
                (folder/"limit_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["mesh_layout"], "structured")
        self.assertEqual(summary["grid_nx_ny_nz"], [3, 3, 5])
        self.assertEqual(summary["nodes"], 45)
        self.assertEqual(summary["failure_counts"], {"newton": 1})
        self.assertEqual(summary["adaptive_policy"]["easy_correction_limit"], 5)

    def test_limit_trial_allows_angles_beyond_reference_rotation(self):
        options = limits.LimitSearchOptions(write_vtu=False)
        calls = []

        def fail_segment(trial_setup, _guess, start_factor, target_factor):
            calls.append((
                np.degrees(trial_setup.config.twist_radians),
                start_factor,
                target_factor,
            ))
            raise RuntimeError("synthetic nonconvergence")

        attempt = limits.run_trial(
            self.setup,
            np.zeros_like(self.setup.model.nodes),
            900.0,
            900.25,
            options,
            1,
            fail_segment,
        )

        self.assertFalse(attempt.record.accepted)
        np.testing.assert_allclose(
            calls,
            [[900.25, 900.0 / 900.25, 1.0]],
        )

    def test_limit_trial_does_not_misclassify_configuration_errors(self):
        options = limits.LimitSearchOptions(write_vtu=False)

        def invalid_segment(*_):
            raise ValueError("invalid load-factor parameterization")

        with self.assertRaisesRegex(ValueError, "invalid load-factor"):
            limits.run_trial(
                self.setup,
                np.zeros_like(self.setup.model.nodes),
                360.0,
                360.25,
                options,
                1,
                invalid_segment,
            )

    def test_limit_search_can_cross_the_former_angle_cap(self):
        options = limits.LimitSearchOptions(
            initial_increment_degrees=250.0,
            maximum_increment_degrees=250.0,
            minimum_increment_degrees=250.0,
            write_vtu=False,
        )

        def fake_trial(
                setup, _guess, angle, trial_angle, _options,
                trial_number, _segment_solver):
            if trial_angle > 1000.0:
                return limits.TrialAttempt(limits.TrialRecord(
                    trial=trial_number,
                    start_angle_degrees=angle,
                    target_angle_degrees=trial_angle,
                    increment_degrees=trial_angle-angle,
                    accepted=False,
                    failure_category="newton",
                    reason="synthetic limit",
                ))
            iteration = twist.ULNewtonIteration(
                load_step=1,
                load_factor=1.0,
                iteration=1,
                residual_norm=0.0,
                relative_residual=0.0,
                increment_norm=0.0,
                step_length=1.0,
                minimum_jacobian=1.0,
            )
            result = limits.ULNewtonResult(
                np.full_like(setup.model.nodes, trial_angle),
                (iteration,),
            )
            return limits.TrialAttempt(
                limits.TrialRecord(
                    trial=trial_number,
                    start_angle_degrees=angle,
                    target_angle_degrees=trial_angle,
                    increment_degrees=trial_angle-angle,
                    accepted=True,
                    relative_residual=0.0,
                    minimum_jacobian=1.0,
                    maximum_jacobian=1.0,
                    newton_iterations=1,
                    newton_corrections=1,
                    minimum_line_search_step=1.0,
                ),
                result,
            )

        implementation = sys.modules[limits.search_method_limit.__module__]
        with mock.patch.object(implementation, "run_trial", fake_trial):
            result = limits.search_method_limit(self.config, options)

        self.assertEqual(result.status, "limit_found")
        self.assertEqual(result.last_converged_angle_degrees, 1000.0)
        self.assertEqual(result.first_failed_angle_degrees, 1250.0)
        self.assertGreater(result.states[-1].load_factor, 1.0)

    def test_limit_search_effort_policy_and_default_boundary(self):
        options = limits.LimitSearchOptions()
        self.assertEqual(options.initial_increment_degrees, 0.25)
        self.assertEqual(
            limits.argument_parser().parse_args([]).boundary_enforcement,
            "direct")

        def effort(corrections, minimum_step):
            return limits.NewtonEffort(
                corrections=corrections,
                minimum_step_length=minimum_step,
                backtracks=int(minimum_step < 1.0))

        self.assertEqual(
            limits.classify_accepted_step(effort(5, 0.5), options),
            ("easy", 1.25))
        self.assertEqual(
            limits.classify_accepted_step(effort(8, 0.25), options),
            ("moderate", 1.0))
        self.assertEqual(
            limits.classify_accepted_step(effort(11, 0.0625), options),
            ("difficult", 0.75))
        self.assertEqual(
            limits.next_accepted_increment(0.25, effort(3, 1.0), None, options),
            ("easy", 0.3125))
        self.assertEqual(
            limits.next_accepted_increment(0.25, effort(3, 1.0), 0.5, options),
            ("easy", 0.25))
        self.assertEqual(
            limits.TrialFailure("boundary_accuracy", "boundary").category,
            "boundary_accuracy")
        self.assertEqual(limits.TrialFailure("jacobian", "J").category,
                         "jacobian")

    def test_stabilized_rotation_uses_taichi_and_pardiso_end_to_end(self):
        config = twist.CaseConfig(
            mesh_path=TEST_MESH,
            method="NSRKPMDEV",
            boundary_enforcement="penalty",
            twist_radians=np.radians(0.1),
            load_steps=1,
            initial_load_increment=1.0,
            maximum_load_increment=1.0,
            max_iterations=15,
            residual_tolerance=1.0e-8,
            write_load_step_vtk=False,
        )
        result = twist.run_case(config)
        self.assertEqual(result.setup.assembler.assembly_backend_used, "taichi_cpu")
        self.assertEqual(result.accepted_steps, 1)
        self.assertEqual(result.rejected_steps, 0)
        self.assertLess(result.history[-1].relative_residual, 1.0e-8)
        self.assertGreater(float(np.min(result.J)), 0.0)
        top = result.setup.model.node_sets["z_max"]
        target = twist.top_target_displacement(
            result.setup.model, 1.0, config.twist_radians)
        self.assertLess(float(np.max(np.abs(result.u_node[top] - target))), 2.0e-8)

    def test_result_writer_uses_compact_fields_and_common_vtu(self):
        count = self.setup.model.number_of_nodes
        zeros = np.zeros((count, 3))
        result = twist.CaseResult(
            config=self.config,
            setup=self.setup,
            u=zeros,
            u_node=zeros,
            u_ip=zeros,
            J=np.ones(count),
            sigma=np.zeros((count, 3, 3)),
            pressure=np.zeros(count),
            energy_density=np.zeros(count),
            history=(),
            load_states=(),
            accepted_steps=0,
            rejected_steps=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = twist.save_case_result(result, Path(directory))
            self.assertTrue((folder / "fields.npz").is_file())
            self.assertTrue((folder / "newton_history.csv").is_file())
            vtu = (folder / "displacement_pressure_fields.vtu").read_text(
                encoding="ascii")
            summary = json.loads((folder / "summary.json").read_text())
        self.assertIn('type="UnstructuredGrid"', vtu)
        self.assertIn('Name="displacement"', vtu)
        self.assertEqual(summary["framework"], "src-only")
        self.assertEqual(summary["assembly_backend"], "taichi_cpu")
        self.assertEqual(summary["linear_solver"], "PardisoLinearSystemSolver")
        self.assertEqual(summary["mesh"], str(TEST_MESH.resolve()))

    def test_load_step_archive_and_vtu_series(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            np.savetxt(folder / "nodes_mm.txt", self.setup.model.nodes)
            factors = np.array([0.0, 0.25])
            displacement = np.zeros((2, self.setup.model.number_of_nodes, 3))
            displacement[1, :, 2] = 0.1 * self.setup.model.nodes[:, 2]
            pressure = np.zeros((2, self.setup.model.number_of_nodes))
            pressure[1] = np.linspace(-2.0, 3.0, self.setup.model.number_of_nodes)
            stress = np.zeros((2, self.setup.model.number_of_nodes, 6))
            stress[1, :, :3] = -pressure[1, :, None]
            save_load_step_fields(folder, factors, displacement, pressure, stress)
            stale = folder / "vtk_load_steps" / "twist_9999.vtu"
            stale.parent.mkdir()
            stale.write_text("stale", encoding="ascii")
            loaded = load_load_step_fields(folder)
            np.testing.assert_allclose(loaded[1], factors)
            np.testing.assert_allclose(loaded[2], displacement)
            pvd = export_vtk_series(folder, twist_degrees=180.0)
            frames = list((folder / "vtk_load_steps").glob("twist_*.vtu"))
            self.assertTrue(pvd.is_file())
            self.assertEqual(len(frames), 2)
            self.assertFalse(stale.exists())
            vtu_text = (folder / "vtk_load_steps" / "twist_0001.vtu").read_text()
            self.assertIn('Name="displacement"', vtu_text)
            self.assertIn('Name="hydrostatic_pressure"', vtu_text)
            self.assertIn('timestep="4.500000000000000e+01"', pvd.read_text())

    def test_active_case_has_no_old_solver_dependency(self):
        forbidden = (
            "rkpm3d_common",
            "incompressible-block-3d",
            "updated_lagrangian_from_centered_geometry",
            "from updated_lagrangian import",
            "create_structured_box",
        )
        active = (
            CASE / "main" / "run_twist.py",
            CASE / "main" / "find_twist_limits.py",
            CASE / "export_twist_vtk_series.py",
        )
        source = "\n".join(path.read_text(encoding="utf-8") for path in active)
        for name in forbidden:
            self.assertNotIn(name, source)
        self.assertFalse(hasattr(twist, "TwistGeometry"))


if __name__ == "__main__":
    unittest.main()
