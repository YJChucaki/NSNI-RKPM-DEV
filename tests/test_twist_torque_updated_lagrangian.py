"""Regression checks for the torque-controlled finite-torsion benchmark."""

from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmark" / "twist_updated_lagrangian"
MAIN = CASE / "main"
TEST_MESH = CASE / "msh" / "twist_tet4_uniform_3x3x5.msh"
sys.path[:0] = [str(CASE), str(MAIN), str(ROOT / "src")]

import run_twist_torque as torque  # noqa: E402
from solvers import (  # noqa: E402
    KrylovLinearSystemSolver,
    LinearSystemSolver,
    PardisoLinearSystemSolver,
)


class TestTwistTorqueBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = torque.TorqueCaseConfig(
            mesh_path=TEST_MESH,
            method="NIRKPM",
            write_load_step_vtk=False,
        )
        cls.setup = torque.build_torque_setup(cls.config)

    def test_boundary_and_unit_torque_physics(self):
        condition = self.setup.model.boundary_conditions[0]
        self.assertEqual(condition.node_set, "z_min")
        self.assertEqual(condition.components, (0, 1, 2))
        self.assertAlmostEqual(self.setup.top_area, 1.0)
        np.testing.assert_allclose(
            self.setup.unit_torque_net_force_xy, 0.0, atol=1.0e-14)
        self.assertAlmostEqual(self.setup.unit_reference_torque, 1.0)

    def test_default_boundary_enforcement_is_direct(self):
        self.assertEqual(
            torque.TorqueCalculationScheme().boundary_enforcement, "direct")
        self.assertEqual(
            torque.argument_parser().parse_args(()).boundary_enforcement,
            "direct")
        self.assertIsNone(self.setup.constraints.penalty_constraints)
        self.assertAlmostEqual(self.setup.alpha_pen, 0.0)
        bottom = self.setup.model.node_sets["z_min"]
        fixed = self.setup.constraints.fixed_dofs
        self.assertEqual(fixed.size, 3*bottom.size)
        expected = np.sort(
            (3*bottom[:, None] + np.arange(3)[None, :]).ravel())
        np.testing.assert_array_equal(fixed, expected)
        np.testing.assert_allclose(
            self.setup.constraints.prescribed_values, 0.0)

    def test_penalty_enforcement_remains_available(self):
        config = torque.TorqueCaseConfig(
            mesh_path=TEST_MESH,
            method="NIRKPM",
            scheme=torque.TorqueCalculationScheme(
                boundary_enforcement="rkpm_penalty"),
            write_load_step_vtk=False,
        )
        setup = torque.build_torque_setup(config)
        self.assertIsNotNone(setup.constraints.penalty_constraints)
        self.assertGreater(setup.alpha_pen, 0.0)
        self.assertEqual(setup.constraints.fixed_dofs.size, 0)
        with self.assertRaises(ValueError):
            torque.TorqueCalculationScheme(boundary_enforcement="lagrange")

    def test_selected_basis_order_and_horizon_reach_rkpm(self):
        config = torque.TorqueCaseConfig(
            mesh_path=TEST_MESH,
            method="NIRKPM",
            basis_order=2,
            horizon_factor=2.5,
            write_load_step_vtk=False,
        )
        setup = torque.build_torque_setup(config)
        self.assertEqual(setup.config.basis_order, 2)
        self.assertAlmostEqual(setup.config.horizon_factor, 2.5)
        self.assertLess(setup.approx_ip.diagnostics.partition, 1.0e-10)
        self.assertLess(setup.approx_ip.diagnostics.linear, 1.0e-10)

    def test_basis_and_horizon_command_line_overrides(self):
        arguments = torque.argument_parser().parse_args((
            "--mesh", str(TEST_MESH),
            "--basis-order", "2",
            "--horizon-factor", "2.5",
        ))
        config = torque.config_from_arguments(arguments)
        self.assertEqual(config.basis_order, 2)
        self.assertAlmostEqual(config.horizon_factor, 2.5)

        with self.assertRaises(ValueError):
            torque.TorqueCaseConfig(mesh_path=TEST_MESH, basis_order=3)

    def test_command_line_runs_all_methods_by_default(self):
        arguments = torque.argument_parser().parse_args(())
        self.assertEqual(
            torque.selected_methods(arguments), torque.METHODS)
        self.assertEqual(torque.selected_meshes(arguments), torque.MESH_FILES)
        self.assertEqual(
            torque.selected_torques(arguments), torque.TORQUES_N_MM)

        arguments = torque.argument_parser().parse_args((
            "--method", "NSRKPM", "--mesh", str(TEST_MESH),
            "--torque", "12.5",
        ))
        self.assertEqual(torque.selected_methods(arguments), ("NSRKPM",))
        self.assertEqual(torque.selected_meshes(arguments), (TEST_MESH,))
        self.assertEqual(torque.selected_torques(arguments), (12.5,))

    def test_nonlinear_residual_is_written_to_terminal(self):
        residual = torque.ULNewtonResidual(
            load_step=1,
            load_factor=0.1,
            iteration=2,
            residual_norm=3.0e-5,
            relative_residual=4.0e-6,
            minimum_jacobian=0.99,
            converged=False,
        )
        with mock.patch.object(torque, "terminal_log") as log:
            torque.log_step_residual(
                "NIRKPM", 3, 1, "newton", residual)
        line = log.call_args.args[0]
        self.assertIn("[residual][NIRKPM][newton]", line)
        self.assertIn("load_step=3", line)
        self.assertIn("iteration=2", line)
        self.assertIn("relative=4.000000e-06", line)

    def test_rigid_top_rotation_is_recovered(self):
        top = self.setup.model.node_sets["z_max"]
        reference_xy = (
            self.setup.model.nodes[top, :2] - self.setup.top_centroid_xy)
        for degrees in (30.0, 90.0, 180.0):
            angle = np.radians(degrees)
            rotation = np.array((
                (np.cos(angle), np.sin(angle)),
                (-np.sin(angle), np.cos(angle)),
            ))
            current_xy = reference_xy @ rotation + self.setup.top_centroid_xy
            u_node = np.zeros_like(self.setup.model.nodes)
            u_node[top, :2] = current_xy - self.setup.model.nodes[top, :2]
            measured = torque.top_twist_radians(
                self.setup, np.zeros_like(u_node), u_node)
            self.assertAlmostEqual(np.degrees(measured), degrees)

    def test_linear_solver_selection(self):
        expected = {
            "pardiso": PardisoLinearSystemSolver,
            "scipy_direct": LinearSystemSolver,
            "minres": KrylovLinearSystemSolver,
        }
        for name, solver_type in expected.items():
            with self.subTest(name=name):
                config = torque.TorqueCaseConfig(
                    mesh_path=TEST_MESH,
                    torque_mode="dead" if name == "minres" else "follower",
                    scheme=torque.TorqueCalculationScheme(linear_solver=name),
                )
                self.assertIsInstance(
                    torque.build_torque_linear_solver(config), solver_type)

    def test_follower_force_angle_derivative(self):
        angle = 0.37
        epsilon = 1.0e-7
        analytic = torque.unit_torque_force_angle_derivative(
            self.setup, angle)
        finite_difference = (
            torque.unit_torque_force(self.setup, angle+epsilon)
            - torque.unit_torque_force(self.setup, angle-epsilon)
        )/(2.0*epsilon)
        np.testing.assert_allclose(analytic, finite_difference, rtol=1.0e-8,
                                   atol=1.0e-9)

    def test_top_twist_coefficient_gradient(self):
        coefficients = np.zeros((self.setup.model.number_of_nodes, 3))
        angle, gradient = torque.top_twist_radians_with_coefficient_gradient(
            self.setup, coefficients)
        direction = np.linspace(-0.4, 0.6, gradient.size)
        direction /= np.linalg.norm(direction)
        epsilon = 1.0e-6
        plus = torque.top_twist_radians(
            self.setup, coefficients + epsilon*direction.reshape(-1, 3))
        minus = torque.top_twist_radians(
            self.setup, coefficients - epsilon*direction.reshape(-1, 3))
        self.assertAlmostEqual(angle, 0.0)
        self.assertAlmostEqual(
            float(gradient @ direction), (plus-minus)/(2.0*epsilon), places=7)

    def test_follower_force_tangent_matches_finite_difference(self):
        load = torque.TorqueFollowerLoad(self.setup)
        coefficients = np.zeros((self.setup.model.number_of_nodes, 3))
        direction = np.linspace(0.2, 1.1, coefficients.size)
        direction /= np.linalg.norm(direction)
        load_factor = 0.4
        epsilon = 1.0e-6
        state = load(coefficients, load_factor, need_tangent=True)
        plus = load(
            coefficients + epsilon*direction.reshape(-1, 3), load_factor,
            need_tangent=False).force
        minus = load(
            coefficients - epsilon*direction.reshape(-1, 3), load_factor,
            need_tangent=False).force
        np.testing.assert_allclose(
            state.tangent @ direction, (plus-minus)/(2.0*epsilon),
            rtol=2.0e-6, atol=2.0e-8)

    def test_total_follower_residual_tangent_matches_finite_difference(self):
        """Check K_int + K_penalty - K_ext at zero and a finite state."""
        config = torque.TorqueCaseConfig(
            mesh_path=TEST_MESH,
            method="NIRKPM",
            scheme=torque.TorqueCalculationScheme(
                boundary_enforcement="rkpm_penalty"),
            write_load_step_vtk=False,
        )
        setup = torque.build_torque_setup(config)
        penalty = setup.constraints.penalty_constraints
        self.assertIsNotNone(penalty)
        load = torque.TorqueFollowerLoad(setup)
        direction = np.linspace(-0.7, 0.8, setup.assembler.num_dofs)
        direction /= np.linalg.norm(direction)
        load_factor = 0.3
        epsilon = 1.0e-6

        def residual(coefficients):
            external = load(coefficients, load_factor, need_tangent=False)
            assembled = setup.assembler.assemble(
                coefficients, external_force=external.force, need_tangent=False)
            return assembled.residual + penalty.residual(
                coefficients.ravel(), load_factor)

        zero = np.zeros((setup.model.number_of_nodes, 3))
        finite = (2.0e-4*direction).reshape(-1, 3)
        for coefficients in (zero, finite):
            external = load(coefficients, load_factor, need_tangent=True)
            assembled = setup.assembler.assemble(
                coefficients, external_force=external.force, need_tangent=True)
            tangent = (
                assembled.tangent + penalty.tangent
                - external.tangent)
            plus = residual(coefficients + epsilon*direction.reshape(-1, 3))
            minus = residual(coefficients - epsilon*direction.reshape(-1, 3))
            np.testing.assert_allclose(
                tangent @ direction, (plus-minus)/(2.0*epsilon),
                rtol=2.0e-5, atol=2.0e-5)

    def test_direct_residual_tangent_matches_finite_difference(self):
        """Check K_int - K_ext on the free DOFs with direct enforcement."""
        setup = self.setup
        constraints = setup.constraints
        load = torque.TorqueFollowerLoad(setup)
        free = constraints.free_dofs
        direction = np.zeros(setup.assembler.num_dofs)
        direction[free] = np.linspace(-0.7, 0.8, free.size)
        direction /= np.linalg.norm(direction)
        load_factor = 0.3
        epsilon = 1.0e-6

        def residual(coefficients):
            external = load(coefficients, load_factor, need_tangent=False)
            assembled = setup.assembler.assemble(
                coefficients, external_force=external.force, need_tangent=False)
            return constraints.apply_residual(
                assembled.residual, coefficients.ravel(), load_factor)[free]

        zero = np.zeros((setup.model.number_of_nodes, 3))
        finite = (2.0e-4*direction).reshape(-1, 3)
        for coefficients in (zero, finite):
            coefficients = constraints.apply_prescribed_values(
                coefficients.ravel(), load_factor).reshape(-1, 3)
            external = load(coefficients, load_factor, need_tangent=True)
            assembled = setup.assembler.assemble(
                coefficients, external_force=external.force, need_tangent=True)
            tangent = constraints.apply_tangent(assembled.tangent) \
                - external.tangent
            plus = residual(coefficients + epsilon*direction.reshape(-1, 3))
            minus = residual(coefficients - epsilon*direction.reshape(-1, 3))
            np.testing.assert_allclose(
                (tangent @ direction)[free], (plus-minus)/(2.0*epsilon),
                rtol=2.0e-5, atol=2.0e-5)

    def test_follower_rejects_arc_length_and_minres(self):
        with self.assertRaisesRegex(ValueError, "only.*newton"):
            torque.TorqueCaseConfig(
                mesh_path=TEST_MESH,
                scheme=torque.TorqueCalculationScheme(
                    nonlinear_strategy="arc_length"))
        with self.assertRaisesRegex(ValueError, "MINRES"):
            torque.TorqueCaseConfig(
                mesh_path=TEST_MESH,
                scheme=torque.TorqueCalculationScheme(linear_solver="minres"))

    def test_nonlinear_strategy_dispatch(self):
        for strategy in torque.NONLINEAR_STRATEGIES:
            with self.subTest(strategy=strategy):
                scheme = torque.TorqueCalculationScheme(
                    nonlinear_strategy=strategy)
                config = SimpleNamespace(
                    scheme=scheme,
                    initial_load_increment=1.0,
                    load_steps=1,
                    max_continuation_steps=2,
                    torque_mode="dead",
                    minimum_load_increment=0.001,
                    maximum_load_increment=1.0,
                    load_increment_growth=1.3,
                    load_failure_reduction=0.5,
                    completion_tolerance=1.0e-9,
                )
                setup = SimpleNamespace(
                    config=config,
                    model=SimpleNamespace(number_of_nodes=1),
                    assembler=SimpleNamespace(assemble=lambda *_args, **_kwargs:
                                              SimpleNamespace(
                                                  minimum_jacobian=1.0)),
                )
                solved = SimpleNamespace(
                    displacement_coefficients=np.zeros((1, 3)),
                    load_factor=1.0,
                    iterations=(),
                )
                arc = mock.Mock(return_value=solved)
                newton = mock.Mock(return_value=solved)
                with mock.patch.object(
                        torque, "solve_torque_arc_step", arc), mock.patch.object(
                        torque, "solve_torque_newton_step", newton), mock.patch.object(
                        torque, "node_displacement",
                        return_value=np.zeros((1, 3))), mock.patch.object(
                        torque, "top_twist_radians", return_value=0.0), mock.patch.object(
                        torque, "terminal_log"):
                    result = torque.continue_torque(setup)
                self.assertTrue(result[5])
                self.assertEqual(result[2][-1].load_factor, 1.0)
                self.assertEqual(arc.call_count, strategy != "newton")
                self.assertEqual(newton.call_count, strategy == "newton")

    def test_small_negative_torque_converges_with_scipy_newton(self):
        for enforcement in ("direct", "rkpm_penalty"):
            with self.subTest(boundary_enforcement=enforcement):
                with tempfile.TemporaryDirectory() as directory:
                    scheme = torque.TorqueCalculationScheme(
                        boundary_enforcement=enforcement,
                        linear_solver="scipy_direct",
                        nonlinear_strategy="newton",
                    )
                    config = torque.TorqueCaseConfig(
                        scheme=scheme,
                        mesh_path=TEST_MESH,
                        method="NIRKPM",
                        torque_n_mm=-0.01,
                        load_steps=1,
                        initial_load_increment=1.0,
                        maximum_load_increment=1.0,
                        max_iterations=12,
                        residual_tolerance=1.0e-8,
                        write_load_step_vtk=False,
                        output_root=Path(directory),
                    )
                    result = torque.run_case(config)
                    self.assertTrue(result.converged)
                    self.assertLess(
                        result.load_states[-1].twist_radians, 0.0)
                    self.assertGreater(float(np.min(result.J)), 0.99)
                    folder = torque.save_case_result(result)
                    summary = json.loads(
                        (folder / "summary.json").read_text(encoding="utf-8"))
                    self.assertEqual(
                        summary["boundary_enforcement"], enforcement)
                    self.assertIn(enforcement, folder.name)

    def test_failure_record_contains_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            config = torque.TorqueCaseConfig(
                mesh_path=TEST_MESH,
                output_root=Path(directory),
            )
            folder = torque.save_case_failure(
                config, RuntimeError("synthetic nonconvergence"))
            payload = json.loads(
                (folder / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["error_type"], "RuntimeError")
        self.assertEqual(
            payload["configuration"]["scheme"]["linear_solver"], "pardiso")


if __name__ == "__main__":
    unittest.main()
