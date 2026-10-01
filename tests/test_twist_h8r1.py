"""Integration checks for the HEX8 H8R1 twist entry point."""

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT/"benchmark"/"twist_updated_lagrangian"/"main"
sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(ROOT/"src"))

import run_twist_H8R1 as twist  # noqa: E402


class TestTwistH8R1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = twist.CaseConfig(write_load_step_vtk=False)
        cls.setup = twist.build_setup(cls.config)

    def test_default_mesh_and_selective_rules(self):
        self.assertEqual(self.setup.discretization.grid_shape, (5, 5, 30))
        self.assertEqual(self.setup.model.number_of_nodes, 750)
        self.assertEqual(self.setup.assembler.element_count, 464)
        self.assertTrue(all(
            block.cell_type == "hexahedron"
            for block in self.setup.discretization.geometry.cells))
        self.assertTrue(all(
            cell.points.shape[0] == 8
            for cell in self.setup.discretization.full_integration.cells))
        self.assertTrue(all(
            cell.points.shape[0] == 1
            for cell in self.setup.discretization.center_integration.cells))

    def test_reference_state_and_boundary_targets(self):
        state = self.setup.assembler.assemble(
            np.zeros((self.setup.model.number_of_nodes, 3)))
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-10)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)
        fixed = self.setup.constraints.fixed_dofs
        values = twist.common.direct_prescribed_values(
            self.setup.model, fixed, 0.25, self.config.twist_radians)
        vector = np.zeros(self.setup.assembler.num_dofs)
        vector[fixed] = values
        top = self.setup.model.node_sets["z_max"]
        expected = twist.common.top_target_displacement(
            self.setup.model, 0.25, self.config.twist_radians)
        np.testing.assert_allclose(vector.reshape(-1, 3)[top], expected)

    def test_penalty_constraints_use_the_same_nodal_targets(self):
        setup = twist.build_setup(twist.CaseConfig(
            boundary_enforcement="penalty", write_load_step_vtk=False))
        penalty = setup.constraints.penalty
        self.assertEqual(
            penalty.matrix.shape, (150, setup.assembler.num_dofs))
        fixed = np.flatnonzero(np.asarray(penalty.matrix.sum(axis=0)).ravel())
        expected = twist.common.direct_prescribed_values(
            setup.model, fixed, 0.25, setup.config.twist_radians)
        np.testing.assert_allclose(penalty.target(0.25), expected)

    def test_fem_cli_has_only_effective_controls(self):
        from dataclasses import fields
        options = {f.name for f in fields(twist.CaseConfig)}
        self.assertFalse(options & {"horizon_factor", "stabilization_scale",
                                   "higher_tangent_step",
                                   "assembly_chunk_size"})
        self.assertIn("assembly_threads", options)
        self.assertIn("linear_solver_threads", options)
        config = twist.config_from_arguments(twist.argument_parser().parse_args([]))
        self.assertEqual(config.shear_modulus, twist.common.SHEAR_MODULUS)
        self.assertEqual(config.residual_tolerance, twist.common.RESIDUAL_TOLERANCE)

    def test_direct_and_penalty_solve_and_shared_output(self):
        import json
        import tempfile
        from unittest.mock import patch
        from preprocessing import create_structured_hex8_mesh
        from twist_geometry import __name__ as geometry_module
        mesh = create_structured_hex8_mesh(twist.common.LOWER, twist.common.UPPER, (2,2,4))
        results = []
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("direct", "penalty"):
                config = twist.CaseConfig(
                    boundary_enforcement=mode, twist_radians=np.radians(.1),
                    load_steps=1, maximum_load_increment=1.,
                    output_root=Path(directory), write_load_step_vtk=True)
                with patch(geometry_module+".read_msh", return_value=mesh):
                    setup = twist.build_setup(config)
                result = twist.run_case(config, setup)
                results.append(result)
                top = setup.model.node_sets["z_max"]
                expected = twist.common.top_target_displacement(setup.model, 1., config.twist_radians)
                np.testing.assert_allclose(result.coefficients[top], expected, atol=1.e-8)
                self.assertEqual(result.accepted_steps, 1)
            np.testing.assert_allclose(results[0].coefficients, results[1].coefficients, atol=1.e-8)
            folder = twist.save_case_result(results[0])
            summary = json.loads((folder/"summary.json").read_text())
            self.assertEqual(summary["method"], "H8R1")
            self.assertEqual(summary["formulation"], "finite_strain_reference_3d")
            self.assertGreater(summary["strain_energy_n_mm"], 0.)
            self.assertTrue((folder/"vtk_load_steps"/"twist_series.pvd").is_file())


if __name__ == "__main__":
    unittest.main()
