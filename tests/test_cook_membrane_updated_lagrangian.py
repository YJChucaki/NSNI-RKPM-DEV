from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/"benchmark"/"cook_membrane_updated_lagrangian"
sys.path.insert(0, str(CASE/"main"))
sys.path.insert(0, str(ROOT/"src"))

import run_cook_membrane as cook  # noqa: E402


class TestCookMembraneSrcFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = cook.CaseConfig(
            mesh_path=CASE/"msh"/"cook_quad4_uniform_5.msh",
            method="NSRKPMDEV",
            traction=0.01,
            boundary_enforcement="direct",
            assembly_backend="python",
            load_steps=1,
            initial_load_increment=0.5,
            maximum_load_increment=0.5,
            max_iterations=20,
            residual_tolerance=1.0e-9,
        )
        cls.setup = cook.build_setup(cls.config)

    def test_reference_map_and_centered_cells(self):
        mapped = cook.map_reference_coordinates(
            np.array([0.0, 1.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0, 1.0]))
        np.testing.assert_allclose(mapped, np.array([
            [0.0, 0.0], [48.0, 44.0], [48.0, 60.0], [0.0, 44.0]]))
        disc = self.setup.disc
        self.assertEqual((disc.nx, disc.ny), (4, 4))
        self.assertEqual(self.setup.model.number_of_nodes, 25)
        self.assertEqual(self.setup.model.cells[0].cell_type, "quad")
        self.assertEqual(self.setup.model.cells[0].connectivity.shape, (16, 4))
        self.assertAlmostEqual(float(np.sum(disc.integration.volumes)), 1440.0)
        np.testing.assert_allclose(
            disc.integration.first_moments, 0.0, atol=1.0e-14)
        for moment in disc.integration.second_moments:
            self.assertGreaterEqual(
                float(np.min(np.linalg.eigvalsh(moment))), -1.0e-12)

    def test_rkpm_reproduction_at_cell_centroids(self):
        diagnostics = self.setup.approx_ip.diagnostics
        self.assertLess(diagnostics.partition, 1.0e-11)
        self.assertLess(diagnostics.linear, 1.0e-10)
        self.assertLess(diagnostics.gradient, 1.0e-10)
        self.assertLess(diagnostics.constant_hessian, 1.0e-10)

    def test_boundary_conditions_and_load_are_typed(self):
        conditions = self.setup.model.boundary_conditions
        self.assertEqual([item.node_set for item in conditions], ["left"])
        self.assertEqual(self.setup.constraints.fixed_dofs.size, 10)
        self.assertEqual(self.setup.constraints.free_dofs.size, 40)
        self.assertAlmostEqual(self.setup.loaded_length, 16.0)
        force = self.setup.f_unit.reshape(-1, 2)
        np.testing.assert_allclose(np.sum(force, axis=0), [0.0, 16.0])

    def test_reference_configuration_is_equilibrated_without_load(self):
        state = self.setup.assembler.assemble(
            np.zeros((self.setup.model.number_of_nodes, 2)), need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-10)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)
        self.assertEqual(state.tangent.shape, (50, 50))

    def test_affine_field_recovery(self):
        X = self.setup.model.nodes
        gradient = np.array(((0.002, 0.001), (-0.001, -0.002)))
        translation = np.array((0.1, -0.2))
        coefficients = X@gradient.T+translation
        u_node, _, jacobian, _, _ = cook.recover_state(
            self.setup, coefficients)
        np.testing.assert_allclose(u_node, coefficients, atol=1.0e-12)
        np.testing.assert_allclose(
            jacobian, np.linalg.det(np.eye(2)+gradient), atol=1.0e-12)

    def test_nonzero_load_uses_src_newton_continuation(self):
        result = cook.run_case(self.config, self.setup)
        self.assertGreaterEqual(result.accepted_steps, 2)
        self.assertEqual(result.rejected_steps, 0)
        self.assertLess(result.history[-1].relative_residual, 1.0e-9)
        self.assertGreater(result.tip_vertical_displacement, 0.0)
        self.assertGreater(float(np.min(result.J)), 0.0)

    def test_result_writer_uses_compact_fields_and_common_vtk(self):
        n = self.setup.model.number_of_nodes
        result = cook.CaseResult(
            config=self.config,
            setup=self.setup,
            u=np.zeros((n, 2)),
            u_node=np.zeros((n, 2)),
            u_ip=np.zeros((n, 2)),
            J=np.ones(n),
            stress=np.zeros((n, 3, 3)),
            pressure=np.zeros(n),
            history=(),
            accepted_steps=0,
            rejected_steps=0,
        )
        with tempfile.TemporaryDirectory() as directory:
            folder = cook.save_case_result(result, Path(directory))
            self.assertTrue((folder/"fields.npz").is_file())
            self.assertTrue((folder/"newton_history.csv").is_file())
            vtk = (folder/"displacement_pressure_fields.vtk").read_text()
            summary = json.loads((folder/"summary.json").read_text())
        self.assertIn("VECTORS displacement", vtk)
        self.assertIn("SCALARS hydrostatic_pressure", vtk)
        self.assertEqual(summary["framework"], "src-only")
        self.assertEqual(summary["basis_order"], 2)
        self.assertEqual(summary["horizon_factor"], 3.0)
        self.assertEqual(
            summary["formulation"],
            "updated_lagrangian_spatial_2d_plane_strain")
        self.assertEqual(summary["grid_nx_ny"], [4, 4])
        self.assertEqual(summary["stabilization_mode"], "isochoric")
        self.assertTrue(folder.name.endswith("-direct-basis-p2"))

    def test_basis_orders_use_distinct_result_folders(self):
        quadratic = cook.CaseResult(
            config=self.config, setup=self.setup,
            u=np.empty((0, 2)), u_node=np.empty((0, 2)),
            u_ip=np.empty((0, 2)), J=np.empty(0),
            stress=np.empty((0, 3, 3)), pressure=np.empty(0),
            history=(), accepted_steps=0, rejected_steps=0)
        linear_config = cook.replace(self.config, basis_order=1)
        linear = cook.replace(quadratic, config=linear_config)
        self.assertNotEqual(
            cook.result_folder_name(linear),
            cook.result_folder_name(quadratic))
        self.assertTrue(cook.result_folder_name(linear).endswith("-basis-p1"))

    def test_active_case_code_has_no_legacy_adapter_dependency(self):
        active = (
            CASE/"run_cook_membrane_ul.py",
            CASE/"main"/"run_cook_membrane.py",
            CASE/"generate_mesh"/"generate_cook_grid.py",
            CASE/"plot"/"plot_nodes.py",
            CASE/"plot"/"plot_results.py",
            CASE/"plot"/"summarize_results.py",
        )
        source = "\n".join(path.read_text(encoding="utf-8") for path in active)
        self.assertNotIn("approximation.meshfree.nsrkpmdev", source)
        self.assertNotIn("updated_lagrangian_from_centered_geometry", source)


if __name__ == "__main__":
    unittest.main()
