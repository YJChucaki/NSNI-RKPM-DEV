from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"wang_punch_updated_lagrangian_half"))
sys.path.insert(0, str(ROOT/"common"))

from run_wang_punch_half_ul import (  # noqa: E402
    KAPPA,
    MU,
    WangPunchHalfUpdatedGeometry,
    boundary_specifications,
    build_boundary_penalty,
    build_punch_load,
    parallel_tasks,
    project_integration_field_to_surface_nodes,
    structured_grid_shape,
    write_case_vtk,
)
from updated_lagrangian import (  # noqa: E402
    UpdatedLagrangianRKPMAssembler,
    UpdatedLagrangianWangNeoHookean,
)


class TestWangPunchHalfUpdatedGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = WangPunchHalfUpdatedGeometry(4)
        cls.problem.setup_geometry()

    def test_half_grid_volume_and_centered_cells(self):
        self.assertEqual(self.problem.num_nodes, 3*5*3)
        self.assertAlmostEqual(
            float(np.sum(self.problem.integration_volume)), 2.0, places=13)
        np.testing.assert_allclose(
            self.problem.centered_first_moment, 0.0, atol=1.0e-15)

    def test_integration_rkpm_reproduction(self):
        self.assertLess(self.problem.integration_partition_error, 1.0e-12)
        self.assertLess(self.problem.integration_linear_reproduction_error, 1.0e-12)
        self.assertLess(self.problem.integration_gradient_reproduction_error, 1.0e-11)

    def test_structured_surface_pressure_projection(self):
        points = self.problem.integration_points
        affine_field = 2.0+3.0*points[:, 0]-4.0*points[:, 1]+5.0*points[:, 2]
        nodal_field = project_integration_field_to_surface_nodes(
            self.problem, affine_field)
        projected = self.problem.nodes.copy()
        integration_grid = points.reshape((3, 5, 3, 3))
        axes = (
            integration_grid[:, 0, 0, 0],
            integration_grid[0, :, 0, 1],
            integration_grid[0, 0, :, 2])
        for component, coordinates in enumerate(axes):
            projected[:, component] = np.clip(
                projected[:, component], coordinates[0], coordinates[-1])
        expected = (
            2.0+3.0*projected[:, 0]
            - 4.0*projected[:, 1]
            + 5.0*projected[:, 2])
        self.assertEqual(structured_grid_shape(self.problem), (3, 5, 3))
        np.testing.assert_allclose(nodal_field, expected, atol=1.0e-13)
        self.assertGreaterEqual(np.min(nodal_field), np.min(affine_field))
        self.assertLessEqual(np.max(nodal_field), np.max(affine_field))

    def test_structured_surface_tensor_projection(self):
        points = self.problem.integration_points
        affine_field = 2.0+points[:, 0]-2.0*points[:, 1]+3.0*points[:, 2]
        integration_stress = np.column_stack([
            factor*affine_field for factor in range(1, 7)])
        nodal_stress = project_integration_field_to_surface_nodes(
            self.problem, integration_stress)
        self.assertEqual(nodal_stress.shape, (self.problem.num_nodes, 6))
        np.testing.assert_allclose(
            nodal_stress,
            project_integration_field_to_surface_nodes(
                self.problem, affine_field)[:, None]*np.arange(1.0, 7.0),
            atol=1.0e-13)

    def test_common_vtk_interface_writes_punch_fields(self):
        displacement = np.column_stack((
            0.01*self.problem.nodes[:, 0],
            np.zeros(self.problem.num_nodes),
            -0.02*(self.problem.nodes[:, 2]+0.5)))
        pressure = np.linspace(1.0, 2.0, self.problem.num_nodes)
        stress = np.column_stack([
            factor*pressure for factor in range(1, 7)])
        with tempfile.TemporaryDirectory() as directory:
            output = write_case_vtk(
                Path(directory), self.problem.nodes, displacement,
                pressure, stress, "Wang punch VTK test")
            text = output.read_text(encoding="ascii")
        self.assertIn("DATASET STRUCTURED_GRID", text)
        self.assertIn("DIMENSIONS 3 5 3", text)
        self.assertIn("VECTORS displacement double", text)
        self.assertIn("SCALARS displacement_magnitude double 1", text)
        self.assertIn("SCALARS hydrostatic_pressure double 1", text)
        self.assertIn("TENSORS stress double", text)

    def test_half_punch_resultant(self):
        force, loaded, area = build_punch_load(self.problem, 80.0)
        self.assertGreater(loaded.size, 0)
        self.assertAlmostEqual(area, 0.5, places=13)
        self.assertAlmostEqual(float(np.sum(force[2::3])), -40.0, places=11)
        self.assertAlmostEqual(float(np.sum(force[0::3])), 0.0, places=13)
        self.assertAlmostEqual(float(np.sum(force[1::3])), 0.0, places=13)

    def test_boundary_penalty_rows_are_unique(self):
        penalty = build_boundary_penalty(self.problem, 123.0)
        self.assertEqual(
            penalty.matrix.shape,
            (len(boundary_specifications(self.problem)), 3*self.problem.num_nodes))
        dense = penalty.matrix.toarray()
        self.assertEqual(np.unique(dense, axis=0).shape[0], dense.shape[0])

    def test_reference_state_3d_assembler(self):
        assembler = UpdatedLagrangianRKPMAssembler.from_centered_3d_geometry(
            self.problem, UpdatedLagrangianWangNeoHookean(MU, KAPPA),
            stabilization_mode="isochoric", stabilization_scale=1.0)
        state = assembler.assemble(
            np.zeros((self.problem.num_nodes, 3)), need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-8)
        self.assertEqual(state.tangent.shape, (135, 135))
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)

    def test_parallel_groups_preserve_method_pressure_continuation(self):
        arguments = SimpleNamespace(marker="shared")
        tasks = parallel_tasks(
            arguments, ["NIRKPM", "NSRKPM", "NSRKPMDEV"],
            [4, 8], [80.0, 160.0])
        self.assertEqual(len(tasks), 6)
        self.assertEqual(
            [(method, level) for _, method, level, _ in tasks[:3]],
            [("NIRKPM", 4), ("NSRKPM", 4), ("NSRKPMDEV", 4)])
        self.assertTrue(all(task[3] == (80.0, 160.0) for task in tasks))
        self.assertTrue(all(task[0] is arguments for task in tasks))


if __name__ == "__main__":
    unittest.main()
