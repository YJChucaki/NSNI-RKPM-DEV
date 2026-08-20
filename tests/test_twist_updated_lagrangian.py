"""Focused checks for the square-bar finite-torsion UL benchmark."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "twist_updated_lagrangian"))

from run_twist_ul import (  # noqa: E402
    TWIST_RADIANS,
    TwistGeometry,
    boundary_specs,
    prescribed_values,
    top_target_displacement,
)
from export_twist_vtk_series import (  # noqa: E402
    export_vtk_series,
    load_load_step_fields,
    save_load_step_fields,
)
from updated_lagrangian import (  # noqa: E402
    ULNewtonOptions,
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianNewtonSolver,
    UpdatedLagrangianRKPMAssembler,
)


class TestTwistUpdatedLagrangian(unittest.TestCase):
    def setUp(self):
        self.problem = TwistGeometry(3, 3, 5)
        self.problem.setup_geometry()

    def test_geometry_volume_and_reproduction(self):
        self.assertAlmostEqual(float(np.sum(self.problem.integration_volume)), 6.0)
        self.assertLess(self.problem.integration_partition_error, 1.0e-10)
        self.assertLess(self.problem.integration_linear_reproduction_error, 1.0e-10)
        self.assertLess(self.problem.integration_gradient_reproduction_error, 1.0e-10)

    def test_full_turn_top_values(self):
        specs = boundary_specs(self.problem)
        values = prescribed_values(self.problem, 1.0)
        top = set(np.flatnonzero(np.isclose(self.problem.nodes[:, 2], 6.0)).tolist())
        top_values = np.asarray([
            values[index] for index, (node, _) in enumerate(specs)
            if node in top]).reshape((-1, 3))
        np.testing.assert_allclose(
            top_values, top_target_displacement(self.problem, 1.0), atol=1.0e-12)
        self.assertAlmostEqual(TWIST_RADIANS, 2.0*np.pi)
        self.assertLess(np.max(np.abs(top_values)), 1.0e-12)

    def test_newton_solver_applies_nonhomogeneous_direct_values(self):
        material = UpdatedLagrangianNeoHookean(5704.7, 283333.0)
        assembler = UpdatedLagrangianRKPMAssembler.from_centered_3d_geometry(
            self.problem, material, stabilization_mode="none")
        specs = boundary_specs(self.problem)
        fixed = np.asarray([3*node+component for node, component in specs])
        solver = UpdatedLagrangianNewtonSolver(
            assembler, np.zeros(assembler.num_dofs), fixed_dofs=fixed,
            prescribed_values=lambda factor: prescribed_values(self.problem, factor),
            options=ULNewtonOptions(load_steps=1, maximum_iterations=30))
        result = solver.solve(final_load_factor=0.01)
        values = prescribed_values(self.problem, 0.01)
        np.testing.assert_allclose(result.displacement_coefficients.ravel()[fixed],
                                   values, atol=1.0e-14)

    def test_load_step_archive_and_vtk_series(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            np.savetxt(folder/"nodes_mm.txt", self.problem.nodes)
            factors = np.array([0.0, 0.25])
            displacement = np.zeros((2, self.problem.num_nodes, 3))
            displacement[1, :, 2] = 0.1*self.problem.nodes[:, 2]
            pressure = np.zeros((2, self.problem.num_nodes))
            pressure[1] = np.linspace(-2.0, 3.0, self.problem.num_nodes)
            stress = np.zeros((2, self.problem.num_nodes, 6))
            stress[1, :, :3] = -pressure[1, :, None]
            save_load_step_fields(
                folder, factors, displacement, pressure, stress)
            loaded = load_load_step_fields(folder)
            np.testing.assert_allclose(loaded[1], factors)
            np.testing.assert_allclose(loaded[2], displacement)
            pvd = export_vtk_series(folder)
            self.assertTrue(pvd.is_file())
            self.assertEqual(len(list((folder/"vtk_load_steps").glob("twist_*.vtk"))), 2)
            vtk_text = (folder/"vtk_load_steps"/"twist_0001.vtk").read_text()
            self.assertIn("VECTORS displacement double", vtk_text)
            self.assertIn("SCALARS hydrostatic_pressure double 1", vtk_text)
            pvd_text = pvd.read_text()
            self.assertIn('timestep="9.000000000000000e+01"', pvd_text)


if __name__ == "__main__":
    unittest.main()
