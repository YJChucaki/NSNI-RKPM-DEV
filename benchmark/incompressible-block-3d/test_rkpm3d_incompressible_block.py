"""Verification tests for the 3-D incompressible block benchmark."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nirkpm3d_incompressible_block import NIRKPMIncompressibleBlock3D
from nsrkpm3d_incompressible_block import NSRKPMIncompressibleBlock3D
from nsrkpmdev3d_incompressible_block import NSRKPMDEVIncompressibleBlock3D
from nsrkpmstab3d_incompressible_block import NSRKPMstabIncompressibleBlock3D


CLASSES = (
    NIRKPMIncompressibleBlock3D,
    NSRKPMIncompressibleBlock3D,
    NSRKPMDEVIncompressibleBlock3D,
    NSRKPMstabIncompressibleBlock3D,
)


class TestIncompressibleBlock3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solvers = []
        for solver_class in CLASSES:
            solver = solver_class(refinement=0)
            solver.setup_problem()
            solver.solve()
            cls.solvers.append(solver)

    def test_quarter_geometry_volume_and_pressure_resultant(self):
        for solver in self.solvers:
            diagnostics = solver.diagnostics()
            with self.subTest(method=solver.method_name):
                self.assertEqual(solver.num_nodes, 27)
                self.assertAlmostEqual(np.sum(solver.integration_volume), 1.0)
                self.assertAlmostEqual(diagnostics["loaded_surface_area"], 0.25)
                self.assertAlmostEqual(diagnostics["total_applied_force"], 20.0)

    def test_particle_and_physical_integration_volumes_are_separate(self):
        solver = self.solvers[0]
        np.testing.assert_allclose(
            solver.particle_volume, solver.spacing**3)
        self.assertLess(
            np.min(solver.integration_volume), solver.spacing**3)
        self.assertFalse(np.array_equal(
            solver.particle_volume, solver.integration_volume))

    def test_perturbed_grid_uses_mirrored_voronoi_particle_volumes(self):
        solver = NIRKPMIncompressibleBlock3D(
            refinement=0, grid_perturbation_scale=0.2)
        solver.create_grid()
        particle_volume = solver.particle_volume.copy()
        solver.compute_integration_cells()
        self.assertTrue(np.all(np.isfinite(particle_volume)))
        self.assertTrue(np.all(particle_volume > 0.0))
        self.assertGreater(np.ptp(particle_volume), 0.0)
        self.assertFalse(np.array_equal(
            particle_volume, solver.integration_volume))

    def test_rkpm_reproduction_and_linear_algebra(self):
        for solver in self.solvers:
            diagnostics = solver.diagnostics()
            with self.subTest(method=solver.method_name):
                self.assertLess(diagnostics["partition_error"], 1.0e-11)
                self.assertLess(diagnostics["linear_reproduction_error"], 1.0e-11)
                self.assertLess(diagnostics["gradient_reproduction_error"], 1.0e-10)
                self.assertLess(diagnostics["stiffness_symmetry_error"], 1.0e-10)
                self.assertLess(diagnostics["relative_solver_residual"], 1.0e-8)
                self.assertTrue(np.isfinite(solver.displacement).all())

    def test_boundary_conditions(self):
        tolerance = 1.0e-10
        for solver in self.solvers:
            bottom = np.isclose(solver.nodes[:, 2], 0.0)
            x_symmetry = np.isclose(solver.nodes[:, 0], 0.0)
            y_symmetry = np.isclose(solver.nodes[:, 1], 0.0)
            with self.subTest(method=solver.method_name):
                self.assertLess(np.max(np.abs(solver.displacement[bottom, 2])), tolerance)
                self.assertLess(np.max(np.abs(solver.displacement[x_symmetry, 0])), tolerance)
                self.assertLess(np.max(np.abs(solver.displacement[y_symmetry, 1])), tolerance)

    def test_coarse_deviatoric_stabilization_is_close_to_reference(self):
        ni, ns, dev, stab = self.solvers
        self.assertGreater(ni.compression_at_a, 0.0)
        self.assertGreater(ns.compression_at_a, 0.0)
        self.assertGreater(dev.compression_at_a, 0.0)
        self.assertGreater(stab.compression_at_a, 0.0)
        self.assertLess(dev.diagnostics()["relative_reference_error"], 0.07)
        self.assertGreater(
            ns.diagnostics()["relative_reference_error"],
            dev.diagnostics()["relative_reference_error"])

    def test_shear_scaled_volumetric_stabilization_matrix(self):
        solver = self.solvers[3]
        m = np.array([1., 1., 1., 0., 0., 0.])
        np.testing.assert_allclose(
            solver.shear_volumetric_matrix,
            solver.shear_modulus*np.outer(m, m))
        np.testing.assert_allclose(
            solver.stabilization_material(),
            solver.deviatoric_matrix+solver.shear_modulus*np.outer(m, m))

    def test_volumetric_stabilization_alpha(self):
        solver = NSRKPMstabIncompressibleBlock3D(
            refinement=0, volumetric_stabilization_alpha=3.0)
        solver.setup_problem()
        m = np.array([1., 1., 1., 0., 0., 0.])
        np.testing.assert_allclose(
            solver.shear_volumetric_matrix,
            3.0*solver.shear_modulus*np.outer(m, m))

    def test_level_two_deviatoric_reference_regression(self):
        solver = NSRKPMDEVIncompressibleBlock3D(refinement=2)
        solver.setup_problem()
        solver.solve()
        coarse_error = self.solvers[2].diagnostics()["relative_reference_error"]
        fine_error = solver.diagnostics()["relative_reference_error"]
        self.assertLess(fine_error, coarse_error)
        self.assertLess(fine_error, 0.025)

    def test_vtk_fields(self):
        solver = self.solvers[2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"block.vtk"
            solver.write_vtk(path)
            text = path.read_text(encoding="ascii")
        self.assertIn("DIMENSIONS 3 3 3", text)
        self.assertIn("VECTORS displacement double", text)
        self.assertIn("SCALARS hydrostatic_pressure double 1", text)
        self.assertIn("TENSORS stress double", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
