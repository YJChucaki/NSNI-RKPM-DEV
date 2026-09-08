"""Verification tests for the full 3-D incompressible block benchmark."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nirkpm3d_full_block import NIRKPMFullBlock3D
from nsrkpm3d_full_block import NSRKPMFullBlock3D
from nsrkpmdev3d_full_block import NSRKPMDEVFullBlock3D
from nirkpm3d_incompressible_block import NIRKPMIncompressibleBlock3D
from nsrkpm3d_incompressible_block import NSRKPMIncompressibleBlock3D
from nsrkpmdev3d_incompressible_block import NSRKPMDEVIncompressibleBlock3D


CLASSES = (
    NIRKPMFullBlock3D,
    NSRKPMFullBlock3D,
    NSRKPMDEVFullBlock3D,
)
QUARTER_CLASSES = {
    "NIRKPM": NIRKPMIncompressibleBlock3D,
    "NSRKPM": NSRKPMIncompressibleBlock3D,
    "NSRKPMDEV": NSRKPMDEVIncompressibleBlock3D,
}


class TestFullBlock3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solvers = []
        for solver_class in CLASSES:
            solver = solver_class(refinement=0)
            solver.setup_problem()
            solver.solve()
            cls.solvers.append(solver)

    def test_full_geometry_volume_and_pressure_resultant(self):
        for solver in self.solvers:
            diagnostics = solver.diagnostics()
            with self.subTest(method=solver.method_name):
                self.assertEqual(solver.num_nodes, 75)
                self.assertAlmostEqual(np.sum(solver.integration_volume), 4.0)
                self.assertAlmostEqual(diagnostics["loaded_surface_area"], 1.0)
                self.assertAlmostEqual(diagnostics["total_applied_force"], 80.0)

    def test_particle_and_physical_integration_volumes_are_separate(self):
        solver = self.solvers[0]
        np.testing.assert_allclose(
            solver.particle_volume, solver.spacing**3)
        self.assertLess(
            np.min(solver.integration_volume), solver.spacing**3)
        self.assertFalse(np.array_equal(
            solver.particle_volume, solver.integration_volume))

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
        tolerance = 1.0e-9
        for solver in self.solvers:
            bottom = np.isclose(solver.nodes[:, 2], 0.0)
            centre = np.all(np.isclose(solver.nodes, [0.0, 0.0, 0.0]), axis=1)
            rigid = np.all(np.isclose(solver.nodes, [1.0, 0.0, 0.0]), axis=1)
            with self.subTest(method=solver.method_name):
                self.assertLess(np.max(np.abs(solver.displacement[bottom, 2])),
                                tolerance)
                self.assertLess(np.max(np.abs(solver.displacement[centre, :2])),
                                tolerance)
                self.assertLess(np.max(np.abs(solver.displacement[rigid, 1])),
                                tolerance)

    def test_solution_symmetry(self):
        for solver in self.solvers:
            with self.subTest(method=solver.method_name):
                nodes = solver.nodes
                tolerance = 1.0e-9
                max_ux_even = 0.0
                max_uz_odd = 0.0
                for node, point in enumerate(nodes):
                    mirror = np.argmin(np.sum(
                        (nodes-np.array([-point[0], -point[1], point[2]]))**2,
                        axis=1))
                    max_ux_even = max(
                        max_ux_even,
                        abs(solver.displacement[node, 0]
                            + solver.displacement[mirror, 0]))
                    max_uz_odd = max(
                        max_uz_odd,
                        abs(solver.displacement[node, 2]
                            - solver.displacement[mirror, 2]))
                self.assertLess(max_ux_even, tolerance)
                self.assertLess(max_uz_odd, tolerance)
                self.assertLess(np.max(np.abs(solver.displacement[
                    np.isclose(nodes[:, 0], 0.0), 0])), tolerance)
                self.assertLess(np.max(np.abs(solver.displacement[
                    np.isclose(nodes[:, 1], 0.0), 1])), tolerance)

    def test_matches_quarter_model_at_point_a(self):
        for full_solver in self.solvers:
            quarter = QUARTER_CLASSES[full_solver.method_name](refinement=0)
            quarter.setup_problem()
            quarter.solve()
            with self.subTest(method=full_solver.method_name):
                # Both models discretise the same continuum problem; coarse
                # meshes follow different convergence paths, so require them
                # to be close rather than identical at level 0.
                self.assertLess(abs(
                    full_solver.compression_at_a-quarter.compression_at_a),
                    0.07)

    def test_coarse_deviatoric_stabilization_is_close_to_reference(self):
        ni, ns, dev = self.solvers
        self.assertGreater(ni.compression_at_a, 0.0)
        self.assertGreater(ns.compression_at_a, 0.0)
        self.assertGreater(dev.compression_at_a, 0.0)
        self.assertLess(dev.diagnostics()["relative_reference_error"], 0.35)
        self.assertGreater(
            ns.diagnostics()["relative_reference_error"],
            dev.diagnostics()["relative_reference_error"])

    def test_level_two_deviatoric_reference_regression(self):
        solver = NSRKPMDEVFullBlock3D(refinement=2)
        solver.setup_problem()
        solver.solve()
        self.assertLess(solver.diagnostics()["relative_reference_error"], 0.04)
        self.assertLess(abs(solver.compression_at_a-0.2179706), 0.01)

    def test_vtk_fields(self):
        solver = self.solvers[2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"block.vtk"
            solver.write_vtk(path)
            text = path.read_text(encoding="ascii")
        self.assertIn("DIMENSIONS 5 5 3", text)
        self.assertIn("VECTORS displacement double", text)
        self.assertIn("SCALARS hydrostatic_pressure double 1", text)
        self.assertIn("TENSORS stress double", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
