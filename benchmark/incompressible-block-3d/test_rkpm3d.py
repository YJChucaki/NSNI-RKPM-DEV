"""Deterministic verification tests for all three 3-D RKPM formulations."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nirkpm3d import NIRKPM3D
from nsrkpm3d import NSRKPM3D
from nsrkpmdev3d import NSRKPMDEV3D


SOLVER_CLASSES = (NIRKPM3D, NSRKPM3D, NSRKPMDEV3D)


class TestRKPM3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.affine_solvers = []
        for solver_class in SOLVER_CLASSES:
            solver = solver_class(problem="affine", refinement=0)
            solver.setup_problem()
            solver.solve()
            cls.affine_solvers.append(solver)

    def test_grid_and_nodal_cell_volume(self):
        solver = self.affine_solvers[0]
        self.assertEqual(solver.physical_indices.size, 125)
        self.assertEqual(solver.nodes.shape, (729, 3))
        self.assertAlmostEqual(
            np.sum(solver.integration_volume), (2*solver.extent)**3, places=12)

    def test_partition_linear_and_gradient_reproduction(self):
        for solver in self.affine_solvers:
            with self.subTest(method=solver.method_name):
                self.assertLess(solver.partition_error, 1.0e-11)
                self.assertLess(solver.linear_reproduction_error, 1.0e-11)
                self.assertLess(solver.gradient_reproduction_error, 1.0e-10)

    def test_material_split_and_stiffness_modes(self):
        for solver in self.affine_solvers:
            np.testing.assert_allclose(
                solver.material_matrix,
                solver.volumetric_matrix+solver.deviatoric_matrix,
                atol=1.0e-11)
            difference = solver.stiffness-solver.stiffness.T
            symmetry_error = (
                0.0 if difference.nnz == 0 else np.max(np.abs(difference.data)))
            self.assertLess(symmetry_error, 1.0e-10)

        ni, ns, dev = self.affine_solvers
        self.assertGreater(np.linalg.norm((ns.stiffness-ni.stiffness).data), 0.0)
        self.assertGreater(np.linalg.norm((dev.stiffness-ni.stiffness).data), 0.0)
        self.assertGreater(np.linalg.norm((ns.stiffness-dev.stiffness).data), 0.0)

    def test_affine_patch_regression_and_solver_residual(self):
        relative_error_limits = {
            "NIRKPM": 0.06,
            "NSRKPM": 0.01,
            "NSRKPMDEV": 0.03,
        }
        for solver in self.affine_solvers:
            diagnostics = solver.diagnostics()
            with self.subTest(method=solver.method_name):
                self.assertTrue(np.isfinite(solver.displacement).all())
                self.assertTrue(np.isfinite(solver.stress_voigt).all())
                self.assertLess(diagnostics["relative_solver_residual"], 1.0e-8)
                self.assertLess(
                    diagnostics["relative_l2_error"],
                    relative_error_limits[solver.method_name])

    def test_quadratic_basis_reproduces_value_gradient_and_hessian(self):
        solver = NSRKPMDEV3D(problem="affine", basis_order=2)
        solver.create_grid()
        solver.build_material_matrices()
        solver.compute_integration_cells()
        solver.compute_shape_functions()
        value, gradient, hessian = solver.quadratic_reproduction_diagnostics()
        self.assertAlmostEqual(value, 0.0, places=11)
        np.testing.assert_allclose(gradient, np.zeros(3), atol=1.0e-9)
        np.testing.assert_allclose(
            hessian, np.diag([2.0, 0.0, 0.0]), atol=1.0e-8)

    def test_solenoidal_manufactured_solution(self):
        point = np.array([[0.17, -0.29, 0.31]])
        delta = 1.0e-6
        solver = NSRKPMDEV3D(problem="solenoidal", poisson_ratio=0.4999)
        solver.build_material_matrices()
        divergence = 0.0
        for direction in range(3):
            plus = point.copy()
            minus = point.copy()
            plus[0, direction] += delta
            minus[0, direction] -= delta
            divergence += (
                solver.exact_displacement(plus)[0, direction]
                - solver.exact_displacement(minus)[0, direction])/(2*delta)
        self.assertLess(abs(divergence), 1.0e-10)
        k = np.pi/(2*solver.extent)
        expected = 3*k*k*solver.shear_modulus*solver.exact_displacement(point)
        np.testing.assert_allclose(solver.exact_body_force(point), expected)

    def test_legacy_vtk_contains_complete_3d_fields(self):
        solver = self.affine_solvers[2]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"rkpm3d.vtk"
            solver.write_vtk(path)
            content = path.read_text(encoding="ascii")
        self.assertIn("DATASET STRUCTURED_GRID", content)
        self.assertIn("DIMENSIONS 5 5 5", content)
        self.assertIn("POINTS 125 double", content)
        self.assertIn("VECTORS displacement double", content)
        self.assertIn("SCALARS hydrostatic_pressure double 1", content)
        self.assertIn("TENSORS stress double", content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
