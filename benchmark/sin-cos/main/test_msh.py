"""End-to-end sin-cos solves driven by a checked-in Gmsh mesh."""

import sys
import unittest
from pathlib import Path

import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT/"src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_sin_cos import (
    CaseConfig,
    import_mesh,
    run_case,
    stabilization_material,
)
from materials import LinearElasticIsotropic


class TestSinCosMshWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mesh_path = CASE_ROOT/"msh"/"sin_cos_tri_nonuniform_11.msh"
        cls.results = {}
        for method in ("NIRKPM", "NSRKPM", "NSRKPMDEV"):
            cls.results[method] = run_case(CaseConfig(
                mesh_path=mesh_path,
                method=method,
                poisson_ratio=0.3,
            ))

    def test_mesh_topology_drives_model_and_integration(self):
        result = self.results["NSRKPMDEV"]
        model = result.solution.model
        self.assertEqual(model.number_of_nodes, 121)
        self.assertEqual(model.cells[0].cell_type, "triangle")
        self.assertEqual(model.cells[0].connectivity.shape, (200, 3))
        self.assertEqual(model.node_sets["boundary"].size, 40)
        self.assertAlmostEqual(float(np.sum(result.mesh.integration.volumes)), 4.0)
        self.assertEqual(result.config.mesh_path.suffix, ".msh")

    def test_all_linear_rkpm_variants_solve_from_msh(self):
        for method, result in self.results.items():
            with self.subTest(method=method):
                self.assertTrue(result.solution.solution.converged)
                self.assertLess(result.solution.solution.relative_residual, 2.0e-10)
                self.assertTrue(np.all(np.isfinite(result.displacement)))
                self.assertLess(result.error["l2"], 0.06)

    def test_default_boundary_enforcement_is_penalty(self):
        result = self.results["NIRKPM"]
        self.assertEqual(result.config.boundary_enforcement, "penalty")
        self.assertEqual(result.config.penalty_parameter, 1.0e9)

    def test_uniform_mesh_keeps_particle_and_integration_weights_distinct(self):
        config = CaseConfig(
            mesh_path=CASE_ROOT/"msh"/"sin_cos_tri_uniform_11.msh",
            method="NIRKPM",
        )
        mesh = import_mesh(config)
        result = run_case(config)

        np.testing.assert_allclose(
            mesh.particle_weights,
            mesh.particle_weights[0],
            rtol=1.0e-11,
        )
        self.assertGreater(np.ptp(mesh.integration.volumes), 0.0)
        self.assertLess(result.error["l2"], 0.01)

    def test_method_stabilization_materials_are_unchanged(self):
        mesh_path = CASE_ROOT/"msh"/"sin_cos_tri_nonuniform_11.msh"
        configs = {
            method: CaseConfig(
                mesh_path=mesh_path, method=method, poisson_ratio=0.3)
            for method in ("NIRKPM", "NSRKPM", "NSRKPMDEV")
        }
        mat = LinearElasticIsotropic.from_young_poisson(1.0e5, 0.3)
        self.assertIsNone(stabilization_material(configs["NIRKPM"], mat))
        np.testing.assert_allclose(
            stabilization_material(configs["NSRKPM"], mat),
            mat.plane_strain_matrix,
        )
        m_vol = np.array([1.0, 1.0, 0.0])
        D_dev = (
            mat.plane_strain_matrix
            - mat.bulk_modulus*np.outer(m_vol, m_vol)
        )
        np.testing.assert_allclose(
            stabilization_material(configs["NSRKPMDEV"], mat),
            D_dev,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
