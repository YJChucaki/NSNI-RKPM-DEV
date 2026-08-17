from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"cook_membrane_updated_lagrangian"))
sys.path.insert(0, str(ROOT/"common"))

from run_cook_membrane_ul import (  # noqa: E402
    CookMembraneUpdatedGeometry,
    build_clamp_penalty,
    build_right_traction,
    map_reference_coordinates,
    recover_integration_fields,
)
from updated_lagrangian import (  # noqa: E402
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianRKPMAssembler,
)


class TestCookMembraneUpdatedLagrangian(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = CookMembraneUpdatedGeometry(4, 4)

    def test_reference_map_and_centered_cells(self):
        mapped = map_reference_coordinates(
            np.array([0.0, 1.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0, 1.0]))
        np.testing.assert_allclose(mapped, np.array([
            [0.0, 0.0], [48.0, 44.0], [48.0, 60.0], [0.0, 44.0]]))
        self.assertAlmostEqual(
            float(np.sum(self.problem.integration_volume)), 1440.0, places=10)
        np.testing.assert_allclose(
            self.problem.centered_first_moment, 0.0, atol=1.0e-15)
        for moment in self.problem.centered_second_moment:
            self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(moment))), -1.0e-12)

    def test_rkpm_reproduction_at_cell_centroids(self):
        self.assertLess(self.problem.rkpm_partition_error, 1.0e-11)
        self.assertLess(self.problem.rkpm_linear_reproduction_error, 1.0e-10)
        self.assertLess(self.problem.rkpm_gradient_reproduction_error, 1.0e-10)

    def test_boundary_reconstruction_and_load_resultant(self):
        penalty = build_clamp_penalty(self.problem, 2.5e8)
        self.assertEqual(penalty.matrix.shape, (10, 50))
        external, resultant = build_right_traction(self.problem, 6.25)
        self.assertAlmostEqual(resultant, 100.0, places=12)
        self.assertAlmostEqual(float(np.sum(external[1::2])), 100.0, places=9)
        self.assertAlmostEqual(float(np.sum(external[0::2])), 0.0, places=12)

    def test_reference_configuration_is_equilibrated_without_load(self):
        assembler = UpdatedLagrangianRKPMAssembler.from_centered_2d_geometry(
            self.problem,
            UpdatedLagrangianNeoHookean(80.1938, 400942.0),
            stabilization_scale=1.0)
        state = assembler.assemble(
            np.zeros((self.problem.num_nodes, 2)), need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-10)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)
        self.assertEqual(state.tangent.shape, (50, 50))

    def test_integration_field_recovery_is_stress_free_at_reference_state(self):
        material = UpdatedLagrangianNeoHookean(80.1938, 400942.0)
        current, displacement, jacobian, pressure, cauchy = (
            recover_integration_fields(
                self.problem,
                np.zeros((self.problem.num_nodes, 2)), material))
        np.testing.assert_allclose(current, self.problem.integration_points)
        np.testing.assert_allclose(displacement, 0.0, atol=1.0e-14)
        np.testing.assert_allclose(jacobian, 1.0, atol=1.0e-14)
        np.testing.assert_allclose(pressure, 0.0, atol=1.0e-10)
        np.testing.assert_allclose(cauchy, 0.0, atol=1.0e-10)


if __name__ == "__main__":
    unittest.main()
