import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"benchmark"/"cook_membrane_hyperelastic"))

from run_cook_membrane import (  # noqa: E402
    CookMembraneReference,
    build_clamp_dofs,
    build_clamp_penalty_constraints,
    build_right_traction,
    map_reference_coordinates,
)


class TestCookMembraneReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = CookMembraneReference(4, 4)

    def test_bilinear_map_reproduces_four_vertices(self):
        mapped = map_reference_coordinates(
            np.array([0.0, 1.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0, 1.0]))
        expected = np.array([
            [0.0, 0.0], [48.0, 44.0], [48.0, 60.0], [0.0, 44.0]])
        np.testing.assert_allclose(mapped, expected)

    def test_nodal_cells_cover_trapezoid(self):
        self.assertAlmostEqual(
            float(np.sum(self.problem.integration_volume)), 1440.0, places=10)

    def test_rkpm_reproduction(self):
        self.assertLess(self.problem.rkpm_partition_error, 1.0e-11)
        self.assertLess(self.problem.rkpm_linear_reproduction_error, 1.0e-10)
        self.assertLess(self.problem.rkpm_gradient_reproduction_error, 1.0e-10)

    def test_boundary_data_and_resultant(self):
        fixed = build_clamp_dofs(self.problem)
        external, loaded, resultant = build_right_traction(self.problem, 6.25)
        self.assertEqual(fixed.size, 2*(self.problem.ny+1))
        self.assertEqual(loaded.size, self.problem.ny+1)
        self.assertAlmostEqual(resultant, 100.0, places=12)
        self.assertAlmostEqual(float(np.sum(external[1::2])), 100.0, places=9)
        self.assertAlmostEqual(float(np.sum(external[0::2])), 0.0, places=12)

    def test_penalty_constraints_act_on_reconstructed_boundary_values(self):
        penalty = build_clamp_penalty_constraints(self.problem, 2.5e8)
        left_count = self.problem.ny+1
        self.assertEqual(penalty.matrix.shape, (2*left_count, 2*self.problem.num_nodes))
        self.assertEqual(penalty.penalty_parameter, 2.5e8)
        coefficients = np.column_stack((
            self.problem.nodes[:, 0]+2.0*self.problem.nodes[:, 1],
            -3.0*self.problem.nodes[:, 0]+0.5*self.problem.nodes[:, 1],
        )).ravel()
        reconstructed = penalty.matrix @ coefficients
        left = np.array([
            self.problem.grid_node(0, j) for j in range(self.problem.ny+1)])
        expected = np.column_stack((
            self.problem.nodes[left, 0]+2.0*self.problem.nodes[left, 1],
            -3.0*self.problem.nodes[left, 0]+0.5*self.problem.nodes[left, 1],
        )).ravel()
        np.testing.assert_allclose(reconstructed, expected, atol=1.0e-11)


if __name__ == "__main__":
    unittest.main()
