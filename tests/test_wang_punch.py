from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"wang_punch_hyperelastic"))

from run_wang_punch import (  # noqa: E402
    WangPunchReference,
    WangPunchQuarterReference,
    build_boundary_penalty,
    build_punch_load,
    plane_nodes,
)


class TestWangPunchGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = WangPunchReference(5)
        cls.problem.setup_geometry()

    def test_has_only_physical_nodes(self):
        self.assertEqual(self.problem.num_nodes, 5*5*3)
        self.assertEqual(self.problem.ghost_indices.size, 0)

    def test_rkpm_reproduction_without_ghosts(self):
        self.assertLess(self.problem.partition_error, 1.0e-12)
        self.assertLess(self.problem.linear_reproduction_error, 1.0e-12)
        self.assertLess(self.problem.gradient_reproduction_error, 1.0e-11)

    def test_punch_pressure_integrates_to_one_square_mm(self):
        force, loaded, area = build_punch_load(self.problem, 80.0)
        self.assertGreater(loaded.size, 0)
        self.assertAlmostEqual(area, 1.0, places=13)
        self.assertAlmostEqual(np.sum(force), -80.0, places=11)

    def test_penalty_rows_match_mixed_boundary_conditions(self):
        penalty = build_boundary_penalty(self.problem, 123.0)
        expected = (plane_nodes(self.problem, -0.5).size
                    + 2*plane_nodes(self.problem, 0.5).size)
        self.assertEqual(penalty.matrix.shape, (expected, 3*self.problem.num_nodes))
        self.assertEqual(penalty.penalty_parameter, 123.0)


class TestWangPunchQuarterGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.problem = WangPunchQuarterReference(4)
        cls.problem.setup_geometry()

    def test_level_four_is_five_cubed_without_ghosts(self):
        self.assertEqual(self.problem.num_nodes, 5**3)
        self.assertEqual(self.problem.nodes_per_side, 5)
        self.assertEqual(self.problem.nodes_through_thickness, 5)
        self.assertEqual(self.problem.ghost_indices.size, 0)

    def test_quarter_volume_and_reproduction(self):
        self.assertAlmostEqual(
            np.sum(self.problem.integration_volume), 1.0, places=13)
        self.assertLess(self.problem.partition_error, 1.0e-12)
        self.assertLess(self.problem.linear_reproduction_error, 1.0e-12)
        self.assertLess(self.problem.gradient_reproduction_error, 1.0e-11)

    def test_quarter_punch_load(self):
        force, loaded, area = build_punch_load(self.problem, 80.0)
        self.assertGreater(loaded.size, 0)
        self.assertAlmostEqual(area, 0.25, places=13)
        self.assertAlmostEqual(np.sum(force), -20.0, places=11)

    def test_symmetry_constraints_are_added_without_duplicates(self):
        penalty = build_boundary_penalty(self.problem, 123.0)
        self.assertEqual(penalty.matrix.shape[1], 3*self.problem.num_nodes)
        dense_rows = penalty.matrix.toarray()
        self.assertEqual(np.unique(dense_rows, axis=0).shape[0], dense_rows.shape[0])


if __name__ == "__main__":
    unittest.main()
