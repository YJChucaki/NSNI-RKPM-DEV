"""Named physical-group conversion to direct displacement constraints."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import ComputationalModel
from solvers import build_prescribed_displacement


class PrescribedDisplacementTests(unittest.TestCase):
    def setUp(self):
        self.model = ComputationalModel(
            nodes=np.array([[0., 0.], [1., 0.], [0., 2.]]),
            node_sets={"support": np.array([0, 2])},
        )

    def test_constant_component_value(self):
        fixed = build_prescribed_displacement(
            self.model, "support", components=(0,), displacement=3.0)
        np.testing.assert_array_equal(fixed.dofs, [0, 4])
        np.testing.assert_allclose(fixed.values, [3., 3.])

    def test_multiple_components(self):
        fixed = build_prescribed_displacement(
            self.model, "support", components=(0, 1),
            displacement=(1.0, -2.0))
        np.testing.assert_array_equal(fixed.dofs, [0, 1, 4, 5])
        np.testing.assert_allclose(fixed.values, [1., -2., 1., -2.])

    def test_coordinate_dependent_displacement(self):
        fixed = build_prescribed_displacement(
            self.model, "support", components=(0, 1),
            displacement=lambda x: (x[0] + x[1], 2*x[1]))
        np.testing.assert_array_equal(fixed.dofs, [0, 1, 4, 5])
        np.testing.assert_allclose(fixed.values, [0., 0., 2., 4.])

    def test_unknown_group_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown physical group"):
            build_prescribed_displacement(
                self.model, "missing", components=(0,), displacement=0.0)

    def test_invalid_component_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "outside the model dimension"):
            build_prescribed_displacement(
                self.model, "support", components=(2,), displacement=0.0)


if __name__ == "__main__":
    unittest.main()
