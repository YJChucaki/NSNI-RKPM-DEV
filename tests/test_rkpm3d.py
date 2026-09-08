from __future__ import annotations

import unittest

import numpy as np

from approximation.meshfree import RKPM3D, RKPM3DOptions
from preprocessing import build_model, create_structured_box


class TestRKPM3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.disc = create_structured_box(
            np.array([-1.0, -1.0, -0.5]),
            np.array([1.0, 1.0, 0.5]),
            (4, 4, 2),
        )
        cls.model = build_model(
            cls.disc.geometry,
            nodal_weights=cls.disc.particle_weights,
            integration_data=cls.disc.integration,
        )
        h = float(np.min(cls.disc.spacing))
        cls.rkpm = RKPM3D(RKPM3DOptions(horizon=1.7*h))

    def test_complete_linear_basis(self):
        self.assertEqual(
            self.rkpm.exponents,
            ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
        )

    def test_nodal_linear_reproduction(self):
        data = self.rkpm.evaluate(self.model)
        self.assertLess(data.diagnostics.partition, 1.0e-12)
        self.assertLess(data.diagnostics.linear, 1.0e-12)
        self.assertLess(data.diagnostics.gradient, 1.0e-11)

    def test_centered_cell_points_and_hessians(self):
        data = self.rkpm.evaluate(self.model, self.disc.integration_points)
        self.assertEqual(len(data.hessians), self.model.number_of_nodes)
        self.assertLess(data.diagnostics.constant_hessian, 1.0e-11)
        self.assertLess(data.diagnostics.linear_hessian, 1.0e-10)
        self.assertLess(data.diagnostics.hessian_symmetry, 1.0e-12)

    def test_particle_and_integration_volumes_have_distinct_roles(self):
        V_particle = self.disc.particle_weights
        V_cell = self.disc.integration.volumes
        np.testing.assert_allclose(V_particle, 0.125)
        self.assertAlmostEqual(float(np.sum(V_cell)), 4.0, places=14)
        self.assertLess(float(np.min(V_cell)), float(V_particle[0]))


if __name__ == "__main__":
    unittest.main()
