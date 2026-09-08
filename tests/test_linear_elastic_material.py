"""Tests for the public isotropic small-strain material."""

import unittest

import numpy as np

from materials import LinearElasticIsotropic


class TestLinearElasticIsotropic(unittest.TestCase):
    def test_young_poisson_conversion_and_round_trip(self):
        material = LinearElasticIsotropic.from_young_poisson(210.0e9, 0.3)
        self.assertAlmostEqual(material.young_modulus / 210.0e9, 1.0)
        self.assertAlmostEqual(material.poisson_ratio, 0.3)
        self.assertAlmostEqual(material.shear_modulus / (210.0e9 / 2.6), 1.0)
        self.assertAlmostEqual(material.bulk_modulus / (210.0e9 / 1.2), 1.0)

    def test_plane_strain_matrix_is_three_dimensional_active_block(self):
        material = LinearElasticIsotropic.from_young_poisson(1000.0, 0.25)
        active = np.ix_([0, 1, 3], [0, 1, 3])
        np.testing.assert_allclose(
            material.plane_strain_matrix,
            material.three_dimensional_matrix[active],
        )

    def test_plane_stress_matrix_matches_engineering_voigt_formula(self):
        material = LinearElasticIsotropic.from_young_poisson(1000.0, 0.25)
        expected = 1000.0 / (1.0 - 0.25**2) * np.array([
            [1.0, 0.25, 0.0],
            [0.25, 1.0, 0.0],
            [0.0, 0.0, 0.375],
        ])
        np.testing.assert_allclose(material.plane_stress_matrix, expected)

    def test_invalid_parameters_are_rejected(self):
        for young, poisson in ((0.0, 0.3), (1.0, -1.0), (1.0, 0.5),
                               (np.nan, 0.3), (1.0, np.nan)):
            with self.subTest(young=young, poisson=poisson):
                with self.assertRaises(ValueError):
                    LinearElasticIsotropic.from_young_poisson(young, poisson)
        with self.assertRaises(ValueError):
            LinearElasticIsotropic(-1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
