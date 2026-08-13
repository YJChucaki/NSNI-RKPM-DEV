from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))

from hyperelastic import (  # noqa: E402
    NeoHookean,
    b_green_3d,
    b_green_plane_strain,
    engineering_strain_basis,
    strain_to_voigt,
    stress_to_voigt,
)


class TestNeoHookean(unittest.TestCase):
    def setUp(self):
        self.material = NeoHookean.from_young_poisson(1000.0, 0.3)
        self.F = np.array([
            [1.12, 0.08, -0.03],
            [0.02, 0.94, 0.05],
            [0.01, -0.04, 1.07],
        ])

    def test_reference_state_and_linear_tangent(self):
        response = self.material.evaluate(np.eye(3))
        np.testing.assert_allclose(response.second_piola, 0.0, atol=1.0e-12)
        self.assertAlmostEqual(response.energy, 0.0, places=12)
        mu = self.material.shear_modulus
        kappa = self.material.bulk_modulus
        lam = kappa-2.0*mu/3.0
        expected = np.array([
            [lam+2*mu, lam, lam, 0, 0, 0],
            [lam, lam+2*mu, lam, 0, 0, 0],
            [lam, lam, lam+2*mu, 0, 0, 0],
            [0, 0, 0, mu, 0, 0],
            [0, 0, 0, 0, mu, 0],
            [0, 0, 0, 0, 0, mu],
        ])
        np.testing.assert_allclose(response.tangent, expected, rtol=1.0e-12, atol=1.0e-12)

    def test_energy_stress_directional_derivative(self):
        response = self.material.evaluate(self.F)
        E = 0.5*(self.F.T @ self.F-np.eye(3))
        direction = np.array([0.3, -0.2, 0.1, 0.08, -0.04, 0.06])
        step = 1.0e-7

        def energy(engineering):
            strain = sum(
                engineering[i]*engineering_strain_basis(i) for i in range(6))
            C = np.eye(3)+2.0*strain
            F = np.linalg.cholesky(C).T
            return self.material.evaluate(F).energy

        engineering = strain_to_voigt(E)
        finite_difference = (
            energy(engineering+step*direction)
            - energy(engineering-step*direction))/(2.0*step)
        exact = stress_to_voigt(response.second_piola) @ direction
        self.assertAlmostEqual(finite_difference, exact, delta=2.0e-6*max(1.0, abs(exact)))

    def test_stress_tangent_directional_derivative(self):
        response = self.material.evaluate(self.F)
        E = 0.5*(self.F.T @ self.F-np.eye(3))
        engineering = strain_to_voigt(E)
        direction = np.array([0.2, -0.1, 0.15, 0.04, -0.03, 0.02])
        step = 1.0e-7

        def stress(engineering_value):
            strain = sum(
                engineering_value[i]*engineering_strain_basis(i) for i in range(6))
            C = np.eye(3)+2.0*strain
            F = np.linalg.cholesky(C).T
            return stress_to_voigt(self.material.evaluate(F).second_piola)

        finite_difference = (
            stress(engineering+step*direction)
            - stress(engineering-step*direction))/(2.0*step)
        np.testing.assert_allclose(
            finite_difference, response.tangent @ direction,
            rtol=2.0e-7, atol=2.0e-7)

    def test_objectivity_under_rigid_rotation(self):
        angle = 0.37
        rotation = np.array([
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ])
        response = self.material.evaluate(rotation)
        np.testing.assert_allclose(response.second_piola, 0.0, atol=1.0e-12)
        self.assertAlmostEqual(response.energy, 0.0, places=12)

    def test_inverted_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            self.material.evaluate(np.diag([-1.0, 1.0, 1.0]))

    def test_plane_strain_keeps_out_of_plane_stress(self):
        response, stress_2d, tangent_2d = self.material.plane_strain_response(
            np.diag([1.1, 0.95]))
        self.assertEqual(stress_2d.shape, (3,))
        self.assertEqual(tangent_2d.shape, (3, 3))
        self.assertGreater(abs(response.second_piola[2, 2]), 0.0)

    def test_iso_tangent_derivative_shape_and_symmetry(self):
        H = self.material.iso_tangent_derivative(self.F)
        self.assertEqual(H.shape, (6, 6, 6))
        # Hyperelastic third derivatives have major permutation symmetry in
        # the work-conjugate engineering Voigt coordinates.
        np.testing.assert_allclose(H, np.swapaxes(H, 1, 2), rtol=2.0e-5, atol=2.0e-5)


class TestGreenBMatrix(unittest.TestCase):
    def test_three_dimensional_block(self):
        F = np.array([[1.1, 0.2, 0.0], [0.1, 0.9, 0.1], [0.0, 0.2, 1.05]])
        gradient = np.array([0.3, -0.2, 0.1])
        increment = np.array([0.04, -0.03, 0.02])
        delta_F = np.outer(increment, gradient)
        delta_E = 0.5*(delta_F.T @ F+F.T @ delta_F)
        np.testing.assert_allclose(
            b_green_3d(F, gradient) @ increment,
            strain_to_voigt(delta_E), atol=1.0e-14)

    def test_plane_strain_block(self):
        F = np.array([[1.1, 0.2], [0.1, 0.9]])
        gradient = np.array([0.3, -0.2])
        increment = np.array([0.04, -0.03])
        delta_F = np.outer(increment, gradient)
        delta_E = 0.5*(delta_F.T @ F+F.T @ delta_F)
        expected = np.array([delta_E[0, 0], delta_E[1, 1], 2.0*delta_E[0, 1]])
        np.testing.assert_allclose(
            b_green_plane_strain(F, gradient) @ increment,
            expected, atol=1.0e-14)


if __name__ == "__main__":
    unittest.main()
