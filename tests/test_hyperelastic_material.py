from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from core import engineering_strain_basis, strain_to_voigt, stress_to_voigt  # noqa: E402
from formulations.hyperelastic import b_green_3d, b_green_plane_strain  # noqa: E402
from materials import (  # noqa: E402
    ElguedjNeoHookean,
    NeoHookean,
    PunchNeoHookean,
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


class TestElguedjNeoHookean(unittest.TestCase):
    def setUp(self):
        self.material = ElguedjNeoHookean(80.1938, 400942.0)

    def test_reference_state_is_stress_free(self):
        response = self.material.evaluate(np.eye(3))
        self.assertAlmostEqual(response.energy, 0.0, places=12)
        np.testing.assert_allclose(response.second_piola, 0.0, atol=1.0e-11)

    def test_volumetric_energy_matches_benchmark_formula(self):
        F = np.diag([1.07, 0.96, 1.0])
        J = np.linalg.det(F)
        response = self.material.evaluate(F)
        expected = 0.5*400942.0*(0.5*(J*J-1.0)-np.log(J))
        self.assertAlmostEqual(response.energy_vol, expected, places=10)

    def test_stress_tangent_directional_derivative(self):
        F = np.array([[1.04, 0.08, 0.0], [0.02, 0.97, 0.0], [0.0, 0.0, 1.0]])
        response = self.material.evaluate(F)
        direction = np.array([0.3, -0.2, 0.1, 0.15, -0.07, 0.11])
        engineering = strain_to_voigt(0.5*(F.T @ F-np.eye(3)))
        step = 1.0e-7
        plus = self.material._evaluate_from_engineering_strain(
            engineering+step*direction)
        minus = self.material._evaluate_from_engineering_strain(
            engineering-step*direction)
        numerical = (
            stress_to_voigt(plus.second_piola)
            - stress_to_voigt(minus.second_piola))/(2.0*step)
        analytical = response.tangent @ direction
        error = np.linalg.norm(numerical-analytical)/np.linalg.norm(numerical)
        self.assertLess(error, 2.0e-6)


class TestPunchNeoHookean(unittest.TestCase):
    def setUp(self):
        self.material = PunchNeoHookean(80.194, 400889.806)
        self.F = np.array([
            [1.03, 0.08, -0.02],
            [0.01, 0.97, 0.04],
            [0.00, -0.03, 1.01],
        ])

    def test_total_response_matches_punch_formula(self):
        response = self.material.evaluate(self.F)
        Cinv = np.linalg.inv(self.F.T @ self.F)
        J = np.linalg.det(self.F)
        mu = self.material.shear_modulus
        lam = self.material.lame_lambda
        expected = lam*np.log(J)*Cinv+mu*(np.eye(3)-Cinv)
        np.testing.assert_allclose(response.second_piola, expected, rtol=2e-13)

    def test_stabilization_channel_is_decoupled_isochoric_pk2(self):
        response = self.material.evaluate(self.F)
        C = self.F.T @ self.F
        Cinv = np.linalg.inv(C)
        J = np.linalg.det(self.F)
        expected = self.material.shear_modulus*J**(-2.0/3.0)*(
            np.eye(3)-np.trace(C)*Cinv/3.0)
        np.testing.assert_allclose(response.second_piola_iso, expected, atol=2e-11)
        self.assertAlmostEqual(
            np.sum(response.second_piola_iso*C), 0.0, places=9)

    def test_isochoric_stabilization_tangent_is_consistent(self):
        response = self.material.evaluate(self.F)
        engineering = strain_to_voigt(0.5*(self.F.T @ self.F-np.eye(3)))
        direction = np.array([0.2, -0.1, 0.05, 0.03, -0.02, 0.04])
        step = 1.0e-7
        plus = self.material._evaluate_from_engineering_strain(
            engineering+step*direction)
        minus = self.material._evaluate_from_engineering_strain(
            engineering-step*direction)
        numerical = (
            stress_to_voigt(plus.second_piola_iso)
            - stress_to_voigt(minus.second_piola_iso))/(2.0*step)
        np.testing.assert_allclose(
            numerical, response.tangent_iso @ direction,
            rtol=2.0e-6, atol=2.0e-5)

    def test_analytic_third_derivative_matches_finite_difference(self):
        for channel in ("total", "isochoric", "volumetric"):
            for deformation in (
                    self.F,
                    np.array([[1.0, 0.35, 0.0], [0.0, 0.9, 0.1],
                              [0.05, 0.0, 1.0]]),
                    np.diag([1.25, 0.85, 0.95])):
                analytic = self.material.tangent_derivative(
                    deformation, channel=channel, relative_step=1.0e-7)
                finite = self.material.tangent_derivative_finite_difference(
                    deformation, channel=channel, relative_step=1.0e-7)
                error = np.linalg.norm(
                    analytic-finite)/np.linalg.norm(finite)
                self.assertLess(error, 5.0e-6)

    def test_analytic_third_derivative_is_fully_symmetric(self):
        # The punch energy is hyperelastic, so the third derivative of the
        # strain energy (equivalently dD/dE in engineering Voigt form) must
        # be fully symmetric in its three indices.
        analytic = self.material.tangent_derivative(self.F, channel="total")
        self.assertLess(
            np.linalg.norm(analytic-analytic.transpose(1, 0, 2))
            / np.linalg.norm(analytic), 1.0e-12)
        self.assertLess(
            np.linalg.norm(analytic-analytic.transpose(0, 2, 1))
            / np.linalg.norm(analytic), 1.0e-12)
        iso = self.material.tangent_derivative(self.F, channel="isochoric")
        self.assertLess(
            np.linalg.norm(iso-iso.transpose(1, 0, 2))
            / np.linalg.norm(iso), 1.0e-12)

    def test_analytic_third_derivative_active_slice(self):
        active = np.array([0, 1, 3], dtype=int)
        analytic = self.material.tangent_derivative(
            self.F, channel="isochoric", active=active)
        finite = self.material.tangent_derivative_finite_difference(
            self.F, channel="isochoric", active=active)
        self.assertEqual(analytic.shape, (3, 3, 3))
        self.assertLess(
            np.linalg.norm(analytic-finite)/np.linalg.norm(finite), 5.0e-6)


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
