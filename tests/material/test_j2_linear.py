"""Test suite for J2 perfect plasticity and linear hardening materials.

This suite verifies the closed-form solution for the plastic multiplier and
compares perfect plasticity and linear hardening behavior against the saturating
model in the appropriate limits.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))

from materials import J2LinearPlasticity, J2SaturationPlasticity  # noqa: E402


class TestPerfectPlasticity(unittest.TestCase):
    """Test ideal elastic-plastic material (H=0)."""

    def setUp(self):
        self.material = J2LinearPlasticity(
            young_modulus=210e3,
            poisson_ratio=0.3,
            initial_yield_stress=200.0,
            linear_hardening=0.0
        )

    def test_elastic_response_below_yield(self):
        strain = np.array([5e-4, -1.5e-4, -1.5e-4, 0, 0, 0])
        response = self.material.integrate_point(strain, np.zeros(6), 0.0)
        self.assertFalse(response.is_plastic)
        self.assertEqual(response.equivalent_plastic_strain, 0.0)

    def test_uniaxial_stress_yield(self):
        """Yield under uniaxial stress (free boundaries)."""
        E = self.material.young_modulus
        nu = self.material.poisson_ratio
        sigma_y = self.material.initial_yield_stress
        
        # Uniaxial stress: eps_11 = sigma_y/E, eps_22 = eps_33 = -nu*eps_11
        eps_11 = sigma_y / E
        strain_yield = np.array([eps_11, -nu*eps_11, -nu*eps_11, 0, 0, 0])
        
        # Just below yield
        strain_elastic = 0.99 * strain_yield
        response = self.material.integrate_point(strain_elastic, np.zeros(6), 0.0)
        self.assertFalse(response.is_plastic)
        
        # Just above yield
        strain_plastic = 1.01 * strain_yield
        response = self.material.integrate_point(strain_plastic, np.zeros(6), 0.0)
        self.assertTrue(response.is_plastic)

    def test_yield_stress_remains_constant(self):
        """Perfect plasticity: yield stress does not change."""
        strain = np.array([5e-3, -1.5e-3, -1.5e-3, 0, 0, 0])
        response = self.material.integrate_point(strain, np.zeros(6), 0.0)
        self.assertTrue(response.is_plastic)
        
        # Second load step
        response2 = self.material.integrate_point(
            strain, response.stress, response.equivalent_plastic_strain)
        
        # von Mises stress should remain at sigma_y0
        from materials.j2_linear import von_mises_stress
        q1 = float(von_mises_stress(response.stress))
        q2 = float(von_mises_stress(response2.stress))
        self.assertAlmostEqual(q1, self.material.initial_yield_stress, delta=0.5)
        self.assertAlmostEqual(q2, self.material.initial_yield_stress, delta=0.5)

    def test_pure_shear_yield(self):
        """Pure shear: tau_y = sigma_y / sqrt(3)."""
        tau_y = self.material.initial_yield_stress / np.sqrt(3.0)
        gamma_y = tau_y / self.material.shear_modulus
        
        # Just below yield
        strain_elastic = 0.99 * np.array([0, 0, 0, gamma_y, 0, 0])
        response = self.material.integrate_point(strain_elastic, np.zeros(6), 0.0)
        self.assertFalse(response.is_plastic)
        
        # Just above yield
        strain_plastic = 1.01 * np.array([0, 0, 0, gamma_y, 0, 0])
        response = self.material.integrate_point(strain_plastic, np.zeros(6), 0.0)
        self.assertTrue(response.is_plastic)

    def test_hydrostatic_loading_never_yields(self):
        """Hydrostatic stress does not cause yielding."""
        strain = np.array([0.1, 0.1, 0.1, 0, 0, 0])
        response = self.material.integrate_point(strain, np.zeros(6), 0.0)
        self.assertFalse(response.is_plastic)
        self.assertEqual(response.equivalent_plastic_strain, 0.0)


class TestLinearHardening(unittest.TestCase):
    """Test J2 with linear isotropic hardening."""

    def setUp(self):
        self.material = J2LinearPlasticity(
            young_modulus=210e3,
            poisson_ratio=0.3,
            initial_yield_stress=200.0,
            linear_hardening=2000.0
        )

    def test_yield_stress_increases_linearly(self):
        """Linear hardening: sigma_y = sigma_y0 + H*eqp."""
        eqp_values = [0.0, 0.01, 0.05, 0.1]
        for eqp in eqp_values:
            expected = 200.0 + 2000.0 * eqp
            actual = self.material.yield_stress(eqp)
            self.assertAlmostEqual(actual, expected)

    def test_plastic_multiplier_closed_form(self):
        """Verify Δγ = f_trial / (3G + H)."""
        G = self.material.shear_modulus
        H = self.material.linear_hardening
        
        strain = np.array([5e-3, -1.5e-3, -1.5e-3, 0, 0, 0])
        response = self.material.integrate_point(strain, np.zeros(6), 0.0)
        
        if response.is_plastic:
            # Verify the formula
            stress_trial = self.material.elastic_matrix @ strain
            from core.tensor import stress_from_voigt
            s_trial = stress_from_voigt(stress_trial)
            p_trial = np.trace(s_trial) / 3.0
            dev_trial = s_trial - p_trial * np.eye(3)
            q_trial = np.sqrt(1.5 * np.sum(dev_trial * dev_trial))
            
            f_trial = q_trial - self.material.initial_yield_stress
            expected_gamma = f_trial / (3.0 * G + H)
            
            self.assertAlmostEqual(
                response.equivalent_plastic_strain, expected_gamma, delta=1e-8)

    def test_hardening_increases_resistance(self):
        """Linear hardening requires increasing stress for further yielding."""
        strain1 = np.array([3e-3, -0.9e-3, -0.9e-3, 0, 0, 0])
        response1 = self.material.integrate_point(strain1, np.zeros(6), 0.0)
        self.assertTrue(response1.is_plastic)
        
        # Second load step: same strain increment from hardened state
        response2 = self.material.integrate_point(
            strain1, response1.stress, response1.equivalent_plastic_strain)
        
        # von Mises stress should be higher
        from materials.j2_linear import von_mises_stress
        q1 = float(von_mises_stress(response1.stress))
        q2 = float(von_mises_stress(response2.stress))
        self.assertGreater(q2, q1)

    def test_load_unload_reload(self):
        """Elastic unloading from hardened state."""
        # Load to plastic
        strain_load = np.array([5e-3, -1.5e-3, -1.5e-3, 0, 0, 0])
        response_load = self.material.integrate_point(strain_load, np.zeros(6), 0.0)
        self.assertTrue(response_load.is_plastic)
        
        # Unload elastically (partial unload to stay in elastic regime)
        strain_unload = -0.3 * strain_load
        response_unload = self.material.integrate_point(
            strain_unload, response_load.stress, response_load.equivalent_plastic_strain)
        
        # Should be elastic unloading
        self.assertFalse(response_unload.is_plastic)
        
        # Plastic strain should not change during elastic unloading
        self.assertAlmostEqual(
            response_unload.equivalent_plastic_strain,
            response_load.equivalent_plastic_strain)


class TestComparisonWithSaturation(unittest.TestCase):
    """Compare linear hardening with saturation model in appropriate limits."""

    def test_perfect_plasticity_limit(self):
        """Saturation model with high saturation rate → perfect plasticity."""
        perfect = J2LinearPlasticity(210e3, 0.3, 200.0, 0.0)
        saturation = J2SaturationPlasticity(
            210e3, 0.3, 200.0,
            linear_hardening=0.0,
            saturation_stress=200.0,
            saturation_rate=1000.0  # Very fast saturation
        )
        
        strain = np.array([5e-3, -1.5e-3, -1.5e-3, 0, 0, 0])
        
        response_perfect = perfect.integrate_point(strain, np.zeros(6), 0.0)
        response_sat = saturation.integrate_point(strain, np.zeros(6), 0.0)
        
        # Both should yield
        self.assertTrue(response_perfect.is_plastic)
        self.assertTrue(response_sat.is_plastic)
        
        # Stresses should be similar
        np.testing.assert_allclose(
            response_perfect.stress, response_sat.stress, rtol=1e-2)

    def test_linear_hardening_limit(self):
        """Saturation model with small plastic strain → linear hardening."""
        linear = J2LinearPlasticity(210e3, 0.3, 200.0, 2000.0)
        saturation = J2SaturationPlasticity(
            210e3, 0.3, 200.0,
            linear_hardening=2000.0,
            saturation_stress=400.0,
            saturation_rate=20.0
        )
        
        # Small plastic strain where exponential ≈ 1
        strain = np.array([1.5e-3, -0.45e-3, -0.45e-3, 0, 0, 0])
        
        response_linear = linear.integrate_point(strain, np.zeros(6), 0.0)
        response_sat = saturation.integrate_point(strain, np.zeros(6), 0.0)
        
        if response_linear.is_plastic and response_sat.is_plastic:
            # Should have similar plastic strain (within 2%)
            self.assertAlmostEqual(
                response_linear.equivalent_plastic_strain,
                response_sat.equivalent_plastic_strain,
                delta=2e-5  # Relaxed tolerance due to exponential term
            )


class TestBatchedIntegration(unittest.TestCase):
    """Test batched integration for multiple points."""

    def test_batch_matches_single_point(self):
        material = J2LinearPlasticity(210e3, 0.3, 200.0, 2000.0)
        
        strains = np.array([
            [1e-3, -0.3e-3, -0.3e-3, 0, 0, 0],
            [5e-3, -1.5e-3, -1.5e-3, 0, 0, 0],
        ])
        
        # Batch integration
        stress_batch, tangent_batch, eqp_batch = material.integrate(
            strains, np.zeros((2, 6)), np.zeros(2))
        
        # Single point integration
        for i in range(2):
            response = material.integrate_point(strains[i], np.zeros(6), 0.0)
            np.testing.assert_allclose(stress_batch[i], response.stress, rtol=1e-13)
            np.testing.assert_allclose(tangent_batch[i], response.tangent, rtol=1e-13)
            self.assertAlmostEqual(eqp_batch[i], response.equivalent_plastic_strain)


if __name__ == "__main__":
    unittest.main()
