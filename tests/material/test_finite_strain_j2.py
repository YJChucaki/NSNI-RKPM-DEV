"""Material-point verification for finite-strain Hencky J2 plasticity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))

from materials import (  # noqa: E402
    FiniteStrainJ2Hencky,
    FiniteStrainJ2State,
    InvalidDeformationError,
    NumbaFiniteStrainJ2Hencky,
)
from materials._symmetric_tensor_functions import symmetric_log_frechet  # noqa: E402


class TestFiniteStrainJ2(unittest.TestCase):
    def setUp(self):
        self.material = FiniteStrainJ2Hencky(
            young_modulus=210_000.0, poisson_ratio=0.3,
            initial_yield_stress=250.0, linear_hardening=1_000.0,
            saturation_increment=150.0, saturation_rate=10.0)
        self.state = self.material.initial_state(1)

    def _directional_check(self, F, state=None):
        if state is None:
            state = self.state
        rng = np.random.default_rng(42)
        direction = rng.normal(size=(3, 3))
        direction /= np.linalg.norm(direction)
        response = self.material.integrate(F[None], state)
        h_errors = []
        for h in (1.0e-4, 1.0e-5, 1.0e-6):
            plus = self.material.integrate((F+h*direction)[None], state)
            minus = self.material.integrate((F-h*direction)[None], state)
            numerical = (plus.first_piola[0]-minus.first_piola[0])/(2.0*h)
            analytical = np.einsum(
                "iAjB,jB->iA", response.dP_dF[0], direction)
            h_errors.append(np.linalg.norm(numerical-analytical)
                            /max(1.0, np.linalg.norm(analytical)))
        self.assertLess(min(h_errors), 2.0e-6)

    def test_identity_is_elastic_and_state_is_immutable(self):
        response = self.material.integrate(np.eye(3)[None], self.state)
        np.testing.assert_allclose(response.cauchy, 0.0, atol=1.0e-12)
        self.assertFalse(response.state_trial.plastic_metric_inverse.flags.writeable)
        with self.assertRaises(ValueError):
            response.state_trial.plastic_metric_inverse[0, 0, 0] = 2.0

    def test_invalid_jacobian_is_rejected(self):
        with self.assertRaises(InvalidDeformationError):
            self.material.integrate(np.diag([-1.0, 1.0, 1.0])[None], self.state)

    def test_plastic_update_preserves_plastic_volume(self):
        response = self.material.integrate(
            np.diag([1.30, 0.90, 0.90])[None], self.state)
        self.assertTrue(response.yielded_this_update[0])
        self.assertGreater(response.plastic_increment[0], 0.0)
        self.assertGreater(response.state_trial.equivalent_plastic_strain[0], 0.0)
        self.assertAlmostEqual(
            np.linalg.det(response.state_trial.plastic_metric_inverse[0]),
            1.0, places=8)

    def test_consistent_tangent_elastic_and_plastic_branches(self):
        elastic_F = np.diag([1.0005, 0.99975, 1.0])
        self.assertFalse(self.material.integrate(
            elastic_F[None], self.state).yielded_this_update[0])
        self._directional_check(elastic_F)
        plastic = self.material.integrate(
            np.diag([1.30, 0.90, 0.90])[None], self.state)
        self._directional_check(
            np.array([[1.15, 0.15, 0.0], [0.0, 0.95, 0.04], [0.0, 0.0, 1.0]]),
            plastic.state_trial)

    def test_superposed_rotation_is_objective_after_plastic_loading(self):
        loaded = self.material.integrate(
            np.array([[1.30, 0.15, 0.0], [0.0, 0.90, 0.0], [0.0, 0.0, 0.90]])[None],
            self.state).state_trial
        rng = np.random.default_rng(10)
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0.0:
            Q[:, 0] *= -1.0
        F = np.array([[1.10, 0.20, 0.0], [0.0, 0.96, 0.02], [0.0, 0.0, 1.0]])
        response = self.material.integrate(F[None], loaded)
        rotated = self.material.integrate((Q@F)[None], loaded)
        np.testing.assert_allclose(
            rotated.cauchy[0], Q@response.cauchy[0]@Q.T,
            rtol=1.0e-9, atol=1.0e-8)
        np.testing.assert_allclose(
            rotated.state_trial.plastic_metric_inverse,
            response.state_trial.plastic_metric_inverse,
            rtol=1.0e-9, atol=1.0e-10)

    def test_observe_does_not_update_history(self):
        response = self.material.integrate(
            np.diag([1.25, 0.92, 0.92])[None], self.state)
        state_before = response.state_trial.copy()
        fields = self.material.observe(np.eye(3)[None], response.state_trial)
        self.assertTrue(np.all(np.isfinite(fields.cauchy)))
        np.testing.assert_allclose(
            response.state_trial.equivalent_plastic_strain,
            state_before.equivalent_plastic_strain)
        np.testing.assert_allclose(
            response.state_trial.plastic_metric_inverse,
            state_before.plastic_metric_inverse)

    def test_numba_backend_matches_python_material_and_tangent(self):
        rng = np.random.default_rng(11)
        F = np.stack([np.eye(3)+0.15*rng.normal(size=(3, 3))
                      for _ in range(4)])
        F[:, 0, 0] += 0.8
        state = self.material.initial_state(F.shape[0])
        python_response = self.material.integrate(F, state)
        numba = NumbaFiniteStrainJ2Hencky(
            young_modulus=self.material.young_modulus,
            poisson_ratio=self.material.poisson_ratio,
            initial_yield_stress=self.material.initial_yield_stress,
            linear_hardening=self.material.linear_hardening,
            saturation_increment=self.material.saturation_increment,
            saturation_rate=self.material.saturation_rate)
        compiled_response = numba.integrate(F, state)
        for expected, actual in (
                (python_response.first_piola, compiled_response.first_piola),
                (python_response.kirchhoff, compiled_response.kirchhoff),
                (python_response.cauchy, compiled_response.cauchy),
                (python_response.dP_dF, compiled_response.dP_dF),
                (python_response.state_trial.plastic_metric_inverse,
                 compiled_response.state_trial.plastic_metric_inverse),
                (python_response.state_trial.equivalent_plastic_strain,
                 compiled_response.state_trial.equivalent_plastic_strain)):
            np.testing.assert_allclose(actual, expected, rtol=2.0e-12,
                                       atol=2.0e-11)
class TestFiniteStrainState(unittest.TestCase):
    def test_take_and_replace_are_independent(self):
        state = FiniteStrainJ2State.virgin(3)
        subset = state.take(np.array([2, 0]))
        replacement = FiniteStrainJ2State(
            np.broadcast_to(np.diag([1.1, 1.0/1.1, 1.0]), (2, 3, 3)),
            np.array([0.1, 0.2]))
        result = state.with_points(np.array([2, 0]), replacement)
        self.assertEqual(result.point_count, 3)
        np.testing.assert_allclose(subset.equivalent_plastic_strain, 0.0)
        np.testing.assert_allclose(result.equivalent_plastic_strain, [0.2, 0.0, 0.1])


class TestSymmetricTensorFunctions(unittest.TestCase):
    def test_log_frechet_distinguishes_small_separated_eigenvalues(self):
        tensor = np.diag([1.0e-12, 1.0e-8, 1.0])
        direction = np.zeros((3, 3))
        direction[0, 1] = direction[1, 0] = 1.0
        expected = np.log(1.0e-8/1.0e-12)/(1.0e-8-1.0e-12)
        actual = symmetric_log_frechet(tensor, direction)[0, 1]
        self.assertAlmostEqual(actual/expected, 1.0, places=12)

    def test_log_frechet_repeated_eigenvalue_limit(self):
        tensor = 2.0*np.eye(3)
        direction = np.array([
            [0.2, -0.4, 0.1], [-0.4, 0.3, 0.2], [0.1, 0.2, -0.1]])
        np.testing.assert_allclose(
            symmetric_log_frechet(tensor, direction), direction/2.0,
            rtol=1.0e-14, atol=1.0e-14)


if __name__ == "__main__":
    unittest.main()
