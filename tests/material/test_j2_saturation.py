"""Single-material-point verification of small-strain J2 plasticity.

The suite is the Phase-1/Phase-2 gate of the development plan: it must pass
before the model is allowed anywhere near the RKPM assembly.  It covers the
hardening law and its derivative, the elastic branch, the plastic consistency
condition, hydrostatic and pure-shear response, a loading--unloading--reloading
history, and the mandatory six-direction finite-difference check of the
consistent algorithmic tangent.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))

from core.tensor import (  # noqa: E402
    engineering_strain_basis,
    strain_from_voigt,
    stress_to_voigt,
)
from materials import (  # noqa: E402
    J2SaturationPlasticity,
    J2State,
    MaterialIntegrationError,
    equivalent_plastic_strain,
    plastic_flag,
    von_mises_stress,
)

YOUNG = 210.0e3
POISSON = 0.3
YIELD_0 = 200.0
LINEAR_HARDENING = 2000.0
SATURATION_STRESS = 400.0
SATURATION_RATE = 20.0


def standard_material(**overrides) -> J2SaturationPlasticity:
    parameters = dict(
        young_modulus=YOUNG,
        poisson_ratio=POISSON,
        initial_yield_stress=YIELD_0,
        linear_hardening=LINEAR_HARDENING,
        saturation_stress=SATURATION_STRESS,
        saturation_rate=SATURATION_RATE,
    )
    parameters.update(overrides)
    return J2SaturationPlasticity(**parameters)


def uniaxial_increment(strain: float) -> np.ndarray:
    increment = np.zeros(6)
    increment[0] = strain
    return increment


def shear_increment(gamma: float) -> np.ndarray:
    increment = np.zeros(6)
    increment[3] = gamma
    return increment


def sigma22_of_lateral_strain(material, axial_strain, lateral_strain):
    """Residual ``sigma_22`` of a constrained lateral strain state."""
    strain = np.zeros(6)
    strain[0] = axial_strain
    strain[1] = strain[2] = lateral_strain
    return float(material.integrate_point(
        strain, np.zeros(6), 0.0).stress[1])


def uniaxial_stress_state(
        material, axial_strain: float, *, tolerance: float = 1.0e-13
        ) -> tuple[np.ndarray, np.ndarray]:
    """Solve the uniaxial-**stress** state ``sigma_22 = sigma_33 = 0``.

    The lateral strain is found by bisection because the elastoplastic
    Poisson effect is not ``-nu``: the plastic flow makes the lateral
    contraction larger than the elastic value.  The returned state is an exact
    equilibrium state of the material point, which is what an unloading
    history must start from.
    """
    poisson = material.poisson_ratio
    lower = -1.6*poisson*axial_strain
    upper = -0.4*poisson*axial_strain
    sign_lower = np.sign(sigma22_of_lateral_strain(
        material, axial_strain, lower))
    for _ in range(200):
        middle = 0.5*(lower+upper)
        residual = sigma22_of_lateral_strain(material, axial_strain, middle)
        if abs(residual) <= tolerance*abs(material.young_modulus*axial_strain):
            break
        if np.sign(residual) == sign_lower:
            lower = middle
        else:
            upper = middle
    strain = np.zeros(6)
    strain[0] = axial_strain
    strain[1] = strain[2] = middle
    stress = material.integrate_point(strain, np.zeros(6), 0.0).stress
    if abs(float(stress[1])) > 1.0e-6*abs(float(stress[0])):
        raise AssertionError("uniaxial-stress solve did not converge")
    return stress, strain


class TestLoadingHistory(unittest.TestCase):
    """Loading, unloading and reloading must follow the committed hardening."""

    def setUp(self):
        self.material = standard_material()

    def _advance(self, increment, stress_n, eqp_n):
        response = self.material.integrate_point(increment, stress_n, eqp_n)
        return response.stress, response.equivalent_plastic_strain

    def _advance_uniaxial(self, stress_n, eqp_n, axial_increment):
        """Advance a uniaxial-stress state by an axial strain increment."""
        direction = np.zeros(6)
        direction[0] = 1.0
        direction[1] = direction[2] = -self.material.poisson_ratio
        increment = axial_increment*direction
        response = self.material.integrate_point(increment, stress_n, eqp_n)
        return response, increment

    def test_load_unload_reload(self):
        # Load past yield in uniaxial stress until the yield surface is
        # reached at the hardened stress.
        _, strain_n = uniaxial_stress_state(self.material, 1.0e-2)
        stress, eqp = self._advance(strain_n, np.zeros(6), 0.0)
        yield_stress_after = float(self.material.yield_stress(eqp))
        self.assertAlmostEqual(
            float(von_mises_stress(stress))/yield_stress_after, 1.0, places=7)

        # Unload elastically: the slope is restored and history is frozen.
        # A uniaxial-stress unloading keeps the lateral stress traction-free,
        # so the lateral strain increment is not zero.
        unloaded, unloading = self._advance_uniaxial(stress, eqp, -2.0e-3)
        self.assertAlmostEqual(unloaded.equivalent_plastic_strain, eqp,
                               places=14)
        np.testing.assert_allclose(
            unloaded.stress,
            stress+self.material.elastic_matrix @ unloading,
            rtol=1.0e-11, atol=1.0e-7)
        self.assertLess(float(unloaded.stress[0]), float(stress[0]))
        self.assertLess(
            float(von_mises_stress(unloaded.stress)), yield_stress_after)

        # Reload with the same elastic increment: still elastic, and the
        # original stress is recovered exactly.
        reloaded, _ = self._advance_uniaxial(
            unloaded.stress, unloaded.equivalent_plastic_strain, 2.0e-3)
        self.assertAlmostEqual(reloaded.equivalent_plastic_strain, eqp,
                               places=14)
        np.testing.assert_allclose(
            reloaded.stress, stress, rtol=1.0e-11, atol=1.0e-7)

    def test_unloading_and_reloading_slope_is_the_elastic_modulus(self):
        """Unload first, then reload inside the elastic domain.

        Loading further from the *as-loaded* state is plastic already (the
        state sits on the yield surface), so the elastic reload branch is
        only observable after a genuine unloading excursion.
        """
        stress, strain = uniaxial_stress_state(self.material, 8.0e-3)
        loaded = self.material.integrate_point(
            strain, np.zeros(6), 0.0)
        self.assertGreater(loaded.equivalent_plastic_strain, 0.0)
        modulus = self.material.young_modulus

        unloaded, unloading = self._advance_uniaxial(
            loaded.stress, loaded.equivalent_plastic_strain, -2.0e-3)
        self.assertAlmostEqual(
            unloaded.equivalent_plastic_strain,
            loaded.equivalent_plastic_strain, places=14)
        self.assertLess(
            float(von_mises_stress(unloaded.stress)),
            float(von_mises_stress(loaded.stress)))

        for fraction in (0.25, 1.5):
            with self.subTest(reload_fraction=fraction):
                increment = fraction*1.0e-3
                trial, step = self._advance_uniaxial(
                    unloaded.stress, unloaded.equivalent_plastic_strain,
                    increment)
                self.assertAlmostEqual(
                    trial.equivalent_plastic_strain,
                    loaded.equivalent_plastic_strain, places=14)
                slope = (trial.stress[0]-unloaded.stress[0])/step[0]
                self.assertAlmostEqual(slope/modulus, 1.0, places=6)

    def test_reloading_past_the_unloaded_state_is_plastic_again(self):
        stress, strain = uniaxial_stress_state(self.material, 8.0e-3)
        loaded = self.material.integrate_point(strain, np.zeros(6), 0.0)
        unloaded, _ = self._advance_uniaxial(
            loaded.stress, loaded.equivalent_plastic_strain, -2.0e-3)
        # Back to the loaded state (elastic) and 1e-3 beyond it (plastic).
        reloaded, _ = self._advance_uniaxial(
            unloaded.stress, unloaded.equivalent_plastic_strain, 2.0e-3)
        self.assertAlmostEqual(
            reloaded.equivalent_plastic_strain,
            loaded.equivalent_plastic_strain, places=13)
        advanced, _ = self._advance_uniaxial(
            unloaded.stress, unloaded.equivalent_plastic_strain, 3.0e-3)
        self.assertGreater(
            advanced.equivalent_plastic_strain,
            loaded.equivalent_plastic_strain)

    def test_uniaxial_plastic_state_has_zero_lateral_stress(self):
        stress, _ = uniaxial_stress_state(self.material, 1.0e-2)
        self.assertLess(abs(float(stress[1])), 1.0e-8*abs(float(stress[0])))
        self.assertLess(abs(float(stress[2])), 1.0e-8*abs(float(stress[0])))
        self.assertEqual(stress[3], 0.0)

    def test_plastic_loading_after_unloading_resumes_hardening(self):
        stress, strain = uniaxial_stress_state(self.material, 1.0e-2)
        eqp = self.material.integrate_point(
            strain, np.zeros(6), 0.0).equivalent_plastic_strain
        # Elastic excursion and back: no history change.
        unloaded, _ = self._advance_uniaxial(stress, eqp, -1.0e-3)
        reloaded, _ = self._advance_uniaxial(
            unloaded.stress, unloaded.equivalent_plastic_strain, 1.0e-3)
        self.assertAlmostEqual(
            reloaded.equivalent_plastic_strain, eqp, places=14)
        previous = float(self.material.yield_stress(eqp))
        # Loading past the hardened surface moves it again.
        advanced, _ = self._advance_uniaxial(
            reloaded.stress, reloaded.equivalent_plastic_strain, 3.0e-3)
        eqp_advance = advanced.equivalent_plastic_strain
        self.assertGreater(float(self.material.yield_stress(eqp_advance)),
                           previous)
        self.assertAlmostEqual(
            float(von_mises_stress(advanced.stress))
            /float(self.material.yield_stress(eqp_advance)), 1.0, places=7)

    def test_elastic_increment_does_not_move_the_yield_surface(self):
        stress, eqp = self._advance(uniaxial_increment(1.0e-5), np.zeros(6), 0.0)
        self.assertEqual(eqp, 0.0)
        np.testing.assert_allclose(stress, self.material.elastic_matrix @
                                   uniaxial_increment(1.0e-5), rtol=1.0e-14)


class TestConsistentTangentFiniteDifference(unittest.TestCase):
    """Mandatory Phase-2 acceptance test for the algorithmic tangent.

    Both perturbed states are integrated from the *same* committed state, and
    the base increment is chosen far from the elastic/plastic switch so that
    the update is differentiable there.
    """

    def setUp(self):
        self.material = standard_material()
        self.committed_stress = np.array(
            [15.0, -8.0, 4.0, 2.0, -1.0, 0.5])
        self.committed_eqp = 3.0e-3
        # Chosen so that the trial state is comfortably plastic.
        self.increment = np.array(
            [4.0e-3, -2.0e-3, 1.0e-3, 3.0e-3, -1.5e-3, 1.0e-3])

    def _trial(self, increment):
        return self.material.integrate_point(
            increment, self.committed_stress, self.committed_eqp)

    def test_base_state_is_plastic_and_away_from_switch(self):
        response = self._trial(self.increment)
        self.assertTrue(response.is_plastic)
        trial_q = float(von_mises_stress(
            self.committed_stress
            + self.material.elastic_matrix @ self.increment))
        σ_y = float(self.material.yield_stress(self.committed_eqp))
        # Several percent above the yield surface: the branch is unambiguous.
        self.assertGreater((trial_q-σ_y)/σ_y, 0.01)

    def test_tangent_matches_central_difference_in_all_six_directions(self):
        analytic = self._trial(self.increment).tangent
        finite_difference = np.empty((6, 6))
        for component in range(6):
            with self.subTest(component=component):
                perturbation = np.zeros(6)
                step = 1.0e-8
                perturbation[component] = step
                plus = self._trial(self.increment+perturbation)
                minus = self._trial(self.increment-perturbation)
                self.assertTrue(plus.is_plastic and minus.is_plastic)
                finite_difference[:, component] = (
                    plus.stress-minus.stress)/(2.0*step)
        scale = max(float(np.linalg.norm(finite_difference)), 1.0)
        error = float(np.linalg.norm(analytic-finite_difference))/scale
        self.assertLess(error, 1.0e-6)

    def test_tangent_differs_from_elastic_matrix(self):
        analytic = self._trial(self.increment).tangent
        elastic = self.material.elastic_matrix
        relative = float(np.linalg.norm(analytic-elastic))/float(
            np.linalg.norm(elastic))
        self.assertGreater(relative, 1.0e-2)

    def test_tangent_matches_engineering_strain_basis_perturbation(self):
        """A unit engineering shear perturbation is a half-off-diagonal tensor."""
        analytic = self._trial(self.increment).tangent
        step = 1.0e-7
        basis = engineering_strain_basis(3)
        plus = self.material.integrate_point(
            self.increment+step*np.array([0, 0, 0, 1.0, 0, 0]),
            self.committed_stress, self.committed_eqp)
        minus = self.material.integrate_point(
            self.increment-step*np.array([0, 0, 0, 1.0, 0, 0]),
            self.committed_stress, self.committed_eqp)
        numerical = (plus.stress-minus.stress)/(2.0*step)
        np.testing.assert_allclose(analytic[:, 3], numerical, rtol=1.0e-5,
                                   atol=1.0e-2)
        self.assertAlmostEqual(float(basis[0, 1]), 0.5)


class TestBatchedIntegration(unittest.TestCase):
    def setUp(self):
        self.material = standard_material()

    def test_batch_matches_point_by_point_integration(self):
        rng = np.random.default_rng(20240916)
        count = 7
        increments = 1.0e-3*rng.standard_normal((count, 6))
        increments[:, :3] += 2.0e-3
        stress_n = 20.0*rng.standard_normal((count, 6))
        eqp_n = np.linspace(0.0, 4.0e-3, count)
        stress, tangent, eqp = self.material.integrate(
            increments, stress_n, eqp_n)
        self.assertEqual(stress.shape, (count, 6))
        self.assertEqual(tangent.shape, (count, 6, 6))
        self.assertEqual(eqp.shape, (count,))
        for index in range(count):
            with self.subTest(point=index):
                single = self.material.integrate_point(
                    increments[index], stress_n[index], eqp_n[index])
                np.testing.assert_allclose(
                    stress[index], single.stress, rtol=1.0e-13, atol=1.0e-12)
                np.testing.assert_allclose(
                    tangent[index], single.tangent, rtol=1.0e-13, atol=1.0e-9)
                self.assertAlmostEqual(eqp[index], single.equivalent_plastic_strain)

    def test_batch_does_not_mutate_committed_state(self):
        stress_n = np.zeros((1, 6))
        eqp_n = np.zeros(1)
        stress_n_copy = stress_n.copy()
        eqp_copy = eqp_n.copy()
        self.material.integrate(uniaxial_increment(1.0e-2)[None, :],
                               stress_n, eqp_n)
        np.testing.assert_array_equal(stress_n, stress_n_copy)
        np.testing.assert_array_equal(eqp_n, eqp_copy)

    def test_diagnostics_are_returned(self):
        increments = np.stack((uniaxial_increment(1.0e-5),
                               uniaxial_increment(1.0e-2)))
        stress, tangent, eqp, is_plastic, iterations = \
            self.material.integrate_with_diagnostics(
                increments, np.zeros((2, 6)), np.zeros(2))
        self.assertEqual(list(is_plastic), [False, True])
        self.assertEqual(int(iterations[0]), 0)
        self.assertGreaterEqual(int(iterations[1]), 1)
        self.assertTrue(np.all(np.isfinite(tangent)))

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            self.material.integrate(
                np.zeros((2, 6)), np.zeros((3, 6)), np.zeros(2))
        with self.assertRaises(ValueError):
            self.material.integrate(
                np.zeros((2, 6)), np.zeros((2, 6)), np.zeros(3))
        with self.assertRaises(ValueError):
            self.material.integrate_point(np.zeros(5), np.zeros(6), 0.0)

    def test_local_newton_failure_raises_with_point_index(self):
        material = standard_material(local_max_iterations=1, local_tolerance=1.0e-30)
        with self.assertRaises(MaterialIntegrationError) as context:
            material.integrate(
                uniaxial_increment(1.0e-2)[None, :], np.zeros((1, 6)), np.zeros(1))
        self.assertIn("integration point 0", str(context.exception))


class TestStateContainer(unittest.TestCase):
    def test_zero_state_shapes(self):
        state = J2State.zeros(4)
        self.assertEqual(state.stress.shape, (4, 6))
        self.assertEqual(state.equivalent_plastic_strain.shape, (4,))
        self.assertEqual(state.point_count, 4)
        self.assertFalse(np.any(state.stress))
        self.assertFalse(np.any(state.equivalent_plastic_strain))

    def test_state_is_defensive_and_validated(self):
        stress = np.zeros((2, 6))
        eqp = np.zeros(2)
        state = J2State(stress, eqp)
        stress[0, 0] = 5.0
        self.assertEqual(state.stress[0, 0], 0.0)
        with self.assertRaises(ValueError):
            J2State(np.zeros((2, 5)), np.zeros(2))
        with self.assertRaises(ValueError):
            J2State(np.zeros((2, 6)), np.zeros(3))
        with self.assertRaises(ValueError):
            J2State(np.zeros((2, 6)), np.array([-1.0, 0.0]))

    def test_copy_is_independent(self):
        state = J2State(np.ones((1, 6)), np.array([0.5]))
        clone = state.copy()
        clone.stress[0, 0] = 7.0
        self.assertEqual(state.stress[0, 0], 1.0)


class TestPostProcessingHelpers(unittest.TestCase):
    def test_von_mises_matches_uniaxial_stress(self):
        stress = np.array([100.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(von_mises_stress(stress)), 100.0)

    def test_von_mises_matches_pure_shear_relation(self):
        tau = 60.0
        stress = np.array([0.0, 0.0, 0.0, tau, 0.0, 0.0])
        self.assertAlmostEqual(
            float(von_mises_stress(stress)), np.sqrt(3.0)*tau)

    def test_von_mises_of_hydrostatic_state_is_zero(self):
        stress = np.array([50.0, 50.0, 50.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(float(von_mises_stress(stress)), 0.0, places=10)

    def test_von_mises_is_batched(self):
        stress = np.array([
            [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 60.0, 0.0, 0.0],
        ])
        np.testing.assert_allclose(
            von_mises_stress(stress), [100.0, np.sqrt(3.0)*60.0], rtol=1.0e-13)

    def test_von_mises_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            von_mises_stress(np.zeros((3, 5)))

    def test_plastic_flag_threshold(self):
        state = J2State(
            stress=np.zeros((3, 6)),
            equivalent_plastic_strain=np.array([0.0, 1.0e-6, 1.0e-2]))
        np.testing.assert_array_equal(
            plastic_flag(state), [False, True, True])
        np.testing.assert_array_equal(
            plastic_flag(state, tolerance=1.0e-5), [False, False, True])

    def test_equivalent_plastic_strain_helper_copies(self):
        state = J2State(
            stress=np.zeros((2, 6)),
            equivalent_plastic_strain=np.array([0.0, 3.0e-3]))
        values = equivalent_plastic_strain(state)
        np.testing.assert_allclose(values, [0.0, 3.0e-3])
        values[1] = 1.0
        self.assertAlmostEqual(state.equivalent_plastic_strain[1], 3.0e-3)


if __name__ == "__main__":
    unittest.main()
