"""Cross-backend finite-strain material checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))

from materials import (  # noqa: E402
    FiniteStrainJ2Hencky,
    NumbaFiniteStrainJ2Hencky,
)
from materials.finite_strain_j2_taichi import (  # noqa: E402
    AVAILABLE as TAICHI_AVAILABLE,
    TaichiFiniteStrainJ2Hencky,
)


class TestFiniteStrainBackends(unittest.TestCase):
    def test_numba_and_taichi_match_python_at_material_points(self):
        parameters = dict(
            young_modulus=210_000.0, poisson_ratio=0.3,
            initial_yield_stress=250.0, linear_hardening=1_000.0,
            saturation_increment=150.0, saturation_rate=10.0)
        python = FiniteStrainJ2Hencky(**parameters)
        numba = NumbaFiniteStrainJ2Hencky(**parameters)
        rng = np.random.default_rng(19)
        F = np.stack([np.eye(3)+0.08*rng.normal(size=(3, 3))])
        F[:, 0, 0] += 0.6
        state = python.initial_state(F.shape[0])
        reference = python.integrate(F, state)
        for candidate in (numba,):
            actual = candidate.integrate(F, state)
            np.testing.assert_allclose(actual.first_piola, reference.first_piola,
                                       rtol=2.0e-11, atol=2.0e-10)
            np.testing.assert_allclose(actual.dP_dF, reference.dP_dF,
                                       rtol=2.0e-11, atol=2.0e-10)
            np.testing.assert_allclose(
                actual.state_trial.plastic_metric_inverse,
                reference.state_trial.plastic_metric_inverse,
                rtol=2.0e-11, atol=2.0e-12)
        if TAICHI_AVAILABLE:
            taichi = TaichiFiniteStrainJ2Hencky(**parameters, arch="cpu", threads=2)
            F_taichi = np.diag([1.30, 0.90, 0.90])[None]
            reference_taichi = python.integrate(
                F_taichi, python.initial_state(1))
            actual = taichi.integrate(F_taichi, python.initial_state(1))
            np.testing.assert_allclose(actual.first_piola, reference_taichi.first_piola,
                                       rtol=2.0e-8, atol=2.0e-7)
            np.testing.assert_allclose(actual.dP_dF, reference_taichi.dP_dF,
                                       rtol=2.0e-7, atol=2.0e-6)
            np.testing.assert_allclose(
                actual.state_trial.plastic_metric_inverse,
                reference_taichi.state_trial.plastic_metric_inverse,
                rtol=2.0e-8, atol=2.0e-9)


if __name__ == "__main__":
    unittest.main()
