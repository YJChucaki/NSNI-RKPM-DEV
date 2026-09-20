"""Checks for finite-strain NSRKPM and NSRKPMDEV plastic assembly."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from assemble import (  # noqa: E402
    FiniteStrainNSRKPMAssembler,
    FiniteStrainNSRKPMDEVAssembler,
)
from core import ComputationalModel  # noqa: E402
from integration import NodalIntegrationData  # noqa: E402
from materials import FiniteStrainJ2Hencky  # noqa: E402


def make_assembler(cls):
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    support = np.array([0, 1])
    gradient = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    hessian = np.zeros((2, 3, 3))
    hessian[0, 0, 0] = 0.25
    hessian[1, 0, 0] = -0.25
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=nodes,
        supports=[support.copy(), support.copy()],
        values=[np.array([1.0, 0.0]), np.array([0.0, 1.0])],
        gradients=[gradient.copy(), np.array([[-0.35, 0.0, 0.0],
                                               [0.35, 0.0, 0.0]])],
        hessians=[hessian.copy(), hessian.copy()])
    model = ComputationalModel(
        nodes=nodes,
        integration_data=NodalIntegrationData(
            indices=np.array([0, 1]), volumes=np.array([0.5, 0.5]),
            first_moments=np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]]),
            second_moments=np.zeros((2, 3, 3))))
    material = FiniteStrainJ2Hencky(
        young_modulus=210_000.0, poisson_ratio=0.3,
        initial_yield_stress=100.0, linear_hardening=1_000.0)
    return cls(model, approximation, material)


class TestFiniteStrainStabilizedPlasticity(unittest.TestCase):
    def test_modes_have_finite_residual_and_consistent_tangent(self):
        u = np.zeros((2, 3))
        u[1] = [0.2, 0.08, 0.0]
        direction = np.array([[0.2, -0.1, 0.0], [-0.1, 0.15, 0.0]])
        for cls in (FiniteStrainNSRKPMAssembler,
                    FiniteStrainNSRKPMDEVAssembler):
            with self.subTest(mode=cls.__name__):
                assembler = make_assembler(cls)
                state = assembler.initial_state()
                result = assembler.assemble(u, state)
                h = 2.0e-6
                plus = assembler.assemble(u+h*direction, state,
                                           need_tangent=False)
                minus = assembler.assemble(u-h*direction, state,
                                            need_tangent=False)
                numerical = (plus.internal_force-minus.internal_force)/(2*h)
                analytical = result.tangent@direction.reshape(-1)
                error = np.linalg.norm(numerical-analytical)/max(
                    1.0, np.linalg.norm(numerical))
                self.assertTrue(np.all(np.isfinite(result.internal_force)))
                self.assertLess(error, 2.0e-5)
                np.testing.assert_allclose(
                    state.equivalent_plastic_strain, 0.0)

    def test_full_and_deviatoric_channels_are_distinct(self):
        u = np.zeros((2, 3))
        u[1, 0] = 0.2
        full = make_assembler(FiniteStrainNSRKPMAssembler)
        dev = make_assembler(FiniteStrainNSRKPMDEVAssembler)
        rf = full.assemble(u, full.initial_state(), need_tangent=False)
        rd = dev.assemble(u, dev.initial_state(), need_tangent=False)
        self.assertGreater(np.linalg.norm(rf.internal_force-rd.internal_force),
                           1.0e-8)


if __name__ == "__main__":
    unittest.main()
