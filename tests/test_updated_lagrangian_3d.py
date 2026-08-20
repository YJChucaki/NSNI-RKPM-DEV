from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"common"))

from updated_lagrangian import (  # noqa: E402
    UpdatedLagrangianRKPMAssembler,
    UpdatedLagrangianPunchNeoHookean,
)
from updated_lagrangian.voigt import strain_to_voigt, stress_to_voigt  # noqa: E402
from updated_lagrangian.kinematics import deviatoric  # noqa: E402


def synthetic_3d_assembler(stabilization_scale=0.0, mode="none"):
    signs = np.array([
        [sx, sy, sz]
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)])
    gradient = signs/8.0
    hessian = np.zeros((8, 3, 3))
    for particle, (sx, sy, sz) in enumerate(signs):
        hessian[particle, 0, 1] = hessian[particle, 1, 0] = sx*sy/8.0
        hessian[particle, 0, 2] = hessian[particle, 2, 0] = sx*sz/8.0
        hessian[particle, 1, 2] = hessian[particle, 2, 1] = sy*sz/8.0
    return UpdatedLagrangianRKPMAssembler(
        supports=[np.arange(8, dtype=int) for _ in range(8)],
        gradients=[gradient.copy() for _ in range(8)],
        hessians=[hessian.copy() for _ in range(8)],
        integration_volume=np.full(8, 0.125),
        centered_second_moment=np.tile(np.eye(3)*0.04, (8, 1, 1)),
        material=UpdatedLagrangianPunchNeoHookean(80.194, 400889.806),
        stabilization_scale=stabilization_scale,
        stabilization_mode=mode,
        dimension=3)


class TestUpdatedLagrangianPunchMaterial(unittest.TestCase):
    def setUp(self):
        self.material = UpdatedLagrangianPunchNeoHookean(80.194, 400889.806)
        self.F = np.array([
            [1.03, 0.04, -0.01],
            [0.02, 0.98, 0.03],
            [0.01, -0.02, 0.995],
        ])

    def test_exact_punch_cauchy_stress_and_deviatoric_channel(self):
        response = self.material.evaluate(self.F)
        J = np.linalg.det(self.F)
        b = self.F @ self.F.T
        expected = (
            self.material.lame_lambda*np.log(J)*np.eye(3)
            + self.material.shear_modulus*(b-np.eye(3)))/J
        np.testing.assert_allclose(response.cauchy, expected, rtol=2e-13, atol=2e-10)
        np.testing.assert_allclose(
            response.cauchy_iso,
            self.material.shear_modulus*(b-np.trace(b)*np.eye(3)/3.0)/J,
            rtol=2e-13, atol=2e-10)
        self.assertAlmostEqual(float(np.trace(response.cauchy_iso)), 0.0, places=10)

    def test_batched_deviatoric_projection(self):
        tensors = np.stack((self.F, self.F.T, self.F @ self.F.T))
        projected = deviatoric(tensors)
        self.assertEqual(projected.shape, tensors.shape)
        np.testing.assert_allclose(
            np.trace(projected, axis1=-2, axis2=-1), 0.0, atol=2.0e-16)
        for index, tensor in enumerate(tensors):
            np.testing.assert_allclose(projected[index], deviatoric(tensor))

    def test_punch_energy_stress_and_tangent_derivatives(self):
        response = self.material.evaluate(self.F)
        engineering = strain_to_voigt(
            0.5*(self.F.T @ self.F-np.eye(3)))
        direction = np.array([0.17, -0.08, 0.04, 0.06, -0.03, 0.02])
        step = 1.0e-7
        plus = self.material._evaluate_from_engineering_strain(
            engineering+step*direction)
        minus = self.material._evaluate_from_engineering_strain(
            engineering-step*direction)
        energy_derivative = (plus.energy-minus.energy)/(2.0*step)
        self.assertAlmostEqual(
            energy_derivative,
            float(stress_to_voigt(response.second_piola) @ direction),
            places=4)
        stress_derivative = (
            stress_to_voigt(plus.second_piola)
            - stress_to_voigt(minus.second_piola))/(2.0*step)
        np.testing.assert_allclose(
            stress_derivative, response.tangent @ direction,
            rtol=3.0e-6, atol=3.0e-4)


class TestUpdatedLagrangianThreeDimensionalAssembly(unittest.TestCase):
    def setUp(self):
        self.displacement = np.array([
            [0.010, -0.005, 0.004], [-0.006, 0.008, -0.003],
            [0.004, 0.002, -0.007], [-0.003, -0.004, 0.006],
            [0.007, -0.002, 0.003], [-0.005, 0.004, -0.002],
            [0.002, -0.006, 0.005], [-0.004, 0.003, -0.004],
        ])
        self.direction = np.array([
            [0.003, -0.002, 0.001], [-0.001, 0.002, -0.002],
            [0.002, 0.001, -0.001], [-0.002, -0.001, 0.002],
            [0.001, -0.002, 0.001], [-0.002, 0.001, -0.001],
            [0.001, -0.001, 0.002], [-0.001, 0.002, -0.002],
        ])

    def check_tangent(self, scale, mode):
        assembler = synthetic_3d_assembler(scale, mode)
        state = assembler.assemble(self.displacement, need_tangent=True)
        step = 2.0e-7
        plus = assembler.assemble(
            self.displacement+step*self.direction,
            need_tangent=False).residual
        minus = assembler.assemble(
            self.displacement-step*self.direction,
            need_tangent=False).residual
        numerical = (plus-minus)/(2.0*step)
        analytical = state.tangent @ self.direction.ravel()
        np.testing.assert_allclose(
            numerical, analytical, rtol=2.0e-5, atol=2.0e-6)

    def test_standard_3d_spatial_tangent(self):
        self.check_tangent(0.0, "none")

    def test_full_stabilized_3d_spatial_tangent(self):
        self.check_tangent(0.7, "full")

    def test_deviatoric_stabilized_3d_spatial_tangent(self):
        self.check_tangent(0.7, "isochoric")

    def test_reference_configuration_is_stress_free(self):
        assembler = synthetic_3d_assembler(0.7, "isochoric")
        state = assembler.assemble(np.zeros((8, 3)), need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-9)
        self.assertEqual(state.tangent.shape, (24, 24))
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)


if __name__ == "__main__":
    unittest.main()
