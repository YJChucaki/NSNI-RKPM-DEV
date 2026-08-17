from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"common"))

from updated_lagrangian import (  # noqa: E402
    ULNewtonOptions,
    UpdatedLagrangianNewtonSolver,
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianRKPMAssembler,
)
from updated_lagrangian.voigt import (  # noqa: E402
    strain_to_voigt,
    stress_to_voigt,
)


def synthetic_spatial_assembler(
        stabilization_scale: float, stabilization_mode: str = "isochoric"):
    gradients_at_point = np.array([
        [-0.5, -0.4],
        [0.5, -0.3],
        [0.4, 0.5],
        [-0.4, 0.2],
    ])
    hessians_at_point = np.array([
        [[0.10, 0.02], [0.02, -0.05]],
        [[-0.03, 0.04], [0.04, 0.02]],
        [[0.02, -0.01], [-0.01, 0.03]],
        [[-0.09, -0.05], [-0.05, 0.00]],
    ])
    supports = [np.arange(4, dtype=int) for _ in range(4)]
    gradients = [gradients_at_point.copy() for _ in range(4)]
    hessians = [hessians_at_point.copy() for _ in range(4)]
    volume = np.full(4, 0.175)
    moment = np.tile(
        np.array([[0.11, 0.025], [0.025, 0.08]]), (4, 1, 1))
    return UpdatedLagrangianRKPMAssembler(
        supports=supports,
        gradients=gradients,
        hessians=hessians,
        integration_volume=volume,
        centered_second_moment=moment,
        material=UpdatedLagrangianNeoHookean(384.615384615, 833.333333333),
        stabilization_scale=stabilization_scale,
        stabilization_mode=stabilization_mode,
    )


class TestUpdatedLagrangianMaterial(unittest.TestCase):
    def setUp(self):
        self.material = UpdatedLagrangianNeoHookean(80.1938, 400942.0)

    def test_reference_state_and_cauchy_split(self):
        response = self.material.evaluate(np.eye(3))
        np.testing.assert_allclose(response.cauchy, 0.0, atol=1.0e-11)
        self.assertAlmostEqual(response.energy, 0.0, places=12)
        F = np.array([
            [1.07, 0.08, 0.0],
            [0.01, 0.96, 0.0],
            [0.0, 0.0, 1.0],
        ])
        response = self.material.evaluate(F)
        self.assertAlmostEqual(np.trace(response.cauchy_iso), 0.0, places=10)
        spherical = np.trace(response.cauchy_vol)*np.eye(3)/3.0
        np.testing.assert_allclose(response.cauchy_vol, spherical, atol=2.0e-10)

    def test_pk2_tangent_directional_derivative(self):
        F = np.array([
            [1.04, 0.08, 0.0],
            [0.02, 0.97, 0.0],
            [0.0, 0.0, 1.0],
        ])
        response = self.material.evaluate(F)
        engineering = strain_to_voigt(0.5*(F.T @ F-np.eye(3)))
        direction = np.array([0.2, -0.1, 0.03, 0.06, -0.02, 0.01])
        step = 1.0e-7
        plus = self.material._evaluate_from_engineering_strain(
            engineering+step*direction)
        minus = self.material._evaluate_from_engineering_strain(
            engineering-step*direction)
        numerical = (
            stress_to_voigt(plus.second_piola)
            - stress_to_voigt(minus.second_piola))/(2.0*step)
        np.testing.assert_allclose(
            numerical, response.tangent @ direction,
            rtol=2.0e-6, atol=2.0e-5)


class TestUpdatedLagrangianAssembly(unittest.TestCase):
    def setUp(self):
        self.displacement = np.array([
            [0.02, -0.01],
            [0.05, 0.01],
            [-0.01, 0.04],
            [0.00, -0.02],
        ])
        self.direction = np.array([
            [0.013, -0.009],
            [-0.006, 0.011],
            [0.008, 0.004],
            [-0.010, -0.005],
        ])

    def check_tangent(self, stabilization_scale, stabilization_mode="isochoric"):
        assembler = synthetic_spatial_assembler(
            stabilization_scale, stabilization_mode)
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
            numerical, analytical, rtol=8.0e-6, atol=3.0e-7)

    def test_standard_spatial_tangent(self):
        self.check_tangent(0.0)

    def test_standard_spatial_residual_matches_reference_pk2_form(self):
        assembler = synthetic_spatial_assembler(0.0)
        state = assembler.assemble(self.displacement, need_tangent=False)
        gradient = assembler.gradients[0]
        F = np.eye(3)
        F[:2, :2] += self.displacement.T @ gradient
        response = assembler.material.evaluate(F)
        expected = np.zeros((4, 2))
        for particle in range(4):
            reference_gradient = np.zeros(3)
            reference_gradient[:2] = gradient[particle]
            expected[particle] = (
                0.7*(F @ response.second_piola @ reference_gradient)[:2])
        np.testing.assert_allclose(
            state.internal_force, expected.ravel(), rtol=2.0e-13, atol=2.0e-13)

    def test_isochoric_stabilization_consistent_tangent(self):
        self.check_tangent(0.8)

    def test_full_stabilization_consistent_tangent(self):
        self.check_tangent(0.8, "full")

    def test_none_mode_disables_stabilization(self):
        assembler = synthetic_spatial_assembler(0.8, "none")
        reference = synthetic_spatial_assembler(0.0, "isochoric")
        np.testing.assert_allclose(
            assembler.assemble(self.displacement, need_tangent=False).residual,
            reference.assemble(self.displacement, need_tangent=False).residual,
            atol=1.0e-12)

    def test_rigid_translation_is_stress_free(self):
        assembler = synthetic_spatial_assembler(1.0)
        translation = np.tile([0.2, -0.1], (4, 1))
        state = assembler.assemble(translation, need_tangent=False)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-10)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=13)

    def test_independent_newton_solver(self):
        assembler = synthetic_spatial_assembler(0.0)
        force = np.zeros(assembler.num_dofs)
        free_dof = 2
        force[free_dof] = 0.02
        fixed = np.setdiff1d(np.arange(assembler.num_dofs), [free_dof])
        reported_iterations = []
        solver = UpdatedLagrangianNewtonSolver(
            assembler, force, fixed_dofs=fixed,
            options=ULNewtonOptions(
                load_steps=2, maximum_iterations=15,
                residual_tolerance=1.0e-10),
            iteration_callback=reported_iterations.append)
        result = solver.solve()
        self.assertEqual(reported_iterations, list(result.iterations))
        state = assembler.assemble(
            result.displacement_coefficients,
            external_force=force, need_tangent=False)
        self.assertLess(abs(state.residual[free_dof]), 1.0e-9)
        self.assertGreater(
            result.displacement_coefficients.ravel()[free_dof], 0.0)


if __name__ == "__main__":
    unittest.main()
