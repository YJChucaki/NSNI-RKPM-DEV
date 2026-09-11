from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from assemble import TotalLagrangianRKPMAssembler  # noqa: E402
from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from core import ComputationalModel  # noqa: E402
from integration import NodalIntegrationData  # noqa: E402
from materials import NeoHookean  # noqa: E402


def synthetic_plane_strain_assembler(
        stabilization_scale, stabilization_mode="isochoric"):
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
    volume = np.zeros(4)
    volume[0] = 0.7
    first = np.zeros((4, 2))
    first[0] = [0.07, -0.04]
    second = np.zeros((4, 2, 2))
    second[0] = [[0.11, 0.025], [0.025, 0.08]]
    model = ComputationalModel(
        nodes=np.zeros((4, 2)),
        integration_data=NodalIntegrationData(
            indices=np.array([0]), volumes=volume,
            first_moments=first, second_moments=second))
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=model.nodes,
        supports=supports,
        gradients=gradients,
        hessians=hessians,
    )
    return TotalLagrangianRKPMAssembler(
        model=model,
        approximation=approximation,
        material=NeoHookean.from_young_poisson(1000.0, 0.3),
        stabilization_scale=stabilization_scale,
        stabilization_mode=stabilization_mode)


class TestHyperelasticAssembly(unittest.TestCase):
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

    def check_directional_tangent(
            self, stabilization_scale, stabilization_mode="isochoric"):
        assembler = synthetic_plane_strain_assembler(
            stabilization_scale, stabilization_mode)
        result = assembler.assemble(self.displacement, need_tangent=True)
        step = 2.0e-7
        plus = assembler.assemble(
            self.displacement+step*self.direction, need_tangent=False).residual
        minus = assembler.assemble(
            self.displacement-step*self.direction, need_tangent=False).residual
        finite_difference = (plus-minus)/(2.0*step)
        tangent_action = result.tangent @ self.direction.ravel()
        np.testing.assert_allclose(
            finite_difference, tangent_action, rtol=2.0e-6, atol=2.0e-7)

    def test_unstabilized_tangent(self):
        self.check_directional_tangent(0.0)

    def test_full_moment_isochoric_stabilization_tangent(self):
        self.check_directional_tangent(0.8)

    def test_full_material_stabilization_tangent(self):
        self.check_directional_tangent(0.8, "full")

    def test_none_mode_ignores_positive_scale(self):
        self.check_directional_tangent(0.8, "none")

    def test_affine_field_has_zero_stabilization_residual(self):
        unstabilized = synthetic_plane_strain_assembler(0.0)
        stabilized = synthetic_plane_strain_assembler(1.0)
        # A constant coefficient vector gives F=I and F_,a=0 because the
        # synthetic gradient and Hessian arrays both sum to zero.
        translation = np.tile([0.2, -0.1], (4, 1))
        residual_0 = unstabilized.assemble(translation, need_tangent=False).residual
        residual_1 = stabilized.assemble(translation, need_tangent=False).residual
        np.testing.assert_allclose(residual_1-residual_0, 0.0, atol=1.0e-12)

    def test_adapter_uses_existing_2d_rkpm_reference_geometry(self):
        # Consume the typed sin-cos case directly.  The old stepwise geometry
        # setup is intentionally no longer part of the benchmark contract.
        case_root = (Path(__file__).resolve().parents[1]/"benchmark"
                     /"sin-cos")
        sys.path.insert(0, str(case_root/"main"))
        from run_sin_cos import CaseConfig, run_case

        problem = run_case(CaseConfig(
            mesh_path=case_root/"msh"/"sin_cos_tri_uniform_11.msh",
            method="NIRKPM",
            boundary_enforcement="direct",
        ))
        assembler = TotalLagrangianRKPMAssembler(
            problem.solution.model, problem.solution.approximation,
            NeoHookean.from_young_poisson(1000.0, 0.3),
            stabilization_scale=1.0)
        zero = np.zeros((problem.solution.model.number_of_nodes, 2))
        state = assembler.assemble(
            zero, external_force=-assembler.model_external_force,
            need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-10)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=14)
        self.assertEqual(
            state.tangent.shape,
            (2*problem.solution.model.number_of_nodes,
             2*problem.solution.model.number_of_nodes))


if __name__ == "__main__":
    unittest.main()
