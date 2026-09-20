from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from assemble import (  # noqa: E402
    ASSEMBLY_BACKENDS,
    UpdatedLagrangianRKPMAssembler,
)
from materials import (  # noqa: E402
    UpdatedLagrangianPunchNeoHookean,
)
from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from core import ComputationalModel  # noqa: E402
from core.tensor import strain_to_voigt, stress_to_voigt  # noqa: E402
from integration import NodalIntegrationData  # noqa: E402
from formulations.updated_lagrangian.kinematics import deviatoric  # noqa: E402
from assemble import numba_punch  # noqa: E402
from assemble import taichi_updated_lagrangian  # noqa: E402


def synthetic_3d_assembler(
        stabilization_scale=0.0, mode="none", assembly_backend="auto",
        assembly_threads=1, support_sizes=None, assembly_chunk_size=256):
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
    nodes = np.zeros((8, 3))
    model = ComputationalModel(
        nodes=nodes,
        integration_data=NodalIntegrationData(
            indices=np.arange(8),
            volumes=np.full(8, 0.125),
            first_moments=np.zeros((8, 3)),
            second_moments=np.tile(np.eye(3)*0.04, (8, 1, 1)),
        ),
    )
    supports = [np.arange(8, dtype=int) for _ in range(8)]
    gradients = [gradient.copy() for _ in range(8)]
    hessians = [hessian.copy() for _ in range(8)]
    if support_sizes is not None:
        if len(support_sizes) != 8:
            raise ValueError("support_sizes must contain one size per point")
        supports = [item[:size] for item, size in zip(supports, support_sizes)]
        gradients = [item[:size] for item, size in zip(gradients, support_sizes)]
        hessians = [item[:size] for item, size in zip(hessians, support_sizes)]
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=nodes,
        supports=supports,
        gradients=gradients,
        hessians=hessians,
    )
    return UpdatedLagrangianRKPMAssembler(
        model=model,
        approximation=approximation,
        material=UpdatedLagrangianPunchNeoHookean(80.194, 400889.806),
        stabilization_scale=stabilization_scale,
        stabilization_mode=mode,
        assembly_backend=assembly_backend,
        assembly_threads=assembly_threads,
        assembly_chunk_size=assembly_chunk_size)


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

    def finite_difference_tangent_derivative(
            self, deformation, channel, relative_step=1.0e-7):
        engineering = strain_to_voigt(
            0.5*(deformation.T @ deformation-np.eye(3)))
        step = relative_step*max(1.0, float(np.linalg.norm(engineering)))
        result = np.empty((6, 6, 6))
        for component in range(6):
            plus = engineering.copy()
            minus = engineering.copy()
            plus[component] += step
            minus[component] -= step
            plus_response = self.material._evaluate_from_engineering_strain(plus)
            minus_response = self.material._evaluate_from_engineering_strain(minus)
            plus_tangent = (
                plus_response.tangent_iso
                if channel == "isochoric" else plus_response.tangent)
            minus_tangent = (
                minus_response.tangent_iso
                if channel == "isochoric" else minus_response.tangent)
            result[:, :, component] = (
                plus_tangent-minus_tangent)/(2.0*step)
        return result

    def test_analytic_third_derivative_matches_finite_difference(self):
        deformations = (
            self.F,
            np.array([
                [1.0, 0.35, 0.0],
                [0.0, 0.9, 0.1],
                [0.05, 0.0, 1.0],
            ]),
            np.diag([1.25, 0.85, 0.95]),
        )
        for channel in ("total", "isochoric"):
            for deformation in deformations:
                with self.subTest(channel=channel, deformation=deformation):
                    analytic = self.material.tangent_derivative(
                        deformation, channel=channel, relative_step=1.0e-7)
                    finite = self.finite_difference_tangent_derivative(
                        deformation, channel=channel, relative_step=1.0e-7)
                    relative_error = (
                        np.linalg.norm(analytic-finite)/np.linalg.norm(finite))
                    self.assertLess(relative_error, 5.0e-6)

    def test_analytic_third_derivative_preserves_public_interface(self):
        first = self.material.tangent_derivative(
            self.F, channel="total", relative_step=1.0e-4)
        second = self.material.tangent_derivative(
            self.F, channel="total", relative_step=1.0e-8)
        self.assertEqual(first.shape, (6, 6, 6))
        np.testing.assert_array_equal(first, second)
        with self.assertRaisesRegex(ValueError, "channel"):
            self.material.tangent_derivative(self.F, channel="volumetric")
        with self.assertRaisesRegex(ValueError, "relative_step"):
            self.material.tangent_derivative(self.F, relative_step=0.0)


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

    def test_bsr_topology_and_storage_are_reused(self):
        assembler = synthetic_3d_assembler(
            1.0, "isochoric", assembly_backend="python")
        first = assembler.assemble(self.displacement, need_tangent=True)
        data_identity = id(first.tangent.data)
        first_values = first.tangent.data.copy()
        second = assembler.assemble(self.displacement, need_tangent=True)
        self.assertEqual(first.tangent.format, "bsr")
        self.assertEqual(first.tangent.blocksize, (3, 3))
        self.assertIs(first.tangent, second.tangent)
        self.assertEqual(id(second.tangent.data), data_identity)
        np.testing.assert_allclose(second.tangent.data, first_values)

    def test_explicit_assembly_backend_selection(self):
        self.assertEqual(ASSEMBLY_BACKENDS, ("python", "numba", "taichi_cpu"))
        python = synthetic_3d_assembler(0.0, "none", assembly_backend="python")
        self.assertEqual(python.assembly_backend_used, "python")
        shape_data = python.approximation.shape_data
        self.assertIs(python.support_offsets, shape_data.offsets)
        self.assertIs(python.flat_supports, shape_data.flat_supports)
        self.assertIs(python.flat_gradients, shape_data.flat_gradients)
        self.assertIs(python.flat_hessians, shape_data.flat_hessians)
        self.assertFalse(hasattr(python, "packed_supports"))
        if numba_punch.AVAILABLE:
            numba = synthetic_3d_assembler(0.0, "none", assembly_backend="numba")
            self.assertEqual(numba.assembly_backend_used, "numba")
            self.assertFalse(hasattr(numba, "packed_supports"))
        if taichi_updated_lagrangian.AVAILABLE:
            taichi = synthetic_3d_assembler(0.0, "none", assembly_backend="taichi_cpu")
            self.assertEqual(taichi.assembly_backend_used, "taichi_cpu")
            backend = taichi._taichi_backend
            self.assertFalse(hasattr(backend, "local_positions"))
            self.assertEqual(
                backend.block_positions.shape[0],
                taichi.local_block_positions.size)
            np.testing.assert_array_equal(
                backend.block_offsets.to_numpy(),
                taichi.local_block_offsets)
            np.testing.assert_array_equal(
                backend.block_positions.to_numpy(),
                taichi.local_block_positions)
            self.assertEqual(
                backend.material_kind,
                taichi_updated_lagrangian.MATERIAL_PUNCH_NEO_HOOKEAN)

    @unittest.skipUnless(numba_punch.AVAILABLE, "optional Numba is not installed")
    def test_numba_backend_matches_python_backend(self):
        cases = ((0.0, "none"), (1.0, "full"), (1.0, "isochoric"))
        for scale, mode in cases:
            with self.subTest(mode=mode):
                python_assembler = synthetic_3d_assembler(
                    scale, mode, assembly_backend="python")
                numba_assembler = synthetic_3d_assembler(
                    scale, mode, assembly_backend="numba", assembly_threads=2)
                python_state = python_assembler.assemble(
                    self.displacement, need_tangent=True)
                numba_state = numba_assembler.assemble(
                    self.displacement, need_tangent=True)
                np.testing.assert_allclose(
                    numba_state.internal_force, python_state.internal_force,
                    rtol=2.0e-12, atol=2.0e-9)
                np.testing.assert_allclose(
                    numba_state.tangent.toarray(),
                    python_state.tangent.toarray(),
                    rtol=2.0e-11, atol=2.0e-7)
                self.assertAlmostEqual(
                    numba_state.minimum_jacobian,
                    python_state.minimum_jacobian, places=13)
                self.assertAlmostEqual(
                    numba_state.strain_energy,
                    python_state.strain_energy, places=11)

    @unittest.skipUnless(
        taichi_updated_lagrangian.AVAILABLE and numba_punch.AVAILABLE,
        "optional Taichi and Numba are not installed")
    def test_ragged_support_pool_matches_across_backends_and_chunks(self):
        support_sizes = (4, 8, 5, 7, 6, 8, 4, 7)
        expected_offsets = np.concatenate(([0], np.cumsum(support_sizes)))
        for scale, mode in ((0.0, "none"), (0.7, "full"),
                            (0.7, "isochoric")):
            assemblers = {
                backend: synthetic_3d_assembler(
                    scale, mode, assembly_backend=backend,
                    assembly_threads=1, support_sizes=support_sizes,
                    assembly_chunk_size=3)
                for backend in ("python", "numba", "taichi_cpu")
            }
            reference = assemblers["python"].assemble(
                self.displacement, need_tangent=True)
            for backend, assembler in assemblers.items():
                with self.subTest(mode=mode, backend=backend):
                    np.testing.assert_array_equal(
                        assembler.support_offsets, expected_offsets)
                    self.assertEqual(assembler.maximum_support, 8)
                    result = assembler.assemble(
                        self.displacement, need_tangent=True)
                    np.testing.assert_allclose(
                        result.residual, reference.residual,
                        rtol=2.0e-11, atol=2.0e-9)
                    np.testing.assert_allclose(
                        result.tangent.toarray(), reference.tangent.toarray(),
                        rtol=2.0e-11, atol=2.0e-7)
                    self.assertAlmostEqual(
                        result.minimum_jacobian,
                        reference.minimum_jacobian, places=12)
                    self.assertAlmostEqual(
                        result.strain_energy,
                        reference.strain_energy, places=10)

    @unittest.skipUnless(
        taichi_updated_lagrangian.AVAILABLE and numba_punch.AVAILABLE,
        "optional Taichi and Numba are not installed")
    def test_backend_matrix_comparison_zero_and_finite_states(self):
        """Compare residuals and tangent directional derivatives by backend."""
        zero = np.zeros_like(self.displacement)
        states = (("zero", zero), ("finite", self.displacement))
        for scale, mode in ((0.0, "none"), (0.7, "full"), (0.7, "isochoric")):
            py = synthetic_3d_assembler(scale, mode, assembly_backend="python")
            nb = synthetic_3d_assembler(scale, mode, assembly_backend="numba")
            ti_backend = synthetic_3d_assembler(
                scale, mode, assembly_backend="taichi_cpu")
            for state_name, displacement in states:
                with self.subTest(state=state_name, mode=mode):
                    py_state = py.assemble(displacement, need_tangent=True)
                    nb_state = nb.assemble(displacement, need_tangent=True)
                    ti_state = ti_backend.assemble(displacement, need_tangent=False)
                    np.testing.assert_allclose(
                        nb_state.residual, py_state.residual, rtol=2e-11, atol=2e-9)
                    np.testing.assert_allclose(
                        ti_state.residual, py.assemble(displacement, need_tangent=False).residual,
                        rtol=2e-11, atol=2e-9)
                    self.assertAlmostEqual(
                        ti_state.minimum_jacobian, py_state.minimum_jacobian, places=12)
                    self.assertAlmostEqual(
                        ti_state.strain_energy, py_state.strain_energy, places=10)
                    direction = self.direction.ravel()
                    step = 2.0e-7
                    plus = py.assemble(displacement + step*self.direction, need_tangent=False).residual
                    minus = py.assemble(displacement - step*self.direction, need_tangent=False).residual
                    numerical = (plus - minus)/(2.0*step)
                    np.testing.assert_allclose(
                        py_state.tangent @ direction, numerical,
                        rtol=2e-5, atol=2e-6)
                    np.testing.assert_allclose(
                        nb_state.tangent @ direction, numerical,
                        rtol=2e-5, atol=2e-6)
                    if mode == "none":
                        ti_tangent_state = ti_backend.assemble(
                            displacement, need_tangent=True)
                    else:
                        # Stabilized punch tangents must stay in the Taichi
                        # backend instead of silently using the Python path.
                        with mock.patch.object(
                                ti_backend, "_assemble_reference",
                                side_effect=AssertionError(
                                    "stabilized Taichi tangent fell back")):
                            ti_tangent_state = ti_backend.assemble(
                                displacement, need_tangent=True)
                    np.testing.assert_allclose(
                        ti_tangent_state.tangent @ direction, numerical,
                        rtol=2e-5, atol=2e-6)
                    np.testing.assert_allclose(
                        ti_tangent_state.tangent.toarray(),
                        nb_state.tangent.toarray(),
                        rtol=2e-11, atol=2e-7)


if __name__ == "__main__":
    unittest.main()
