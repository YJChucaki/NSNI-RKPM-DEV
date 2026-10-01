"""Reference-form assembly checks for finite-strain plasticity."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from approximation.meshfree import RKPM2D, RKPMOptions  # noqa: E402
from assemble import (  # noqa: E402
    FiniteStrainNIRKPMAssembler,
    FiniteStrainPlasticityRKPMAssembler,
    FiniteStrainSpatialRKPMAssembler,
    NumbaFiniteStrainNIRKPMAssembler,
)
from core import ComputationalModel  # noqa: E402
from integration import (  # noqa: E402
    BackgroundCell,
    GaussIntegrationData,
    NodalIntegrationData,
)
from materials import FiniteStrainJ2Hencky  # noqa: E402
from materials import NumbaFiniteStrainJ2Hencky  # noqa: E402
from preprocessing import CellBlock, MeshData, nodal_integration_from_mesh  # noqa: E402


def fixture():
    point = np.array([[0.0, 0.0, 0.0]])
    supports = [np.array([0, 1])]
    gradients = [np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])]
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=point, supports=supports, gradients=gradients,
        hessians=[np.zeros((2, 3, 3))])
    model = ComputationalModel(
        nodes=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        integration_data=GaussIntegrationData(
            2, (BackgroundCell(np.array([0, 1]), point, np.array([1.0])),)))
    material = FiniteStrainJ2Hencky(
        young_modulus=210_000.0, poisson_ratio=0.3,
        initial_yield_stress=100.0, linear_hardening=1_000.0)
    return FiniteStrainPlasticityRKPMAssembler(model, approximation, material)


def nirkpm_fixture():
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    support = np.array([0, 1])
    gradient = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=nodes,
        supports=[support.copy(), support.copy()],
        gradients=[gradient.copy(), gradient.copy()],
        hessians=[np.zeros((2, 3, 3)), np.zeros((2, 3, 3))])
    model = ComputationalModel(
        nodes=nodes,
        integration_data=NodalIntegrationData(
            indices=np.array([0, 1]), volumes=np.array([0.5, 0.5]),
            first_moments=np.zeros((2, 3)),
            second_moments=np.zeros((2, 3, 3))))
    material = FiniteStrainJ2Hencky(
        young_modulus=210_000.0, poisson_ratio=0.3,
        initial_yield_stress=100.0, linear_hardening=1_000.0)
    return FiniteStrainNIRKPMAssembler(model, approximation, material)


class TestFiniteStrainAssembly(unittest.TestCase):
    def test_nirkpm_real_rkpm_affine_field_and_tangent(self):
        coordinates = np.linspace(-1.0, 1.0, 5)
        x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
        nodes = np.column_stack((x.ravel(), y.ravel()))
        node_id = np.arange(25).reshape(5, 5)
        connectivity = []
        for i in range(4):
            for j in range(4):
                connectivity.append([
                    node_id[i, j], node_id[i+1, j],
                    node_id[i+1, j+1], node_id[i, j+1],
                ])
        mesh = MeshData(
            nodes, (CellBlock("quad", np.asarray(connectivity)),))
        model = ComputationalModel(
            nodes=nodes, integration_data=nodal_integration_from_mesh(mesh))
        approximation = RKPM2D(RKPMOptions(
            horizon=2.5*(coordinates[1]-coordinates[0]),
            order=2, kernel_geometry="tensor-product")).evaluate(model)
        material = FiniteStrainJ2Hencky(
            young_modulus=210_000.0, poisson_ratio=0.3,
            initial_yield_stress=100.0, linear_hardening=1_000.0)
        assembler = FiniteStrainNIRKPMAssembler(
            model, approximation, material)
        displacement_gradient = np.array([[0.08, 0.03], [0.01, -0.02]])
        coefficients = nodes@displacement_gradient.T
        result = assembler.assemble(coefficients, assembler.initial_state())
        expected_F = np.eye(3)
        expected_F[:2, :2] += displacement_gradient
        np.testing.assert_allclose(
            result.deformation_gradients,
            np.broadcast_to(expected_F, result.deformation_gradients.shape),
            rtol=1.0e-10, atol=1.0e-11)
        self.assertTrue(np.all(
            result.state_trial.equivalent_plastic_strain > 0.0))
        rng = np.random.default_rng(7)
        direction = rng.normal(size=coefficients.shape)
        direction /= np.linalg.norm(direction)
        h = 2.0e-7
        plus = assembler.assemble(
            coefficients+h*direction, assembler.initial_state(),
            need_tangent=False)
        minus = assembler.assemble(
            coefficients-h*direction, assembler.initial_state(),
            need_tangent=False)
        numerical = (plus.internal_force-minus.internal_force)/(2.0*h)
        analytical = result.tangent@direction.reshape(-1)
        error = np.linalg.norm(numerical-analytical)/max(
            1.0, np.linalg.norm(analytical))
        self.assertLess(error, 2.0e-5)

    def test_nirkpm_direct_nodal_assembly_matches_base_integral(self):
        gauss = fixture()
        nirkpm = nirkpm_fixture()
        u = np.zeros((2, 3)); u[1, 0] = 0.2
        gauss_result = gauss.assemble(u, gauss.initial_state())
        nodal_result = nirkpm.assemble(u, nirkpm.initial_state())
        self.assertEqual(nirkpm.integration_method, "NIRKPM")
        np.testing.assert_array_equal(nodal_result.active_point_ids, [0, 1])
        np.testing.assert_allclose(
            nodal_result.internal_force, gauss_result.internal_force)
        np.testing.assert_allclose(
            nodal_result.tangent.toarray(), gauss_result.tangent.toarray())
        np.testing.assert_allclose(
            nodal_result.state_trial.equivalent_plastic_strain,
            np.repeat(gauss_result.state_trial.equivalent_plastic_strain, 2))

    def test_numba_nirkpm_assembly_matches_python_material(self):
        python_assembler = nirkpm_fixture()
        nodes = python_assembler.model.nodes
        approximation = python_assembler.approximation
        model = python_assembler.model
        material = NumbaFiniteStrainJ2Hencky(
            young_modulus=210_000.0, poisson_ratio=0.3,
            initial_yield_stress=100.0, linear_hardening=1_000.0)
        compiled_assembler = NumbaFiniteStrainNIRKPMAssembler(
            model, approximation, material)
        u = np.zeros_like(nodes)
        u[1, 0] = 0.2
        expected = python_assembler.assemble(u, python_assembler.initial_state())
        actual = compiled_assembler.assemble(u, compiled_assembler.initial_state())
        np.testing.assert_allclose(actual.internal_force, expected.internal_force,
                                   rtol=2.0e-12, atol=2.0e-11)
        np.testing.assert_allclose(actual.tangent.toarray(), expected.tangent.toarray(),
                                   rtol=2.0e-12, atol=2.0e-11)
        np.testing.assert_allclose(
            actual.state_trial.equivalent_plastic_strain,
            expected.state_trial.equivalent_plastic_strain,
            rtol=2.0e-12, atol=2.0e-11)

    def test_nirkpm_requires_nodal_integration(self):
        gauss = fixture()
        with self.assertRaisesRegex(ValueError, "direct nodal"):
            FiniteStrainNIRKPMAssembler(
                gauss.model, gauss.approximation, gauss.material)

    def test_reference_force_and_tangent_match_difference(self):
        assembler = fixture()
        state = assembler.initial_state()
        u = np.zeros((2, 3)); u[1, 0] = 0.2
        result = assembler.assemble(u, state)
        direction = np.zeros_like(u); direction[1, 0] = 1.0
        h = 1.0e-6
        plus = assembler.assemble(u+h*direction, state)
        minus = assembler.assemble(u-h*direction, state)
        numerical = (plus.internal_force-minus.internal_force)/(2.0*h)
        analytical = result.tangent@direction.reshape(-1)
        self.assertLess(
            np.linalg.norm(numerical-analytical)
            /max(1.0, np.linalg.norm(analytical)), 2.0e-5)
        self.assertGreater(result.plastic_point_count, 0)

    def test_repeated_trial_assembly_does_not_accumulate_history(self):
        assembler = fixture()
        state = assembler.initial_state()
        u = np.zeros((2, 3)); u[1, 0] = 0.2
        first = assembler.assemble(u, state)
        second = assembler.assemble(u, state)
        np.testing.assert_allclose(
            first.state_trial.equivalent_plastic_strain,
            second.state_trial.equivalent_plastic_strain)
        np.testing.assert_allclose(first.internal_force, second.internal_force)
        np.testing.assert_allclose(state.equivalent_plastic_strain, 0.0)

    def test_plane_strain_embeds_full_three_dimensional_material(self):
        point = np.array([[0.0, 0.0]])
        approximation = RkpmApproximationData.from_arrays(
            evaluation_points=point, supports=[np.array([0, 1])],
            gradients=[np.array([[-0.5, 0.0], [0.5, 0.0]])],
            hessians=[np.zeros((2, 2, 2))])
        model = ComputationalModel(
            nodes=np.array([[0.0, 0.0], [1.0, 0.0]]),
            integration_data=GaussIntegrationData(
                2, (BackgroundCell(np.array([0, 1]), point, np.array([1.0])),)))
        material = FiniteStrainJ2Hencky(
            young_modulus=210_000.0, poisson_ratio=0.3,
            initial_yield_stress=100.0, linear_hardening=1_000.0)
        assembler = FiniteStrainPlasticityRKPMAssembler(model, approximation, material)
        u = np.zeros((2, 2)); u[1, 0] = 0.2
        result = assembler.assemble(u, assembler.initial_state())
        self.assertEqual(result.tangent.shape, (4, 4))
        self.assertAlmostEqual(result.deformation_gradients[0, 2, 2], 1.0)
        self.assertTrue(np.all(np.isfinite(result.material_response.cauchy)))

    def test_spatial_and_reference_weak_forms_are_equivalent(self):
        reference = fixture()
        spatial = FiniteStrainSpatialRKPMAssembler(
            reference.model, reference.approximation, reference.material)
        state = reference.initial_state()
        u = np.zeros((2, 3)); u[1] = [0.25, 0.15, 0.0]
        ref = reference.assemble(u, state)
        spa = spatial.assemble(u, state)
        np.testing.assert_allclose(spa.internal_force, ref.internal_force,
                                   rtol=1.0e-10, atol=1.0e-8)
        np.testing.assert_allclose(spa.tangent.toarray(), ref.tangent.toarray(),
                                   rtol=1.0e-8, atol=1.0e-6)
        np.testing.assert_allclose(
            spa.state_trial.plastic_metric_inverse,
            ref.state_trial.plastic_metric_inverse)

if __name__ == "__main__":
    unittest.main()
