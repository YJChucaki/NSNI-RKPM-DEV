"""P2.1 verification for full-integration HEX8 linear elasticity."""

import unittest
from dataclasses import replace

import numpy as np

from approximation.fem import Hex8
from assemble import LinearElasticHex8Assembler
from core import BodyForce
from integration import tensor_product_gauss_rule
from materials import LinearElasticIsotropic
from preprocessing import (
    build_model,
    create_structured_hex8_mesh,
    gauss_integration_from_mesh,
)


def full_integration_problem(intervals=(1, 1, 1)):
    mesh = create_structured_hex8_mesh([0, 0, 0], [1, 1, 1], intervals)
    integration = gauss_integration_from_mesh(mesh, order=2)
    model = build_model(mesh, integration_data=integration)
    reference, _ = tensor_product_gauss_rule(2, 3)
    approximation = Hex8().evaluate_reference(model, reference)
    material = LinearElasticIsotropic.from_young_poisson(1200.0, 0.3)
    return model, approximation, material.three_dimensional_matrix


def engineering_strain(displacement_gradient):
    gradient = np.asarray(displacement_gradient)
    return np.array([
        gradient[0, 0], gradient[1, 1], gradient[2, 2],
        gradient[0, 1]+gradient[1, 0],
        gradient[1, 2]+gradient[2, 1],
        gradient[0, 2]+gradient[2, 0],
    ])


class TestHex8FullIntegrationAssembly(unittest.TestCase):
    def test_rejects_one_point_rule(self):
        mesh = create_structured_hex8_mesh([0, 0, 0], [1, 1, 1], (1, 1, 1))
        model = build_model(mesh, integration_data=gauss_integration_from_mesh(mesh, order=1))
        approximation = Hex8().evaluate_reference(model, [[0., 0., 0.]])
        with self.assertRaisesRegex(ValueError, "standard Gauss points"):
            LinearElasticHex8Assembler(model, approximation, np.eye(6))

    def test_rejects_wrong_reference_rule_and_weights(self):
        model, approximation, material = full_integration_problem()
        with self.assertRaisesRegex(ValueError, "standard Gauss"):
            LinearElasticHex8Assembler(model, replace(
                approximation, reference_points=approximation.reference_points*.5), material)
        model.integration_data.cells[0].weights[:] *= 2.
        with self.assertRaisesRegex(ValueError, "weights"):
            LinearElasticHex8Assembler(model, approximation, material)

    def test_integrates_declared_body_force(self):
        model, approximation, material = full_integration_problem()
        model = replace(model, loads=(BodyForce([1., 2., 3.]),))
        result = LinearElasticHex8Assembler(
            model, approximation, material).assemble()
        force = result.external_force.reshape(-1, 3)
        np.testing.assert_allclose(force, np.tile([1., 2., 3.], (8, 1))/8.)
        np.testing.assert_allclose(force.sum(axis=0), [1., 2., 3.])

    def test_rejects_stale_geometry_and_connectivity(self):
        model, approximation, material = full_integration_problem()
        with self.assertRaisesRegex(ValueError, "current model geometry"):
            LinearElasticHex8Assembler(replace(model, nodes=2.*model.nodes),
                                       approximation, material)
        model.cells[0].connectivity[0, [0, 1]] = model.cells[0].connectivity[0, [1, 0]]
        with self.assertRaisesRegex(ValueError, "current model cells"):
            LinearElasticHex8Assembler(model, approximation, material)

    def test_revalidates_geometry_mutated_after_construction(self):
        model, approximation, material = full_integration_problem()
        assembler = LinearElasticHex8Assembler(model, approximation, material)
        model.nodes[:] *= 2.
        with self.assertRaisesRegex(ValueError, "current model geometry"):
            assembler.assemble()

    def test_rejects_stale_gradients_even_with_updated_physical_points(self):
        model, approximation, material = full_integration_problem()
        changed = replace(model, nodes=2.*model.nodes)
        cell = changed.integration_data.cells[0]
        cell.points[:] *= 2.
        cell.weights[:] *= 8.
        stale = replace(approximation, evaluation_points=2.*approximation.evaluation_points)
        with self.assertRaisesRegex(ValueError, "shape data is stale"):
            LinearElasticHex8Assembler(changed, stale, material)

    def test_accepts_consistently_permuted_full_rule(self):
        model, approximation, material = full_integration_problem()
        expected = LinearElasticHex8Assembler(model, approximation, material).assemble().stiffness
        cell = model.integration_data.cells[0]
        cell.points[:] = cell.points[::-1]
        cell.weights[:] = cell.weights[::-1]
        reordered = Hex8().evaluate_reference(model, approximation.reference_points[::-1])
        actual = LinearElasticHex8Assembler(model, reordered, material).assemble().stiffness
        np.testing.assert_allclose(actual.toarray(), expected.toarray(), atol=1.e-12)

    def test_single_element_stiffness_is_symmetric_with_six_rigid_modes(self):
        model, approximation, material = full_integration_problem()
        result = LinearElasticHex8Assembler(
            model, approximation, material).assemble()
        stiffness = result.stiffness.toarray()
        self.assertEqual(stiffness.shape, (24, 24))
        np.testing.assert_allclose(stiffness, stiffness.T, atol=1.0e-12)
        eigenvalues = np.linalg.eigvalsh(stiffness)
        tolerance = 1.0e-10*np.max(eigenvalues)
        self.assertEqual(np.count_nonzero(eigenvalues < tolerance), 6)
        np.testing.assert_array_equal(result.external_force, np.zeros(24))

    def test_affine_displacement_energy_matches_continuum(self):
        model, approximation, material = full_integration_problem()
        stiffness = LinearElasticHex8Assembler(
            model, approximation, material).assemble().stiffness
        gradient = np.array([
            [0.02, 0.01, -0.005],
            [-0.004, -0.01, 0.006],
            [0.002, -0.003, 0.015],
        ])
        displacement = model.nodes @ gradient.T
        strain = engineering_strain(gradient)
        discrete = 0.5*displacement.ravel() @ stiffness @ displacement.ravel()
        continuum = 0.5*strain @ material @ strain
        self.assertAlmostEqual(discrete, continuum, places=12)

    def test_multielement_affine_patch_has_zero_interior_residual(self):
        model, approximation, material = full_integration_problem((2, 2, 2))
        stiffness = LinearElasticHex8Assembler(
            model, approximation, material).assemble().stiffness
        gradient = np.array([
            [0.01, 0.004, 0.0],
            [-0.002, -0.006, 0.003],
            [0.001, 0.002, 0.008],
        ])
        displacement = model.nodes @ gradient.T
        residual = (stiffness @ displacement.ravel()).reshape(-1, 3)
        interior = np.flatnonzero(np.all(np.isclose(model.nodes, 0.5), axis=1))
        np.testing.assert_allclose(residual[interior], 0.0, atol=2.0e-13)
        np.testing.assert_allclose(residual.sum(axis=0), 0.0, atol=2.0e-12)

    def test_distorted_multielement_patch_preserves_constant_strain(self):
        mesh = create_structured_hex8_mesh([0, 0, 0], [1, 1, 1], (2, 2, 2))
        interior = np.flatnonzero(np.all(np.isclose(mesh.points, .5), axis=1))
        mesh.points[interior] += [.08, -.06, .04]
        integration = gauss_integration_from_mesh(mesh, order=2)
        model = build_model(mesh, integration_data=integration)
        reference, _ = tensor_product_gauss_rule(2, 3)
        approximation = Hex8().evaluate_reference(model, reference)
        material = LinearElasticIsotropic.from_young_poisson(1200., .3)
        stiffness = LinearElasticHex8Assembler(
            model, approximation, material).assemble().stiffness
        gradient = np.array([
            [.01, .004, -.002], [-.003, -.006, .003], [.001, .002, .008],
        ])
        displacement = model.nodes @ gradient.T
        residual = (stiffness @ displacement.ravel()).reshape(-1, 3)
        np.testing.assert_allclose(residual[interior], 0., atol=2.e-12)
        np.testing.assert_allclose(residual.sum(axis=0), 0., atol=3.e-12)

    def test_rejects_misaligned_point_order(self):
        model, approximation, material = full_integration_problem()
        bad = replace(
            approximation,
            evaluation_points=approximation.evaluation_points[::-1],
        )
        with self.assertRaisesRegex(ValueError, "coordinates or order"):
            LinearElasticHex8Assembler(model, bad, material)

    def test_alignment_tolerance_does_not_grow_with_global_translation(self):
        mesh = create_structured_hex8_mesh(
            [1.0e9, 1.0e9, 1.0e9],
            [1.0e9+1.0, 1.0e9+1.0, 1.0e9+1.0], (1, 1, 1))
        integration = gauss_integration_from_mesh(mesh, order=2)
        model = build_model(mesh, integration_data=integration)
        reference, _ = tensor_product_gauss_rule(2, 3)
        approximation = Hex8().evaluate_reference(model, reference)
        LinearElasticHex8Assembler(model, approximation, np.eye(6)).assemble()
        shifted = approximation.evaluation_points.copy()
        shifted[0, 0] += 1.0e-4
        with self.assertRaisesRegex(ValueError, "coordinates or order"):
            LinearElasticHex8Assembler(
                model, replace(approximation, evaluation_points=shifted),
                LinearElasticIsotropic.from_young_poisson(
                    1200.0, 0.3).three_dimensional_matrix)


if __name__ == "__main__":
    unittest.main()
