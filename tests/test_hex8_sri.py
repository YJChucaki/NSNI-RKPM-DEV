"""P3 verification for HEX8 8+1 selective reduced integration."""

import unittest
from dataclasses import replace

import numpy as np

from approximation.fem import Hex8
from assemble import LinearElasticHex8Assembler
from core import BodyForce
from integration import Hex8SelectiveIntegrationData, tensor_product_gauss_rule
from materials import LinearElasticIsotropic
from preprocessing import (
    build_model, create_structured_hex8_mesh, gauss_integration_from_mesh,
)


def selective_problem(intervals=(1, 1, 1), transform=None):
    mesh = create_structured_hex8_mesh([0., 0., 0.], [1., 1., 1.], intervals)
    if transform is not None:
        mesh = replace(mesh, points=mesh.points @ np.asarray(transform).T)
    full = gauss_integration_from_mesh(mesh, order=2)
    center = gauss_integration_from_mesh(mesh, order=1)
    selective = Hex8SelectiveIntegrationData(full, center)
    model = build_model(mesh, integration_data=full)
    reference, _ = tensor_product_gauss_rule(2, 3)
    approximation = Hex8().evaluate_reference(model, reference)
    material = LinearElasticIsotropic.from_young_poisson(2100., 0.499)
    assembler = LinearElasticHex8Assembler(
        model, approximation, material, integration_mode="h8r1",
        selective_integration=selective)
    return model, material, assembler


def engineering_strain(gradient):
    return np.array([
        gradient[0, 0], gradient[1, 1], gradient[2, 2],
        gradient[0, 1]+gradient[1, 0],
        gradient[1, 2]+gradient[2, 1],
        gradient[0, 2]+gradient[2, 0],
    ])


class TestHex8SelectiveAssembly(unittest.TestCase):
    def test_stiffness_is_symmetric_with_only_six_rigid_modes(self):
        for transform in (None, np.array([
                [1.2, .2, 0.], [.1, .9, .15], [0., .1, 1.1]])):
            with self.subTest(transform=transform):
                _, _, assembler = selective_problem(transform=transform)
                stiffness = assembler.assemble().stiffness.toarray()
                np.testing.assert_allclose(stiffness, stiffness.T, atol=1.e-10)
                eigenvalues = np.linalg.eigvalsh(stiffness)
                tolerance = 1.e-10*np.max(eigenvalues)
                self.assertEqual(np.count_nonzero(eigenvalues < tolerance), 6)

    def test_affine_deviatoric_and_volumetric_energy_sum(self):
        transform = np.array([[1.2, .2, 0.], [.1, .9, .15], [0., .1, 1.1]])
        model, material, assembler = selective_problem(transform=transform)
        gradient = np.array([
            [.018, .007, -.003], [-.004, -.011, .006], [.002, -.005, .014],
        ])
        displacement = model.nodes @ gradient.T
        strain = engineering_strain(gradient)
        volume = float(np.linalg.det(transform))
        dev_energy = .5*volume*strain @ (
            material.three_dimensional_deviatoric_matrix @ strain)
        vol_energy = .5*volume*strain @ (
            material.three_dimensional_volumetric_matrix @ strain)
        stiffness = assembler.assemble().stiffness
        discrete = .5*displacement.ravel() @ stiffness @ displacement.ravel()
        self.assertAlmostEqual(discrete, dev_energy+vol_energy, places=9)

    def test_energy_directional_derivative_matches_internal_force(self):
        model, _, assembler = selective_problem((2, 1, 1))
        stiffness = assembler.assemble().stiffness
        rng = np.random.default_rng(29)
        displacement = 1.e-3*rng.standard_normal(3*model.number_of_nodes)
        direction = rng.standard_normal(displacement.size)
        step = 1.e-7
        def energy(u):
            fields = assembler.evaluate_fields(u)
            full_weights = model.integration_data.flatten()[1]
            center_weights = assembler.selective_integration.volumetric.flatten()[1]
            return .5*np.sum(full_weights*np.einsum(
                "qi,qi->q", fields.integration_strain, fields.integration_deviatoric_stress)) + .5*np.sum(
                center_weights*assembler.material.bulk_modulus*fields.element_volumetric_strain**2)
        difference = (energy(displacement+step*direction)
                      - energy(displacement-step*direction))/(2.*step)
        np.testing.assert_allclose(
            difference, direction @ (stiffness @ displacement), rtol=2.e-9)

    def test_affine_patch_and_force_balance_on_multiple_elements(self):
        model, _, assembler = selective_problem((2, 2, 2))
        gradient = np.array([
            [.01, .004, 0.], [-.002, -.006, .003], [.001, .002, .008],
        ])
        displacement = model.nodes @ gradient.T
        residual = (assembler.assemble().stiffness @ displacement.ravel()).reshape(-1, 3)
        interior = np.flatnonzero(np.all(np.isclose(model.nodes, .5), axis=1))
        np.testing.assert_allclose(residual[interior], 0., atol=5.e-11)
        np.testing.assert_allclose(residual.sum(axis=0), 0., atol=5.e-10)

    def test_pressure_sign_and_deviatoric_stress_are_explicit(self):
        model, material, assembler = selective_problem()
        compression = -.01
        displacement = compression*model.nodes
        fields = assembler.evaluate_fields(displacement)
        expected_pressure = -material.bulk_modulus*(3.*compression)
        np.testing.assert_allclose(fields.element_pressure, expected_pressure)
        np.testing.assert_allclose(fields.element_volumetric_strain, 3.*compression)
        np.testing.assert_allclose(
            fields.integration_deviatoric_stress[:, :3].sum(axis=1), 0., atol=1.e-12)
        np.testing.assert_allclose(
            fields.integration_stress[:, :3], -expected_pressure, rtol=1.e-12)
        self.assertFalse(fields.element_pressure.flags.writeable)

    def test_pure_shear_has_zero_pressure_and_analytic_stress(self):
        model, material, assembler = selective_problem()
        shear = .02
        displacement = np.column_stack((
            shear*model.nodes[:, 1], np.zeros(model.number_of_nodes),
            np.zeros(model.number_of_nodes)))
        fields = assembler.evaluate_fields(displacement)
        np.testing.assert_allclose(fields.element_pressure, 0., atol=1.e-12)
        np.testing.assert_allclose(fields.integration_stress[:, :3], 0., atol=1.e-12)
        np.testing.assert_allclose(
            fields.integration_stress[:, 3], material.shear_modulus*shear)

    def test_full_and_h8r1_share_body_force_semantics(self):
        model, material, _ = selective_problem((2, 1, 1))
        model = replace(model, loads=(BodyForce([1., -2., 3.]),))
        reference, _ = tensor_product_gauss_rule(2, 3)
        approximation = Hex8().evaluate_reference(model, reference)
        center = gauss_integration_from_mesh(
            create_structured_hex8_mesh([0, 0, 0], [1, 1, 1], (2, 1, 1)), order=1)
        selective = Hex8SelectiveIntegrationData(model.integration_data, center)
        full = LinearElasticHex8Assembler(model, approximation, material).assemble()
        h8r1 = LinearElasticHex8Assembler(
            model, approximation, material, integration_mode="h8r1",
            selective_integration=selective).assemble()
        np.testing.assert_allclose(full.external_force, h8r1.external_force)
        np.testing.assert_allclose(
            full.external_force.reshape(-1, 3).sum(axis=0), [1., -2., 3.])

    def test_rejects_unpaired_or_corrupt_center_rule(self):
        model, material, assembler = selective_problem()
        with self.assertRaisesRegex(ValueError, "must be model.integration_data"):
            LinearElasticHex8Assembler(
                model, assembler.approximation, material,
                integration_mode="h8r1",
                selective_integration=Hex8SelectiveIntegrationData(
                    gauss_integration_from_mesh(
                        create_structured_hex8_mesh([0, 0, 0], [1, 1, 1], (1, 1, 1)), 2),
                    assembler.selective_integration.volumetric))
        assembler.selective_integration.volumetric.cells[0].weights[:] *= 2.
        with self.assertRaisesRegex(ValueError, "weights"):
            assembler.assemble()


if __name__ == "__main__":
    unittest.main()
