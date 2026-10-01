"""Finite-deformation HEX8 H8R1 assembly checks."""

import unittest

import numpy as np

from approximation.fem import Hex8
from assemble import UpdatedLagrangianHex8H8R1Assembler
from integration import Hex8SelectiveIntegrationData, tensor_product_gauss_rule
from materials import UpdatedLagrangianNeoHookean
from preprocessing import (
    build_model,
    create_structured_hex8_mesh,
    gauss_integration_from_mesh,
)


def h8r1_problem(
        intervals=(1, 1, 1), *,
        assembly_backend="python", assembly_threads=0):
    mesh = create_structured_hex8_mesh(
        [-0.5, -0.5, 0.0], [0.5, 0.5, 1.0], intervals)
    full = gauss_integration_from_mesh(mesh, order=2)
    center = gauss_integration_from_mesh(mesh, order=1)
    model = build_model(mesh, integration_data=full)
    reference, _ = tensor_product_gauss_rule(2, 3)
    approximation = Hex8().evaluate_reference(model, reference)
    material = UpdatedLagrangianNeoHookean(80.194, 400889.806)
    assembler = UpdatedLagrangianHex8H8R1Assembler(
        model, approximation, material,
        Hex8SelectiveIntegrationData(full, center),
        assembly_backend=assembly_backend,
        assembly_threads=assembly_threads)
    return model, material, assembler


class TestUpdatedLagrangianHex8H8R1Assembler(unittest.TestCase):
    def test_taichi_backend_matches_python_residual_and_tangent(self):
        try:
            import taichi  # noqa: F401
        except ImportError:
            self.skipTest("Taichi is not installed")
        model, _, python = h8r1_problem((2, 1, 1))
        _, _, taichi = h8r1_problem(
            (2, 1, 1), assembly_backend="taichi_cpu", assembly_threads=2)
        displacement = 1.0e-3*np.random.default_rng(29).normal(
            size=model.nodes.shape)
        expected = python.assemble(displacement)
        actual = taichi.assemble(displacement)
        np.testing.assert_allclose(
            actual.internal_force, expected.internal_force,
            rtol=2.0e-12, atol=5.0e-10)
        np.testing.assert_allclose(
            actual.tangent.toarray(), expected.tangent.toarray(),
            rtol=2.0e-12, atol=5.0e-9)
        self.assertAlmostEqual(
            actual.strain_energy, expected.strain_energy, places=10)
        self.assertAlmostEqual(
            actual.minimum_jacobian, expected.minimum_jacobian, places=13)
        residual_only = taichi.assemble(
            displacement, need_tangent=False)
        self.assertIsNone(residual_only.tangent)
        np.testing.assert_allclose(
            residual_only.internal_force, expected.internal_force,
            rtol=2.0e-12, atol=5.0e-10)

    def test_reference_state_is_force_free_and_has_six_rigid_modes(self):
        model, _, assembler = h8r1_problem()
        state = assembler.assemble(np.zeros((model.number_of_nodes, 3)))
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-12)
        stiffness = state.tangent.toarray()
        np.testing.assert_allclose(stiffness, stiffness.T, atol=1.0e-10)
        eigenvalues = np.linalg.eigvalsh(stiffness)
        tolerance = 1.0e-10*np.max(eigenvalues)
        self.assertEqual(np.count_nonzero(eigenvalues < tolerance), 6)

    def test_consistent_tangent_matches_residual_directional_derivative(self):
        model, _, assembler = h8r1_problem((2, 1, 1))
        rng = np.random.default_rng(17)
        displacement = 2.0e-3*rng.standard_normal(
            (model.number_of_nodes, 3))
        direction = rng.standard_normal(displacement.shape)
        state = assembler.assemble(displacement)
        step = 1.0e-7
        plus = assembler.assemble(
            displacement+step*direction, need_tangent=False).residual
        minus = assembler.assemble(
            displacement-step*direction, need_tangent=False).residual
        finite_difference = (plus-minus)/(2.0*step)
        analytic = state.tangent @ direction.ravel()
        np.testing.assert_allclose(
            analytic, finite_difference, rtol=2.0e-7, atol=2.0e-5)

    def test_affine_energy_matches_split_material_energy(self):
        model, material, assembler = h8r1_problem((2, 2, 2))
        gradient = np.array([
            [0.015, 0.004, -0.002],
            [-0.003, -0.008, 0.005],
            [0.001, -0.004, 0.011],
        ])
        displacement = model.nodes @ gradient.T
        response = material.evaluate(np.eye(3)+gradient)
        state = assembler.assemble(displacement, need_tangent=False)
        self.assertAlmostEqual(state.strain_energy, response.energy, places=9)
        fields = assembler.evaluate_fields(displacement)
        np.testing.assert_allclose(fields.deformation_jacobian, response.jacobian)
        np.testing.assert_allclose(
            fields.cauchy_stress,
            np.broadcast_to(response.cauchy, fields.cauchy_stress.shape))
        np.testing.assert_allclose(
            fields.element_pressure, -np.trace(response.cauchy_vol)/3.0)

    def test_rejects_non_energy_split_material_and_mutated_rules(self):
        from materials.updated_lagrangian import UpdatedLagrangianPunchNeoHookean
        model, _, assembler = h8r1_problem()
        with self.assertRaisesRegex(ValueError, "energy-consistent"):
            UpdatedLagrangianHex8H8R1Assembler(
                model, assembler.approximation,
                UpdatedLagrangianPunchNeoHookean(80., 400000.), assembler.integration)
        assembler.integration.volumetric.cells[0].weights[:] *= 2
        for operation in (assembler.assemble, assembler.evaluate_fields):
            with self.assertRaisesRegex(ValueError, "weights"):
                operation(np.zeros_like(model.nodes))

    def test_nonaffine_energy_gradient_and_finite_rigid_rotation(self):
        model, _, assembler = h8r1_problem((2, 1, 1))
        rng = np.random.default_rng(2)
        u = .01*rng.normal(size=model.nodes.shape)
        direction = rng.normal(size=u.shape)
        step = 1.e-7
        difference = (assembler.assemble(u+step*direction, need_tangent=False).strain_energy
                      - assembler.assemble(u-step*direction, need_tangent=False).strain_energy)/(2*step)
        force = assembler.assemble(u, need_tangent=False).internal_force
        np.testing.assert_allclose(difference, force@direction.ravel(), rtol=2.e-7)
        angle = 1.2
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        u = model.nodes@(rotation-np.eye(3)).T+np.array([.1, -.2, .3])
        state = assembler.assemble(u)
        np.testing.assert_allclose(state.internal_force, 0, atol=2.e-10)
        self.assertAlmostEqual(state.strain_energy, 0., places=10)

    def test_same_core_supports_tet4_and_hex8_full_rules(self):
        from approximation.fem import FiniteElement, HEX8, TET4
        from assemble import FiniteStrainGaussAssembler
        from preprocessing import MeshData, CellBlock
        material = UpdatedLagrangianNeoHookean(80.194, 400889.806)
        cases = [(MeshData(points=np.vstack((np.zeros(3), np.eye(3))),
                           cells=(CellBlock("tetra", [[0, 1, 2, 3]]),)),
                  TET4, 1, np.array([[.25]*3]), np.array([1/6]), 1/6)]
        for order in (2, 3):
            ref, weights = tensor_product_gauss_rule(order, 3)
            cases.append((create_structured_hex8_mesh([0,0,0], [1,1,1], (1,1,1)),
                          HEX8, order, ref, weights, 1.))
        F = np.array([[1.02,.03,0], [0,.99,.02], [.01,0,1.01]])
        for mesh, element, order, ref, weights, volume in cases:
            with self.subTest(element=element, order=order):
                model = build_model(mesh, integration_data=gauss_integration_from_mesh(mesh, order))
                data = FiniteElement(element=element).evaluate_reference(model, ref)
                assembler = FiniteStrainGaussAssembler(model, data, material, reference_weights=weights)
                u = model.nodes@(F-np.eye(3)).T
                state = assembler.assemble(u)
                self.assertAlmostEqual(state.strain_energy, volume*material.evaluate(F).energy, places=9)
                direction = np.random.default_rng(7).normal(size=u.shape)
                h = 1.e-7
                fd = (assembler.assemble(u+h*direction, need_tangent=False).residual
                      - assembler.assemble(u-h*direction, need_tangent=False).residual)/(2*h)
                np.testing.assert_allclose(state.tangent@direction.ravel(), fd, rtol=2.e-7, atol=2.e-4)


if __name__ == "__main__":
    unittest.main()
