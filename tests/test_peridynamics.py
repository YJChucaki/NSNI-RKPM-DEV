"""Tests for the typed correspondence-peridynamic framework."""

import unittest

import numpy as np

from analysis import LinearAnalysis, LinearAnalysisOptions
from approximation.peridynamics import (
    BAPD,
    BAPDSYM,
    CPDGL,
    NSCPD,
    NSCPDDEV,
    PD,
    PDOptions,
    PeridynamicGradientData,
)
from assemble import (
    BAPDAssembler,
    BAPDSYMAssembler,
    CPDGLAssembler,
    NSCPDAssembler,
    NSCPDDEVAssembler,
    PDAssembler,
)
from core import BodyForce, ComputationalModel, DirichletCondition
from integration import NodalIntegrationData
from materials import LinearElasticIsotropic


def _regular_model(load=True):
    coordinates = np.linspace(-1.0, 1.0, 5)
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    nodes = np.column_stack((x.ravel(), y.ravel()))
    count = nodes.shape[0]
    spacing = coordinates[1]-coordinates[0]
    volumes = np.full(count, spacing**2)
    integration = NodalIntegrationData(
        indices=np.arange(count),
        volumes=volumes,
        first_moments=np.zeros((count, 2)),
        second_moments=np.broadcast_to(
            np.eye(2)*spacing**2/12.0, (count, 2, 2)),
    )
    left = np.flatnonzero(nodes[:, 0] == coordinates[0])
    return ComputationalModel(
        nodes=nodes,
        node_sets={"left": left},
        nodal_weights=volumes,
        integration_data=integration,
        boundary_conditions=(
            DirichletCondition("left", (0, 1), 0.0),
        ),
        loads=((BodyForce(np.array([1.0, 0.0])),) if load else ()),
    )


class TestTypedCPDGL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _regular_model()
        cls.approximation = CPDGL(PDOptions(horizon=1.01)).evaluate(cls.model)
        cls.material = LinearElasticIsotropic.from_young_poisson(10.0, 0.25)

    def test_bonds_are_variable_length_and_exclude_self(self):
        data = self.approximation
        self.assertIsInstance(data, PeridynamicGradientData)
        counts = {neighbors.size for neighbors in data.bonds.neighbors}
        self.assertGreater(len(counts), 1)
        for center, neighbors in enumerate(data.bonds.neighbors):
            self.assertNotIn(center, neighbors)
            self.assertTrue(np.all(data.bonds.lengths[center] > 0.0))
            self.assertEqual(
                data.bonds.relative_positions[center].shape,
                (neighbors.size, 2),
            )

    def test_public_pd_package_exports_typed_operators(self):
        from approximation import PD as public_pd

        self.assertIs(public_pd.CPDGL, CPDGL)
        self.assertIs(public_pd.NSCPD, NSCPD)
        self.assertIs(public_pd.NSCPDDEV, NSCPDDEV)
        self.assertIs(public_pd.BAPD, BAPD)
        self.assertIs(public_pd.BAPDSYM, BAPDSYM)

    def test_gradient_reproduces_affine_displacement(self):
        matrix = np.array([[1.2, -0.4], [0.7, 2.1]])
        offset = np.array([3.0, -2.0])
        displacement = self.model.nodes @ matrix.T+offset
        for support, gradient in zip(
                self.approximation.supports,
                self.approximation.gradients):
            computed = displacement[support].T @ gradient
            np.testing.assert_allclose(computed, matrix, atol=2.0e-13)

    def test_stiffness_is_symmetric_and_annihilates_translation(self):
        system = CPDGLAssembler(
            self.model,
            self.approximation,
            self.material.plane_strain_matrix,
        ).assemble()
        np.testing.assert_allclose(
            system.stiffness.toarray(),
            system.stiffness.toarray().T,
            atol=2.0e-13,
        )
        translation = np.tile(np.array([1.5, -0.8]), self.model.number_of_nodes)
        np.testing.assert_allclose(
            system.stiffness @ translation,
            0.0,
            atol=2.0e-12,
        )

        pd_data = PD(PDOptions(horizon=1.01)).evaluate(self.model)
        pd_system = PDAssembler(
            self.model, pd_data, self.material.plane_strain_matrix).assemble()
        np.testing.assert_allclose(
            pd_system.stiffness.toarray(), system.stiffness.toarray())

    def test_body_force_uses_direct_particle_quadrature(self):
        system = CPDGLAssembler(
            self.model,
            self.approximation,
            self.material.plane_strain_matrix,
        ).assemble()
        expected = np.zeros((self.model.number_of_nodes, 2))
        expected[:, 0] = self.model.integration_data.volumes
        np.testing.assert_allclose(system.external_force, expected.ravel())

    def test_direct_constraints_use_existing_linear_analysis(self):
        system = CPDGLAssembler(
            self.model,
            self.approximation,
            self.material.plane_strain_matrix,
        ).assemble()
        result = LinearAnalysis(
            self.model,
            options=LinearAnalysisOptions(boundary_enforcement="direct"),
        ).solve(self.approximation, system)
        left = self.model.node_sets["left"]
        np.testing.assert_allclose(result.field[left], 0.0, atol=1.0e-13)
        self.assertTrue(result.solution.converged)

    def test_particle_volumes_fall_back_to_integration_data(self):
        source = _regular_model(load=False)
        model = ComputationalModel(
            nodes=source.nodes,
            node_sets=source.node_sets,
            integration_data=source.integration_data,
            boundary_conditions=source.boundary_conditions,
        )
        data = CPDGL(PDOptions(horizon=1.01)).evaluate(model)
        self.assertEqual(len(data.supports), model.number_of_nodes)

    def test_nscpd_hessian_is_symmetric_and_reproduces_affine_fields(self):
        approximation = NSCPD(PDOptions(horizon=1.01)).evaluate(self.model)
        self.assertIsInstance(
            NSCPDDEV(PDOptions(horizon=1.01)).evaluate(self.model),
            PeridynamicGradientData,
        )
        matrix = np.array([[1.2, -0.4], [0.7, 2.1]])
        displacement = self.model.nodes @ matrix.T+np.array([3.0, -2.0])
        for support, hessian in zip(
                approximation.supports, approximation.hessians):
            np.testing.assert_allclose(
                hessian, hessian.swapaxes(1, 2), atol=1.0e-14)
            np.testing.assert_allclose(
                np.sum(hessian, axis=0), 0.0, atol=2.0e-14)
            np.testing.assert_allclose(
                np.einsum("ia,ijk->ajk", displacement[support], hessian),
                0.0,
                atol=1.0e-13,
            )

    def test_nscpd_assemblers_add_configured_taylor_stabilization(self):
        approximation = NSCPD(PDOptions(horizon=1.01)).evaluate(self.model)
        base = CPDGLAssembler(
            self.model, approximation, self.material.plane_strain_matrix,
        ).assemble()
        full = NSCPDAssembler(
            self.model, approximation, self.material.plane_strain_matrix,
        ).assemble()
        difference = 0.5*((full.stiffness-base.stiffness)
                          +(full.stiffness-base.stiffness).T)
        eigenvalues = np.linalg.eigvalsh(difference.toarray())
        self.assertGreater(np.max(eigenvalues), 0.0)
        self.assertGreaterEqual(np.min(eigenvalues), -2.0e-13)

        deviatoric = np.diag([1.0, 1.0, 0.5])
        dev = NSCPDDEVAssembler(
            self.model,
            approximation,
            self.material.plane_strain_matrix,
            deviatoric_material_matrix=deviatoric,
        ).assemble()
        self.assertEqual(dev.stiffness.shape, base.stiffness.shape)

    def test_bapd_quadratic_coefficients_reproduce_the_exact_hessian(self):
        coordinates = np.linspace(-2.0, 2.0, 9)
        x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
        nodes = np.column_stack((x.ravel(), y.ravel()))
        count = nodes.shape[0]
        volumes = np.full(count, (coordinates[1]-coordinates[0])**2)
        integration = NodalIntegrationData(
            indices=np.arange(count),
            volumes=volumes,
            first_moments=np.zeros((count, 2)),
            second_moments=np.broadcast_to(
                np.eye(2)*volumes[0]/12.0, (count, 2, 2)),
        )
        model = ComputationalModel(
            nodes=nodes,
            nodal_weights=volumes,
            integration_data=integration,
        )
        approximation = BAPD(PDOptions(horizon=1.51, order=2)).evaluate(model)
        scalar_field = (
            nodes[:, 0]**2+2.0*nodes[:, 0]*nodes[:, 1]
            + 3.0*nodes[:, 1]**2+4.0*nodes[:, 0]+5.0*nodes[:, 1]+6.0)
        exact_hessian = np.array([[2.0, 2.0], [2.0, 6.0]])
        for support, hessian in zip(
                approximation.supports, approximation.hessians):
            np.testing.assert_allclose(
                np.einsum("i,ijk->jk", scalar_field[support], hessian),
                exact_hessian,
                atol=2.0e-13,
            )
        symmetric = BAPDSYM(PDOptions(horizon=1.01)).evaluate(self.model)
        self.assertIsInstance(symmetric, PeridynamicGradientData)
        self.assertEqual(symmetric.operator, "BAPDSYM")
        for center, neighbors in enumerate(symmetric.bonds.neighbors):
            for local, neighbor in enumerate(neighbors):
                reverse = np.flatnonzero(
                    symmetric.bonds.neighbors[neighbor] == center)
                self.assertEqual(reverse.size, 1)
                self.assertAlmostEqual(
                    symmetric.bonds.normalized_influences[center][local],
                    symmetric.bonds.normalized_influences[neighbor][reverse[0]],
                )

    def test_bond_associated_tangents_are_sparse_symmetric_and_solvable(self):
        for method, assembler in (
                (BAPD, BAPDAssembler),
                (BAPDSYM, BAPDSYMAssembler)):
            with self.subTest(method=method.__name__):
                approximation = method(PDOptions(horizon=1.01)).evaluate(self.model)
                system = assembler(
                    self.model,
                    approximation,
                    self.material.plane_strain_matrix,
                ).assemble()
                difference = system.stiffness-system.stiffness.T
                asymmetry = (
                    0.0 if difference.nnz == 0
                    else np.max(np.abs(difference.data)))
                scale = np.max(np.abs(system.stiffness.data))
                self.assertLess(asymmetry/scale, 3.0e-14)
                translation = np.tile(
                    np.array([1.5, -0.8]), self.model.number_of_nodes)
                np.testing.assert_allclose(
                    system.stiffness @ translation, 0.0, atol=2.0e-12)
                result = LinearAnalysis(
                    self.model,
                    options=LinearAnalysisOptions(
                        boundary_enforcement="direct"),
                ).solve(approximation, system)
                self.assertTrue(result.solution.converged)


if __name__ == "__main__":
    unittest.main()
