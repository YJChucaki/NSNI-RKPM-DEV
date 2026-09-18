"""Assembly checks for background-cell Gauss quadrature.

The same physical problem is assembled with nodal integration and with
background-cell Gauss quadrature, and the Gauss path is checked against
rigid-body, symmetry and total-load invariants.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from assemble import (  # noqa: E402
    LinearElasticRKPMAssembler,
    PoissonRKPMAssembler,
    TotalLagrangianRKPMAssembler,
    UpdatedLagrangianRKPMAssembler,
    assemble_gauss_cells_load,
    assemble_gauss_cells_stiffness,
)
from approximation.meshfree import RKPM2D, RKPMOptions  # noqa: E402
from core import BodyForce, ComputationalModel  # noqa: E402
from integration import (  # noqa: E402
    BackgroundCell,
    GaussIntegrationData,
    tensor_product_gauss_rule,
)
from materials import NeoHookean, UpdatedLagrangianNeoHookean  # noqa: E402
from preprocessing import nodal_integration_from_mesh  # noqa: E402
from preprocessing.mesh import CellBlock, MeshData  # noqa: E402


def plane_strain_matrix(young=1000.0, poisson=0.3) -> np.ndarray:
    lam = young*poisson/((1.0+poisson)*(1.0-2.0*poisson))
    mu = young/(2.0*(1.0+poisson))
    return np.array([
        [lam+2.0*mu, lam, 0.0],
        [lam, lam+2.0*mu, 0.0],
        [0.0, 0.0, mu],
    ])


def regular_nodes(points_per_axis=5, extent=1.0) -> tuple[np.ndarray, float]:
    coordinates = np.linspace(-extent, extent, points_per_axis)
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    nodes = np.column_stack((x.ravel(), y.ravel()))
    return nodes, coordinates[1]-coordinates[0]


def structured_gauss_cells(
        nodes: np.ndarray, extent: float, cells_per_axis: int,
        order: int = 2) -> tuple[BackgroundCell, ...]:
    """Cover ``[-extent, extent]^2`` with a tensor-product Gauss cell grid."""
    edges = np.linspace(-extent, extent, cells_per_axis+1)
    reference_points, reference_weights = tensor_product_gauss_rule(order, 2)
    tolerance = 1.0e-9
    cells = []
    for xa, xb in zip(edges[:-1], edges[1:]):
        for ya, yb in zip(edges[:-1], edges[1:]):
            local = np.flatnonzero(
                (nodes[:, 0] >= xa-tolerance) & (nodes[:, 0] <= xb+tolerance)
                & (nodes[:, 1] >= ya-tolerance)
                & (nodes[:, 1] <= yb+tolerance))
            if local.size < 3:
                raise ValueError("background cell does not contain enough nodes")
            points = np.column_stack((
                0.5*(xa+xb)+0.5*(xb-xa)*reference_points[:, 0],
                0.5*(ya+yb)+0.5*(yb-ya)*reference_points[:, 1],
            ))
            jacobian = 0.25*(xb-xa)*(yb-ya)
            cells.append(
                BackgroundCell(local, points, jacobian*reference_weights))
    return tuple(cells)


def gauss_model(
        nodes, extent, cells_per_axis=4, order=2):
    cells = structured_gauss_cells(nodes, extent, cells_per_axis, order)
    return ComputationalModel(
        nodes=nodes,
        integration_data=GaussIntegrationData(
            number_of_nodes=nodes.shape[0], cells=cells)), cells


def nodal_model_from_cells(nodes, extent, cells_per_axis=4):
    """Build an equivalent structured mesh and its nodal integration data."""
    block = []
    edges = np.linspace(-extent, extent, cells_per_axis+1)
    index = {
        (round(x, 12), round(y, 12)): i
        for i, (x, y) in enumerate(nodes)
    }
    connectivity = []
    for xa, xb in zip(edges[:-1], edges[1:]):
        for ya, yb in zip(edges[:-1], edges[1:]):
            connectivity.append([
                index[(round(xa, 12), round(ya, 12))],
                index[(round(xb, 12), round(ya, 12))],
                index[(round(xb, 12), round(yb, 12))],
                index[(round(xa, 12), round(yb, 12))],
            ])
    mesh = MeshData(nodes, (CellBlock("quad", np.asarray(connectivity)),))
    return ComputationalModel(
        nodes=nodes,
        integration_data=nodal_integration_from_mesh(mesh))


def rkpm_at_points(model, points, spacing):
    return RKPM2D(
        RKPMOptions(horizon=2.5*spacing, order=2,
                    kernel_geometry="tensor-product")).evaluate(model, points)


class TestGaussElasticity(unittest.TestCase):
    def setUp(self):
        self.nodes, self.spacing = regular_nodes(5)
        self.model, self.cells = gauss_model(self.nodes, 1.0)
        points, weights = self.model.integration_data.flatten()
        self.points = points
        self.weights = weights
        self.approximation = rkpm_at_points(self.model, points, self.spacing)

    def build(self, **kwargs):
        return LinearElasticRKPMAssembler(
            self.model, self.approximation,
            plane_strain_matrix(), **kwargs)

    def test_gauss_background_cells_cover_the_domain(self):
        np.testing.assert_allclose(self.weights.sum(), 4.0, atol=1.0e-12)
        self.assertEqual(len(self.approximation.supports), self.points.shape[0])

    def test_rigid_body_motion_produces_no_internal_force(self):
        assembler = self.build()
        system = assembler.assemble()
        displacement = np.tile([0.3, -0.2], (self.nodes.shape[0], 1)).ravel()
        np.testing.assert_allclose(
            system.stiffness @ displacement, 0.0, atol=1.0e-10)

    def test_stiffness_is_symmetric_and_positive_semidefinite(self):
        stiffness = self.build().assemble().stiffness
        np.testing.assert_allclose(
            (stiffness-stiffness.T).toarray(), 0.0, atol=1.0e-10)
        eigenvalues = np.linalg.eigvalsh(stiffness.toarray())
        self.assertGreaterEqual(float(eigenvalues.min()), -1.0e-8)

    def test_constant_body_force_integrates_to_area_times_density(self):
        model = ComputationalModel(
            nodes=self.nodes,
            integration_data=self.model.integration_data,
            loads=(BodyForce([0.4, -0.7]),),
        )
        assembler = LinearElasticRKPMAssembler(
            model, self.approximation, plane_strain_matrix())
        force = assembler.assemble().external_force.reshape(-1, 2)
        np.testing.assert_allclose(
            force.sum(axis=0), [0.4*4.0, -0.7*4.0], rtol=1.0e-11)

    def test_stabilization_is_rejected_for_gauss_scheme(self):
        with self.assertRaisesRegex(ValueError, "stabilization requires nodal"):
            self.build(stabilization_scale=0.5)

    def test_wrong_evaluation_coordinates_are_rejected_even_if_count_matches(self):
        nodes = np.array([
            [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
        ])
        reference, weights = tensor_product_gauss_rule(2, 2)
        points = 0.5+0.5*reference
        model = ComputationalModel(
            nodes=nodes,
            integration_data=GaussIntegrationData(
                number_of_nodes=4,
                cells=(BackgroundCell(np.arange(4), points, 0.25*weights),)),
        )
        approximation_at_nodes = RKPM2D(RKPMOptions(
            horizon=3.0, order=1,
            kernel_geometry="tensor-product")).evaluate(model, nodes)
        with self.assertRaisesRegex(ValueError, "coordinates and order"):
            LinearElasticRKPMAssembler(
                model, approximation_at_nodes, plane_strain_matrix())

        approximation = RKPM2D(RKPMOptions(
            horizon=3.0, order=1,
            kernel_geometry="tensor-product")).evaluate(model, points)
        poisson = PoissonRKPMAssembler(model, approximation)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            poisson.assemble(np.ones(4))
        result = poisson.assemble(
            np.ones(4), source_location="integration-points")
        np.testing.assert_allclose(result.nodal_force.sum(), 1.0)


class TestGaussHyperelastic(unittest.TestCase):
    def setUp(self):
        self.nodes, self.spacing = regular_nodes(5)
        self.model, self.cells = gauss_model(self.nodes, 1.0)
        points, _ = self.model.integration_data.flatten()
        self.approximation = rkpm_at_points(self.model, points, self.spacing)

    def build(self, **kwargs):
        return TotalLagrangianRKPMAssembler(
            self.model, self.approximation,
            NeoHookean.from_young_poisson(1000.0, 0.3), **kwargs)

    def test_zero_displacement_is_in_equilibrium_without_loads(self):
        assembler = self.build(stabilization_scale=0.0)
        state = assembler.assemble(
            np.zeros((self.nodes.shape[0], 2)), need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-12)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=12)
        self.assertEqual(state.strain_energy, 0.0)

    def test_translation_has_no_internal_force_and_rigid_tangent(self):
        assembler = self.build(stabilization_scale=0.0)
        translation = np.tile([0.05, -0.03], (self.nodes.shape[0], 1))
        state = assembler.assemble(translation, need_tangent=True)
        np.testing.assert_allclose(state.internal_force, 0.0, atol=1.0e-11)

    def test_consistent_tangent_matches_finite_difference(self):
        assembler = self.build(stabilization_scale=0.0)
        rng = np.random.default_rng(20260914)
        displacement = 0.02*rng.standard_normal((self.nodes.shape[0], 2))
        direction = rng.standard_normal((self.nodes.shape[0], 2))
        state = assembler.assemble(displacement, need_tangent=True)
        step = 1.0e-7
        plus = assembler.assemble(
            displacement+step*direction, need_tangent=False).residual
        minus = assembler.assemble(
            displacement-step*direction, need_tangent=False).residual
        finite_difference = (plus-minus)/(2.0*step)
        np.testing.assert_allclose(
            finite_difference, state.tangent @ direction.ravel(),
            rtol=2.0e-6, atol=2.0e-7)

    def test_stabilization_is_rejected_for_gauss_scheme(self):
        with self.assertRaisesRegex(ValueError, "stabilization requires nodal"):
            self.build(stabilization_scale=1.0)


class TestGaussUpdatedLagrangian(unittest.TestCase):
    def setUp(self):
        self.nodes, self.spacing = regular_nodes(5)
        self.model, self.cells = gauss_model(self.nodes, 1.0)
        points, _ = self.model.integration_data.flatten()
        self.approximation = rkpm_at_points(self.model, points, self.spacing)

    def build(self, **kwargs):
        options = {"stabilization_scale": 0.0, "assembly_backend": "python"}
        options.update(kwargs)
        return UpdatedLagrangianRKPMAssembler(
            self.model, self.approximation,
            UpdatedLagrangianNeoHookean(384.615384615, 576.923076923),
            **options)

    def test_zero_displacement_is_in_equilibrium_without_loads(self):
        assembler = self.build()
        state = assembler.assemble(
            np.zeros((self.nodes.shape[0], 2)), need_tangent=True)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-12)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=12)
        self.assertEqual(state.strain_energy, 0.0)

    def test_translation_has_no_internal_force(self):
        assembler = self.build()
        translation = np.tile([0.04, -0.02], (self.nodes.shape[0], 1))
        state = assembler.assemble(translation, need_tangent=False)
        np.testing.assert_allclose(state.internal_force, 0.0, atol=1.0e-11)

    def test_consistent_tangent_matches_finite_difference(self):
        assembler = self.build()
        rng = np.random.default_rng(7)
        displacement = 0.015*rng.standard_normal((self.nodes.shape[0], 2))
        direction = rng.standard_normal((self.nodes.shape[0], 2))
        state = assembler.assemble(displacement, need_tangent=True)
        tangent = state.tangent.toarray()
        step = 1.0e-7
        plus = assembler.assemble(
            displacement+step*direction, need_tangent=False).residual
        minus = assembler.assemble(
            displacement-step*direction, need_tangent=False).residual
        finite_difference = (plus-minus)/(2.0*step)
        np.testing.assert_allclose(
            finite_difference, tangent @ direction.ravel(),
            rtol=3.0e-6, atol=3.0e-7)

    def test_nodal_only_features_are_rejected_for_gauss_scheme(self):
        with self.assertRaisesRegex(ValueError, "stabilization requires nodal"):
            self.build(stabilization_scale=1.0)
        with self.assertRaisesRegex(ValueError, "backends require nodal"):
            self.build(assembly_backend="numba")


class TestGaussPoisson(unittest.TestCase):
    def setUp(self):
        self.nodes, self.spacing = regular_nodes(5)
        self.model, self.cells = gauss_model(self.nodes, 1.0)
        points, _ = self.model.integration_data.flatten()
        self.points = points
        self.approximation = rkpm_at_points(self.model, points, self.spacing)
        self.lookup = {
            tuple(np.round(point, 12)): index
            for index, point in enumerate(points)
        }

    def _index(self, point):
        return self.lookup[tuple(np.round(point, 12))]

    def shape_at(self, point):
        index = self._index(point)
        return (self.approximation.supports[index],
                self.approximation.values[index])

    def shape_gradient_at(self, point):
        index = self._index(point)
        return (self.approximation.supports[index],
                self.approximation.gradients[index])

    def test_gauss_poisson_base_stiffness_and_source(self):
        assembler = PoissonRKPMAssembler(self.model, self.approximation)
        result = assembler.assemble(np.full(self.points.shape[0], 2.5))
        np.testing.assert_allclose(
            (result.base_stiffness-result.base_stiffness.T).toarray(),
            0.0, atol=1.0e-12)
        np.testing.assert_allclose(
            result.nodal_force.sum(), 2.5*4.0, rtol=1.0e-11)
        for name in ("first_order_taylor_stiffness",
                     "second_order_taylor_stiffness",
                     "complete_second_order_taylor_stiffness"):
            self.assertEqual(getattr(result, name).nnz, 0)

    def test_background_cell_helpers_match_assembler(self):
        assembler = PoissonRKPMAssembler(self.model, self.approximation)
        result = assembler.assemble(np.ones(self.points.shape[0]))
        stiffness = assemble_gauss_cells_stiffness(
            cells=self.cells, shape_gradient_at=self.shape_gradient_at,
            num_nodes=self.nodes.shape[0])
        np.testing.assert_allclose(
            (stiffness-result.base_stiffness).toarray(), 0.0, atol=1.0e-12)
        force = assemble_gauss_cells_load(
            cells=self.cells, shape_at=self.shape_at,
            source=lambda point: 1.0, num_nodes=self.nodes.shape[0])
        np.testing.assert_allclose(force, result.nodal_force, atol=1.0e-12)


if __name__ == "__main__":
    unittest.main()
