"""P0 contracts for the HEX8 / H8R1 pipeline."""

import unittest
import importlib.util
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from approximation.fem import (
    Hex8,
    Hex8ApproximationData,
    Hex8Topology,
)
from approximation.result import ShapeFunctionData
from core import ComputationalModel, HEX8_REFERENCE_NODES
from integration import (
    BackgroundCell,
    GaussIntegrationData,
    Hex8SelectiveIntegrationData,
    IntegrationScheme,
    tensor_product_gauss_rule,
)
from materials import LinearElasticIsotropic
from preprocessing import build_model
from preprocessing.mesh import CellBlock
from preprocessing.readers.gmsh_api import (
    GMSH_HEX8_ELEMENT_TYPE,
    GmshHex8ReferenceRules,
    read_gmsh_hex8_mesh,
    read_gmsh_hex8_reference_rules,
)


def _unit_cube_rule(order: int, connectivity=None) -> GaussIntegrationData:
    reference, weights = tensor_product_gauss_rule(order, 3)
    connectivity = np.arange(8) if connectivity is None else connectivity
    return GaussIntegrationData(
        number_of_nodes=8,
        cells=(BackgroundCell(connectivity, reference, weights),),
    )


class _MeshApi:
    @staticmethod
    def getElementTypes(dim):
        if dim != 3:
            raise AssertionError("only volume types should be queried")
        return np.array([5])

    @staticmethod
    def getElementProperties(element_type):
        if element_type != GMSH_HEX8_ELEMENT_TYPE:
            raise AssertionError("unexpected element type")
        return "Hexahedron 8", 3, 1, 8, HEX8_REFERENCE_NODES.reshape(-1), 8

    @staticmethod
    def getIntegrationPoints(element_type, integration_type):
        if element_type != GMSH_HEX8_ELEMENT_TYPE:
            raise AssertionError("unexpected element type")
        if integration_type == "Gauss2":
            return tensor_product_gauss_rule(2, 3)
        if integration_type == "Gauss0":
            return np.zeros((1, 3)).reshape(-1), np.array([8.0])
        raise AssertionError("unexpected integration rule")

    @staticmethod
    def getNodes():
        return (
            np.array([10, 20, 30, 40, 50, 60, 70, 80]),
            (0.5*(HEX8_REFERENCE_NODES+1.0)).reshape(-1),
            np.empty(0),
        )

    @staticmethod
    def getElementsByType(element_type):
        if element_type != GMSH_HEX8_ELEMENT_TYPE:
            raise AssertionError("unexpected element type")
        return np.array([101]), np.array([10, 20, 30, 40, 50, 60, 70, 80])

    @staticmethod
    def getJacobians(element_type, local_coordinates):
        if element_type != GMSH_HEX8_ELEMENT_TYPE:
            raise AssertionError("unexpected element type")
        reference = np.asarray(local_coordinates, dtype=float).reshape(-1, 3)
        jacobians = np.tile(0.5*np.eye(3), (reference.shape[0], 1, 1))
        determinants = np.full(reference.shape[0], 0.125)
        coordinates = 0.5*(reference+1.0)
        return jacobians.reshape(-1), determinants, coordinates.reshape(-1)


class _GmshApi:
    class model:
        mesh = _MeshApi()


class TestHex8Convention(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("gmsh"), "optional Gmsh API unavailable")
    def test_real_gmsh_multiple_entities_and_unused_node(self):
        # A subprocess keeps Gmsh's global model/lifecycle out of other tests.
        code = '''
import gmsh
import numpy as np
from core import HEX8_REFERENCE_NODES
from preprocessing import build_model
from preprocessing.readers.gmsh_api import read_gmsh_hex8_mesh
from approximation.fem import Hex8, Hex8Topology
from assemble import LinearElasticHex8Assembler
from materials import LinearElasticIsotropic
gmsh.initialize()
try:
    gmsh.model.add("hex8-p0")
    transforms = (np.eye(3), np.array([[2., .3, 0.], [0., 1., .2], [0., 0., 1.]]))
    tags_by_element = {}
    for index, transform in enumerate(transforms):
        entity = gmsh.model.addDiscreteEntity(3)
        tags = np.arange(8)*10+101+index*1000
        points = (.5*(HEX8_REFERENCE_NODES+1.)) @ transform.T + [4.*index, 0., 0.]
        gmsh.model.mesh.addNodes(3, entity, tags.tolist(), points.ravel().tolist())
        tag = 900+index
        gmsh.model.mesh.addElementsByType(entity, 5, [tag], tags.tolist())
        tags_by_element[tag] = tags
    extra = gmsh.model.addDiscreteEntity(0)
    gmsh.model.mesh.addNodes(0, extra, [9999], [20., 20., 20.])
    source = read_gmsh_hex8_mesh(gmsh)
    assert len(source.mesh.points) == 16
    assert 9999 not in source.node_tags
    model = build_model(source.mesh, integration_data=source.integration.full)
    topology = Hex8Topology.from_model(model)
    evaluated = Hex8().evaluate_reference(model, source.reference_rules.full_points)
    assembled = LinearElasticHex8Assembler(model, evaluated, np.eye(6)).assemble()
    assert assembled.stiffness.shape == (48, 48)
    sri = LinearElasticHex8Assembler(
        model, evaluated,
        LinearElasticIsotropic.from_young_poisson(1000., .49),
        integration_mode="h8r1", selective_integration=source.integration).assemble()
    assert sri.stiffness.shape == (48, 48)
    np.testing.assert_array_equal(topology.model_cell_indices, [0, 1])
    np.testing.assert_array_equal(source.integration.full.cell_point_offsets, [0, 8, 16])
    np.testing.assert_array_equal(source.integration.volumetric.cell_point_offsets, [0, 1, 2])
    for index, tag in enumerate(source.element_tags):
        np.testing.assert_array_equal(source.node_tags[topology.connectivity[index]], tags_by_element[tag])
        transform = transforms[tag-900]
        shift = np.array([4.*(tag-900), 0., 0.])
        for rule, reference in ((source.integration.full, source.reference_rules.full_points),
                                (source.integration.volumetric, source.reference_rules.volumetric_points)):
            np.testing.assert_allclose(rule.cells[index].points, .5*(reference+1.) @ transform.T+shift)
            np.testing.assert_allclose(rule.cells[index].measure, np.linalg.det(transform))
finally:
    gmsh.finalize()
'''
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_reader_removes_unused_nodes_and_preserves_tag_mapping(self):
        class ExtraNodes(_MeshApi):
            @staticmethod
            def getNodes():
                tags, points, _ = _MeshApi.getNodes()
                order = [3, 0, 7, 1, 5, 2, 6, 4]
                return (np.r_[999, tags[order]],
                        np.vstack(([9., 9., 9.], points.reshape(-1, 3)[order])).ravel(),
                        [])
        result = read_gmsh_hex8_mesh(SimpleNamespace(
            model=SimpleNamespace(mesh=ExtraNodes())))
        self.assertEqual(result.mesh.points.shape, (8, 3))
        self.assertNotIn(999, result.node_tags)
        connectivity = result.mesh.cells[0].connectivity[0]
        np.testing.assert_array_equal(result.node_tags[connectivity], np.arange(10, 81, 10))
        np.testing.assert_allclose(result.mesh.points[connectivity],
                                   0.5*(HEX8_REFERENCE_NODES+1.))
        self.assertEqual(result.integration.number_of_nodes, 8)
        self.assertFalse(result.node_tags.flags.writeable)

    def test_reader_rejects_mixed_or_higher_order_volume_elements(self):
        for kinds in ([5, 4], [5, 6], [12]):
            with self.subTest(kinds=kinds):
                api = SimpleNamespace(model=SimpleNamespace(mesh=SimpleNamespace(
                    getElementTypes=lambda dim: kinds)))
                with self.assertRaisesRegex(ValueError, "exclusively first-order HEX8"):
                    read_gmsh_hex8_mesh(api)

    def test_reference_rules_reject_non_gauss_points_and_weights(self):
        points, weights = tensor_product_gauss_rule(2, 3)
        for full_points, full_weights, volume_weight in (
                (np.zeros((8, 3)), weights, 8.),
                (points*0.5, weights, 8.),
                (points, weights*2., 8.),
                (points, weights, 1.)):
            with self.subTest(volume_weight=volume_weight, full_points=full_points):
                with self.assertRaises(ValueError):
                    GmshHex8ReferenceRules(full_points, full_weights,
                                          np.zeros((1, 3)), [volume_weight])

    def test_reader_retains_reference_to_physical_point_order(self):
        class ReorderedRule(_MeshApi):
            @staticmethod
            def getIntegrationPoints(element_type, integration_type):
                points, weights = _MeshApi.getIntegrationPoints(element_type, integration_type)
                return np.asarray(points).reshape(-1, 3)[::-1], weights[::-1]
        result = read_gmsh_hex8_mesh(SimpleNamespace(
            model=SimpleNamespace(mesh=ReorderedRule())))
        expected, _ = tensor_product_gauss_rule(2, 3)
        np.testing.assert_array_equal(result.reference_rules.full_points, expected[::-1])
        np.testing.assert_allclose(result.integration.full.cells[0].points,
                                   0.5*(result.reference_rules.full_points+1.))
        self.assertFalse(result.reference_rules.full_points.flags.writeable)

    def test_gmsh_node_order_is_frozen(self):
        np.testing.assert_array_equal(HEX8_REFERENCE_NODES, [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ])
        self.assertFalse(HEX8_REFERENCE_NODES.flags.writeable)

    def test_gmsh_adapter_reads_definition_rules_and_mesh(self):
        rules = read_gmsh_hex8_reference_rules(_GmshApi)
        self.assertEqual(rules.full_points.shape, (8, 3))
        self.assertEqual(rules.volumetric_points.shape, (1, 3))
        np.testing.assert_allclose(rules.volumetric_points, 0.0)
        mesh = read_gmsh_hex8_mesh(_GmshApi)
        np.testing.assert_array_equal(mesh.element_tags, [101])
        np.testing.assert_array_equal(
            mesh.mesh.cells[0].connectivity, np.arange(8).reshape(1, 8))
        self.assertAlmostEqual(mesh.integration.full.total_measure, 1.0)
        self.assertAlmostEqual(mesh.integration.volumetric.total_measure, 1.0)
        model = build_model(
            mesh.mesh, integration_data=mesh.integration.full)
        np.testing.assert_array_equal(
            Hex8Topology.from_model(model).connectivity, np.arange(8).reshape(1, 8))
        approximation = Hex8().evaluate_reference(
            model, mesh.reference_rules.full_points)
        np.testing.assert_allclose(
            approximation.evaluation_points,
            mesh.integration.full.flatten()[0])

    def test_gmsh_adapter_rejects_nonpositive_jacobian(self):
        class InvalidMeshApi(_MeshApi):
            @staticmethod
            def getJacobians(element_type, local_coordinates):
                jacobians, determinants, coordinates = _MeshApi.getJacobians(
                    element_type, local_coordinates)
                determinants[0] = -1.0e-15
                return jacobians, determinants, coordinates

        class InvalidGmshApi:
            class model:
                mesh = InvalidMeshApi()

        with self.assertRaisesRegex(ValueError, "non-positive Jacobian"):
            read_gmsh_hex8_mesh(InvalidGmshApi)


class TestHex8ApproximationContract(unittest.TestCase):
    def test_topology_preserves_indices_across_boundary_and_volume_blocks(self):
        model = ComputationalModel(
            nodes=np.vstack((HEX8_REFERENCE_NODES, HEX8_REFERENCE_NODES+[4., 0., 0.])),
            cells=(CellBlock("quad", [[0, 1, 2, 3]]),
                   CellBlock("hexahedron", [np.arange(8)]),
                   CellBlock("quad", [[8, 9, 10, 11]]),
                   CellBlock("hexahedron", [np.arange(8, 16)])))
        topology = Hex8Topology.from_model(model)
        np.testing.assert_array_equal(topology.model_cell_indices, [1, 3])
        np.testing.assert_array_equal(topology.connectivity, np.arange(16).reshape(2, 8))

    def setUp(self):
        self.model = ComputationalModel(
            nodes=0.5*(HEX8_REFERENCE_NODES+1.0),
            cells=(CellBlock("hexahedron", np.arange(8).reshape(1, 8)),),
        )
        self.topology = Hex8Topology.from_model(self.model)
        self.shape_data = ShapeFunctionData(
            supports=(np.arange(8),),
            values=(np.full(8, 1.0/8.0),),
            gradients=(np.zeros((8, 3)),),
        )

    def test_topology_is_derived_from_model_and_owns_arrays(self):
        topology = self.topology
        self.assertEqual(topology.element_count, 1)
        np.testing.assert_array_equal(topology.model_cell_indices, [0])
        source = self.model.cells[0].connectivity
        source[0, 0] = 7
        np.testing.assert_array_equal(topology.connectivity[0], np.arange(8))

    def test_evaluation_satisfies_common_approximation_contract(self):
        data = Hex8ApproximationData(
            topology=self.topology,
            evaluation_points=np.array([[0.5, 0.5, 0.5]]),
            reference_points=np.zeros((1, 3)),
            element_indices=np.array([0]),
            shape_data=self.shape_data,
        )
        np.testing.assert_array_equal(data.supports[0], np.arange(8))

    def test_contract_rejects_support_mismatch(self):
        reversed_shape = ShapeFunctionData(
            supports=(np.arange(7, -1, -1),),
            values=(np.full(8, 1.0/8.0),),
            gradients=(np.zeros((8, 3)),),
        )
        arguments = dict(
            topology=self.topology,
            evaluation_points=[[0.5, 0.5, 0.5]],
            reference_points=[[0.0, 0.0, 0.0]],
            element_indices=[0],
            shape_data=reversed_shape,
        )
        with self.assertRaisesRegex(ValueError, "element connectivity"):
            Hex8ApproximationData(**arguments)


class TestHex8SelectiveIntegrationContract(unittest.TestCase):
    def test_center_check_handles_translation_and_scale(self):
        reference, weights = tensor_product_gauss_rule(2, 3)
        for offset, size in ((0., 1.), (1.e9, 1.), (0., 1.e-9)):
            with self.subTest(offset=offset, size=size):
                full = GaussIntegrationData(8, (BackgroundCell(
                    np.arange(8), offset+size*reference, weights*size**3),))
                def center(delta):
                    return GaussIntegrationData(8, (BackgroundCell(
                        np.arange(8), [[offset+delta, offset, offset]], [8.*size**3]),))
                Hex8SelectiveIntegrationData(full, center(0.))
                with self.assertRaisesRegex(ValueError, "center"):
                    Hex8SelectiveIntegrationData(full, center(1.e-4*size))

    def test_rejects_coincident_full_points(self):
        full = GaussIntegrationData(8, (BackgroundCell(
            np.arange(8), np.zeros((8, 3)), np.ones(8)),))
        with self.assertRaisesRegex(ValueError, "distinct"):
            Hex8SelectiveIntegrationData(full, _unit_cube_rule(1))

    def test_eight_plus_one_rules_share_ordered_connectivity_and_center(self):
        data = Hex8SelectiveIntegrationData(
            full=_unit_cube_rule(2), volumetric=_unit_cube_rule(1))
        self.assertEqual(data.scheme_name, "hex8-selective-8+1")
        self.assertEqual(data.element_count, 1)
        self.assertNotIsInstance(data, IntegrationScheme)

    def test_rejects_wrong_center_connectivity_and_rule_size(self):
        full = _unit_cube_rule(2)
        wrong_center = GaussIntegrationData(
            number_of_nodes=8,
            cells=(BackgroundCell(np.arange(8), [[100.0, 100.0, 100.0]], [8.0]),),
        )
        with self.assertRaisesRegex(ValueError, "center"):
            Hex8SelectiveIntegrationData(full=full, volumetric=wrong_center)
        with self.assertRaisesRegex(ValueError, "connectivity differs"):
            Hex8SelectiveIntegrationData(
                full=full,
                volumetric=_unit_cube_rule(1, [1, 0, 2, 3, 4, 5, 6, 7]),
            )
        with self.assertRaisesRegex(ValueError, "eight points"):
            Hex8SelectiveIntegrationData(
                full=_unit_cube_rule(1), volumetric=_unit_cube_rule(1))


class TestIsotropicSelectiveSplit(unittest.TestCase):
    def test_material_owns_exact_volume_and_deviatoric_channels(self):
        material = LinearElasticIsotropic.from_young_poisson(210.0e9, 0.499)
        total = material.three_dimensional_matrix
        deviatoric = material.three_dimensional_deviatoric_matrix
        volumetric = material.three_dimensional_volumetric_matrix
        np.testing.assert_allclose(deviatoric+volumetric, total)
        np.testing.assert_allclose(
            deviatoric @ np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 0.0)

    def test_deviatoric_channel_does_not_lose_precision_at_large_bulk_ratio(self):
        low = LinearElasticIsotropic(1.0, 1.0e4)
        high = LinearElasticIsotropic(1.0, 1.0e20)
        np.testing.assert_allclose(
            low.three_dimensional_deviatoric_matrix,
            high.three_dimensional_deviatoric_matrix,
        )


if __name__ == "__main__":
    unittest.main()
