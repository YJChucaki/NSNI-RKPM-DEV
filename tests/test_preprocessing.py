"""Checks for the solver-neutral preprocessing layer."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from core import BodyForce, DirichletCondition
from integration import GaussIntegrationData, NodalIntegrationData
from preprocessing import (
    CellBlock,
    MeshData,
    PointCloud,
    build_model,
    gauss_integration_from_mesh,
    gauss_integration_from_msh,
    mesh_characteristic_spacing,
    nodal_integration_from_mesh,
    radius_supports,
)
from preprocessing.readers import read_mesh, read_msh, read_nodes


class TestPreprocessing(unittest.TestCase):
    def test_point_cloud_builds_solver_neutral_model(self):
        cloud = PointCloud(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            {"fixed": np.array([0, 2])},
        )
        model = build_model(cloud, metadata={"units": "mm"})
        self.assertEqual(model.dimension, 2)
        self.assertEqual(model.number_of_nodes, 3)
        np.testing.assert_array_equal(model.node_sets["fixed"], [0, 2])
        self.assertEqual(model.metadata["units"], "mm")

    def test_mesh_connectivity_is_validated(self):
        block = CellBlock("triangle", np.array([[0, 1, 2]]))
        mesh = MeshData(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            (block,),
        )
        model = build_model(mesh)
        self.assertEqual(model.cells[0].cell_type, "triangle")
        with self.assertRaises(ValueError):
            MeshData(mesh.points, (CellBlock("triangle", [[0, 1, 3]]),))

    def test_text_reader_handles_one_based_connectivity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nodes_path = root/"nodes.txt"
            cells_path = root/"cells.txt"
            np.savetxt(nodes_path, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            np.savetxt(cells_path, [[1, 2, 3]], fmt="%d")
            mesh = read_mesh(
                nodes_path, cells_path, cell_type="triangle", index_base=1)
            np.testing.assert_array_equal(
                mesh.cells[0].connectivity, np.array([[0, 1, 2]]))
            np.testing.assert_allclose(read_nodes(nodes_path), mesh.points)

    def test_ascii_gmsh_reader_and_mesh_nodal_integration(self):
        msh = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
2 1 "domain"
$EndPhysicalNames
$Nodes
4
10 0 0 0
20 1 0 0
30 1 1 0
40 0 1 0
$EndNodes
$Elements
2
1 2 2 1 1 10 20 30
2 2 2 1 1 10 30 40
$EndElements
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"square.msh"
            path.write_text(msh, encoding="utf-8")
            mesh = read_msh(path)

        self.assertEqual(mesh.points.shape, (4, 2))
        self.assertEqual(mesh.cells[0].cell_type, "triangle")
        np.testing.assert_array_equal(mesh.point_sets["domain"], np.arange(4))
        np.testing.assert_array_equal(mesh.point_sets["boundary"], np.arange(4))
        np.testing.assert_array_equal(mesh.cell_sets["domain"], np.arange(2))
        integration = nodal_integration_from_mesh(mesh)
        self.assertAlmostEqual(float(np.sum(integration.volumes)), 1.0)
        self.assertTrue(np.all(integration.volumes > 0.0))
        self.assertGreater(mesh_characteristic_spacing(mesh), 0.0)

    def test_ascii_gmsh_cells_build_background_gauss_integration(self):
        msh = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
2 1 "domain"
$EndPhysicalNames
$Nodes
4
10 0 0 0
20 1 0 0
30 1 1 0
40 0 1 0
$EndNodes
$Elements
6
1 1 2 0 1 10 20
2 1 2 0 1 20 30
3 1 2 0 1 30 40
4 1 2 0 1 40 10
5 2 2 1 1 10 20 30
6 2 2 1 1 10 30 40
$EndElements
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"square.msh"
            path.write_text(msh, encoding="utf-8")
            mesh, integration = gauss_integration_from_msh(
                path, order=2, cell_set="domain")
        self.assertIsInstance(integration, GaussIntegrationData)
        self.assertEqual(len(integration.cells), 2)
        self.assertEqual(integration.integration_point_count, 6)
        self.assertAlmostEqual(integration.total_measure, 1.0)
        np.testing.assert_allclose(
            np.mean(integration.flatten()[0], axis=0), [0.5, 0.5])
        np.testing.assert_array_equal(mesh.points, np.array([
            [0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0],
        ]))

    def test_quad_and_hexahedron_gauss_measures(self):
        quad_points = np.array([
            [0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0],
        ])
        quad = MeshData(quad_points, (CellBlock("quad", [np.arange(4)]),))
        self.assertAlmostEqual(
            gauss_integration_from_mesh(quad, order=2).total_measure, 2.0)
        independent = gauss_integration_from_mesh(
            quad, order=2, number_of_nodes=9)
        self.assertEqual(independent.number_of_nodes, 9)
        self.assertEqual(independent.background_node_count, 4)

        hex_points = np.array([
            [0.0, 0.0, 0.0], [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 3.0], [2.0, 0.0, 3.0],
            [2.0, 1.0, 3.0], [0.0, 1.0, 3.0],
        ])
        hexahedron = MeshData(
            hex_points, (CellBlock("hexahedron", [np.arange(8)]),))
        self.assertAlmostEqual(
            gauss_integration_from_mesh(hexahedron, order=2).total_measure,
            6.0)

    def test_tetrahedral_median_dual_nodal_integration(self):
        points = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        mesh = MeshData(points, (CellBlock("tetra", [[0, 1, 2, 3]]),))
        integration = nodal_integration_from_mesh(mesh)

        np.testing.assert_allclose(integration.volumes, 1.0/24.0)
        self.assertAlmostEqual(float(np.sum(integration.volumes)), 1.0/6.0)
        np.testing.assert_allclose(
            points+integration.first_moments,
            [[23.0/144.0, 23.0/144.0, 23.0/144.0],
             [25.0/48.0, 23.0/144.0, 23.0/144.0],
             [23.0/144.0, 25.0/48.0, 23.0/144.0],
             [23.0/144.0, 23.0/144.0, 25.0/48.0]],
        )
        self.assertAlmostEqual(
            mesh_characteristic_spacing(mesh), 0.5*(1.0+np.sqrt(2.0)))

    def test_hexahedral_median_dual_nodal_integration(self):
        points = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ])
        mesh = MeshData(
            points, (CellBlock("hexahedron", [np.arange(8)]),))
        integration = nodal_integration_from_mesh(mesh)

        np.testing.assert_allclose(integration.volumes, 1.0/8.0)
        self.assertAlmostEqual(float(np.sum(integration.volumes)), 1.0)
        centroids = points+integration.first_moments
        np.testing.assert_allclose(
            np.sort(centroids, axis=0),
            np.sort(0.25+0.5*points, axis=0),
        )
        self.assertAlmostEqual(mesh_characteristic_spacing(mesh), 1.0)

    def test_radius_supports_are_deterministic(self):
        points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        supports = radius_supports(points, points, 1.01)
        self.assertEqual([item.tolist() for item in supports], [
            [0, 1], [0, 1, 2], [1, 2],
        ])

    def test_model_accepts_typed_integration_conditions_and_loads(self):
        cloud = PointCloud(
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            {"fixed": np.array([0, 2])},
        )
        integration = NodalIntegrationData(
            indices=np.array([0, 1, 2]),
            volumes=np.array([0.25, 0.50, 0.25]),
            first_moments=np.zeros((3, 2)),
            second_moments=np.repeat(np.eye(2)[None, :, :], 3, axis=0),
        )
        condition = DirichletCondition("fixed", (0, 1), values=[0.0, 0.1])
        load = BodyForce([0.0, -9.81])

        model = build_model(
            cloud,
            nodal_weights=np.array([0.25, 0.50, 0.25]),
            integration_data=integration,
            boundary_conditions=[condition],
            loads=[load],
        )

        self.assertIs(model.integration_data, integration)
        np.testing.assert_allclose(model.nodal_weights, [0.25, 0.50, 0.25])
        np.testing.assert_allclose(condition.values_for(2), [[0.0, 0.1], [0.0, 0.1]])
        np.testing.assert_allclose(
            load.values_for(3, 2), [[0.0, -9.81], [0.0, -9.81], [0.0, -9.81]])
        np.testing.assert_array_equal(integration.active, [True, True, True])

    def test_model_rejects_incompatible_typed_data(self):
        cloud = PointCloud(
            np.array([[0.0, 0.0], [1.0, 0.0]]),
            {"fixed": np.array([0])},
        )
        wrong_node_count = NodalIntegrationData(
            indices=[0],
            volumes=[1.0],
            first_moments=np.zeros((1, 2)),
            second_moments=np.zeros((1, 2, 2)),
        )
        with self.assertRaisesRegex(ValueError, "one entry per model node"):
            build_model(cloud, integration_data=wrong_node_count)
        with self.assertRaisesRegex(ValueError, "unknown boundary node set"):
            build_model(
                cloud,
                boundary_conditions=[DirichletCondition("missing", (0,))],
            )
        with self.assertRaisesRegex(ValueError, "outside the model dimension"):
            build_model(
                cloud,
                boundary_conditions=[DirichletCondition("fixed", (2,))],
            )
        with self.assertRaisesRegex(ValueError, "unknown load node set"):
            build_model(cloud, loads=[BodyForce([1.0, 0.0], "missing")])

    def test_nodal_integration_validates_active_cells_and_moments(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            NodalIntegrationData(
                indices=[0],
                volumes=[0.0],
                first_moments=np.zeros((1, 2)),
                second_moments=np.zeros((1, 2, 2)),
            )
        nonsymmetric = np.array([[[1.0, 1.0], [0.0, 1.0]]])
        with self.assertRaisesRegex(ValueError, "symmetric"):
            NodalIntegrationData(
                indices=[0],
                volumes=[1.0],
                first_moments=np.zeros((1, 2)),
                second_moments=nonsymmetric,
            )


if __name__ == "__main__":
    unittest.main()
