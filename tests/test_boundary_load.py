"""Physical-group selection, load resultants and boundary orientation."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assemble import assemble_boundary_load
from preprocessing import CellBlock, MeshData
from preprocessing.readers import read_msh


class BoundaryLoadTests(unittest.TestCase):
    def test_hex8_quad_traction_and_pressure_resultants(self):
        from preprocessing import create_structured_hex8_mesh

        mesh = create_structured_hex8_mesh(
            [0., 0., 0.], [1., 1., 1.], (1, 1, 1),
            include_boundary_faces=True)
        traction = assemble_boundary_load(
            mesh, "x_max", traction=[2., 3., 4.]).reshape(-1, 3)
        np.testing.assert_allclose(traction.sum(axis=0), [2., 3., 4.])
        moment = np.cross(mesh.points, traction).sum(axis=0)
        np.testing.assert_allclose(moment, np.cross([1., .5, .5], [2., 3., 4.]))
        pressure = assemble_boundary_load(
            mesh, "x_max", pressure=5.).reshape(-1, 3)
        np.testing.assert_allclose(pressure.sum(axis=0), [-5., 0., 0.], atol=1.e-14)

    def test_hex8_pressure_ignores_face_node_orientation(self):
        from preprocessing import create_structured_hex8_mesh

        mesh = create_structured_hex8_mesh(
            [0., 0., 0.], [1., 1., 1.], (1, 1, 1),
            include_boundary_faces=True)
        expected = assemble_boundary_load(mesh, "z_max", pressure=2.)
        mesh.cells[1].connectivity[:] = mesh.cells[1].connectivity[:, ::-1]
        actual = assemble_boundary_load(mesh, "z_max", pressure=2.)
        np.testing.assert_allclose(actual, expected, atol=1.e-15)

    def test_closed_hex8_pressure_has_zero_resultant(self):
        from preprocessing import create_structured_hex8_mesh

        mesh = create_structured_hex8_mesh(
            [-1., -2., -.5], [2., 1., 1.5], (2, 2, 2),
            include_boundary_faces=True)
        force = assemble_boundary_load(
            mesh, "boundary", pressure=3.).reshape(-1, 3)
        np.testing.assert_allclose(force.sum(axis=0), 0., atol=5.e-14)
        np.testing.assert_allclose(
            np.cross(mesh.points, force).sum(axis=0), 0., atol=5.e-14)
    def rectangle(self, reverse=False):
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        if reverse:
            edges = edges[:, ::-1]
        return MeshData(
            points=np.array([[0., 0.], [2., 0.], [2., 1.], [0., 1.]]),
            cells=(CellBlock("quad", np.array([[0, 1, 2, 3]])),
                   CellBlock("line", edges)),
            cell_sets={"bottom": np.array([1]), "all": np.arange(1, 5),
                       "separate": np.array([1, 3])},
        )

    def test_pressure_direction_and_reversed_connectivity(self):
        expected = np.array([[0., 3.], [0., 3.], [0., 0.], [0., 0.]])
        for reverse in (False, True):
            result = assemble_boundary_load(
                self.rectangle(reverse), "bottom", pressure=3.)
            np.testing.assert_allclose(result.reshape(-1, 2), expected)

    def test_closed_boundary_pressure_has_zero_resultant(self):
        force = assemble_boundary_load(self.rectangle(), "all", pressure=2.)
        np.testing.assert_allclose(force.reshape(-1, 2).sum(axis=0), 0., atol=1e-14)

    def test_linear_traction_consistent_nodal_forces(self):
        force = assemble_boundary_load(
            self.rectangle(), "bottom", traction=lambda x: (0., x[0]))
        np.testing.assert_allclose(
            force.reshape(-1, 2), [[0., 2/3], [0., 4/3], [0., 0.], [0., 0.]])

    def test_disconnected_group_uses_only_selected_edges(self):
        force = assemble_boundary_load(
            self.rectangle(), "separate", traction=(1., 0.))
        np.testing.assert_allclose(force.reshape(-1, 2), [[1., 0.]] * 4)

    def test_invalid_group_or_load_specification(self):
        with self.assertRaises(KeyError):
            assemble_boundary_load(self.rectangle(), "missing", pressure=1.)
        with self.assertRaises(ValueError):
            assemble_boundary_load(self.rectangle(), "bottom", pressure=1., traction=(1., 0.))

    def test_gmsh_cylinder_inner_and_outer_pressure(self):
        mesh = read_msh(
            ROOT / "benchmark/thick_cylinder_linear_hardening/mesh/cylinder_coarse.msh",
            dimension=2)
        for group, expected in (("inner_wall", [2., 2.]),
                                ("outer_wall", [-2.6, -2.6])):
            force = assemble_boundary_load(mesh, group, pressure=2.).reshape(-1, 2)
            np.testing.assert_allclose(force.sum(axis=0), expected, atol=1e-12)
            unloaded = np.setdiff1d(np.arange(len(mesh.points)), mesh.point_sets[group])
            np.testing.assert_array_equal(force[unloaded], 0.)


if __name__ == "__main__":
    unittest.main()
