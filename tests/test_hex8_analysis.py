"""P2 end-to-end HEX8 loading, direct solve, reactions and output."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np

from analysis import LinearAnalysis, LinearAnalysisOptions
from approximation.fem import Hex8
from assemble import LinearElasticHex8Assembler, assemble_boundary_load
from core import BodyForce, DirichletCondition
from data_io import write_hex8_linear_result_vtu
from integration import tensor_product_gauss_rule
from materials import LinearElasticIsotropic
from preprocessing import (
    build_model, create_structured_hex8_mesh, gauss_integration_from_mesh,
)


class TestHex8LinearAnalysis(unittest.TestCase):
    def problem(self):
        mesh = create_structured_hex8_mesh(
            [0., 0., 0.], [1., 1., 1.], (1, 1, 1),
            include_boundary_faces=True)
        origin = np.flatnonzero(np.all(mesh.points == [0., 0., 0.], axis=1))
        y_anchor = np.flatnonzero(np.all(mesh.points == [0., 1., 0.], axis=1))
        mesh = replace(mesh, point_sets={
            **mesh.point_sets, "origin": origin, "y_anchor": y_anchor})
        integration = gauss_integration_from_mesh(mesh, order=2)
        conditions = (
            DirichletCondition("x_min", (0,), 0.),
            DirichletCondition("origin", (1, 2), 0.),
            DirichletCondition("y_anchor", (2,), 0.),
        )
        model = build_model(
            mesh, integration_data=integration,
            boundary_conditions=conditions)
        reference, _ = tensor_product_gauss_rule(2, 3)
        approximation = Hex8().evaluate_reference(model, reference)
        material = LinearElasticIsotropic.from_young_poisson(1000., .25)
        assembler = LinearElasticHex8Assembler(model, approximation, material)
        return mesh, model, approximation, material, assembler

    def test_uniform_traction_solution_reactions_and_stress(self):
        mesh, model, approximation, material, assembler = self.problem()
        traction_value = 10.
        force = assemble_boundary_load(
            mesh, "x_max", traction=[traction_value, 0., 0.])
        system = assembler.assemble(force)
        result = LinearAnalysis(
            model, options=LinearAnalysisOptions(
                field_dimension=3, boundary_enforcement="direct"),
        ).solve(approximation, system)
        self.assertTrue(result.solution.converged)
        exact = np.column_stack((
            traction_value/material.young_modulus*model.nodes[:, 0],
            -material.poisson_ratio*traction_value/material.young_modulus
            * model.nodes[:, 1],
            -material.poisson_ratio*traction_value/material.young_modulus
            * model.nodes[:, 2],
        ))
        np.testing.assert_allclose(result.coefficient_field, exact, atol=2.e-15)
        reaction = result.reaction_field
        np.testing.assert_allclose(reaction.sum(axis=0), [-traction_value, 0., 0.], atol=2.e-13)
        total_moment = np.cross(model.nodes, reaction+force.reshape(-1, 3)).sum(axis=0)
        np.testing.assert_allclose(total_moment, 0., atol=2.e-13)
        fields = assembler.evaluate_fields(result.coefficient_field)
        np.testing.assert_allclose(
            fields.integration_stress,
            np.tile([traction_value, 0., 0., 0., 0., 0.], (8, 1)), atol=2.e-12)

    def test_body_force_and_surface_force_are_added_once(self):
        mesh, model, approximation, material, _ = self.problem()
        model = replace(model, loads=(BodyForce([0., 0., -2.]),))
        assembler = LinearElasticHex8Assembler(model, approximation, material)
        surface = assemble_boundary_load(mesh, "z_max", traction=[0., 0., 3.])
        force = assembler.assemble(surface).external_force.reshape(-1, 3)
        np.testing.assert_allclose(force.sum(axis=0), [0., 0., 1.])

    def test_vtu_contains_nodal_and_element_fields(self):
        _, model, _, _, assembler = self.problem()
        displacement = np.column_stack((
            .01*model.nodes[:, 0], -.002*model.nodes[:, 1],
            -.002*model.nodes[:, 2]))
        fields = assembler.evaluate_fields(displacement)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"hex8.vtu"
            write_hex8_linear_result_vtu(
                output, model, displacement, fields, title="HEX8 test")
            root = ET.parse(output).getroot()
            point_names = {
                item.get("Name") for item in root.findall(".//PointData/DataArray")}
            cell_names = {
                item.get("Name") for item in root.findall(".//CellData/DataArray")}
            self.assertTrue({"displacement", "hydrostatic_pressure", "stress"}
                            <= point_names)
            self.assertTrue({"cell_pressure", "cell_stress"} <= cell_names)
            piece = root.find(".//Piece")
            self.assertEqual(piece.get("NumberOfCells"), "1")


if __name__ == "__main__":
    unittest.main()
