"""Shared FEM evaluation and Gauss assembly across element definitions."""
import unittest
from dataclasses import replace
import numpy as np
from approximation.fem import FiniteElement, HEX8, TET4
from assemble import LinearElasticGaussAssembler, LinearElasticHex8Assembler, GaussElasticityChannel
from core import BodyForce
from integration import Hex8SelectiveIntegrationData, tensor_product_gauss_rule
from materials import LinearElasticIsotropic
from preprocessing import MeshData, CellBlock, build_model, gauss_integration_from_mesh, create_structured_hex8_mesh


class TestSharedFemGauss(unittest.TestCase):
    def test_tetrahedron_uses_shared_mapping_body_force_stiffness_and_fields(self):
        mesh = MeshData(points=np.vstack((np.zeros(3), np.eye(3))),
                        cells=(CellBlock('tetra', [[0, 1, 2, 3]]),))
        model = build_model(mesh, integration_data=gauss_integration_from_mesh(mesh, 1),
                            loads=(BodyForce([2., -3., 4.]),))
        approximation = FiniteElement(element=TET4).evaluate_reference(model, [[.25]*3])
        material = LinearElasticIsotropic.from_young_poisson(1200., .3)
        assembler = LinearElasticGaussAssembler(model, approximation, material,
                                               reference_weights=[1./6.])
        result = assembler.assemble()
        gradients = np.vstack((-np.ones(3), np.eye(3)))
        np.testing.assert_allclose(approximation.gradients[0], gradients)
        np.testing.assert_allclose(result.external_force.reshape(-1, 3),
                                   np.tile([2., -3., 4.], (4, 1))/24.)
        eigenvalues = np.linalg.eigvalsh(result.stiffness.toarray())
        self.assertEqual(np.count_nonzero(np.abs(eigenvalues) < 1.e-9), 6)
        u = model.nodes*np.array([.01, -.002, .003])
        strain = np.array([.01, -.002, .003, 0., 0., 0.])
        expected = material.three_dimensional_matrix@strain
        np.testing.assert_allclose(assembler.evaluate_fields(u).element_stress[0], expected)
        self.assertAlmostEqual(.5*u.ravel()@result.stiffness@u.ravel(),
                               strain@expected/12.)

    def test_hex8_order_three_and_legacy_order_two_agree_on_affine_cell(self):
        mesh = create_structured_hex8_mesh([0,0,0], [1,1,1], (1,1,1))
        material = LinearElasticIsotropic.from_young_poisson(1000., .25)
        matrices=[]
        for order in (2,3):
            model=build_model(mesh, integration_data=gauss_integration_from_mesh(mesh,order))
            points, weights=tensor_product_gauss_rule(order,3)
            data=FiniteElement(element=HEX8).evaluate_reference(model,points)
            assembler=LinearElasticGaussAssembler(model,data,material,reference_weights=weights)
            matrices.append(assembler.assemble().stiffness.toarray())
        np.testing.assert_allclose(*matrices, atol=1.e-12)

    def test_h8r1_configuration_uses_shared_entry_and_rejects_stale_center_data(self):
        mesh=create_structured_hex8_mesh([0,0,0],[1,1,1],(1,1,1))
        full=gauss_integration_from_mesh(mesh,2)
        config=Hex8SelectiveIntegrationData(full,gauss_integration_from_mesh(mesh,1))
        model=build_model(mesh,integration_data=full)
        approximation=FiniteElement(element=HEX8).evaluate_reference(model,tensor_product_gauss_rule(2,3)[0])
        material=LinearElasticIsotropic.from_young_poisson(1000.,.49)
        common=LinearElasticGaussAssembler(model,approximation,material,integration_config=config)
        legacy=LinearElasticHex8Assembler(model,approximation,material,integration_mode='h8r1',selective_integration=config)
        np.testing.assert_allclose(common.assemble().stiffness.toarray(),legacy.assemble().stiffness.toarray())
        center=common.channels[1]
        corrupt=replace(center.approximation,shape_data=replace(center.approximation.shape_data,
            gradients=tuple(2*g for g in center.approximation.gradients)))
        with self.assertRaisesRegex(ValueError,'shape data is stale'):
            LinearElasticGaussAssembler(model,approximation,material,
                channels=(common.channels[0],replace(center,approximation=corrupt)))

    def test_reference_weights_are_checked_and_owned(self):
        mesh=create_structured_hex8_mesh([0,0,0],[1,1,1],(1,1,1))
        model=build_model(mesh,integration_data=gauss_integration_from_mesh(mesh,2))
        p,w=tensor_product_gauss_rule(2,3)
        data=FiniteElement(element=HEX8).evaluate_reference(model,p)
        with self.assertRaisesRegex(ValueError,'weights'):
            LinearElasticGaussAssembler(model,data,np.eye(6),reference_weights=w*2)
        assembler=LinearElasticGaussAssembler(model,data,np.eye(6),reference_weights=w)
        w[:]=0
        assembler.assemble()

if __name__ == '__main__':
    unittest.main()
