"""Direct tests for the shared assembly package."""

import unittest

import numpy as np

from assemble.elasticity import (
    LinearElasticRKPMAssembler,
    assemble_direct_vector_load,
    assemble_rkpm_elasticity,
    assemble_vector_load,
    strain_displacement_matrices,
)
from approximation.meshfree.geometry import RkpmApproximationData
from core import BodyForce, ComputationalModel
from integration import NodalIntegrationData
from assemble.poisson import PoissonRKPMAssembler, assemble_rkpm_poisson


class ElasticAssemblyTests(unittest.TestCase):
    def test_typed_assembler_consumes_body_force_from_model(self):
        supports = (np.array([0, 1]), np.array([0, 1]))
        shapes = (np.array([0.25, 0.75]), np.array([0.5, 0.5]))
        gradients = (
            np.array([[-1.0, 0.5], [1.0, -0.5]]),
            np.zeros((2, 2)),
        )
        hessians = (np.zeros((2, 2, 2)), np.zeros((2, 2, 2)))
        model = ComputationalModel(
            nodes=np.zeros((2, 2)),
            integration_data=NodalIntegrationData(
                indices=np.array([0]),
                volumes=np.array([2.5, 0.0]),
                first_moments=np.zeros((2, 2)),
                second_moments=np.zeros((2, 2, 2)),
            ),
            loads=(BodyForce([6.0, -2.0]),),
        )
        approximation = RkpmApproximationData.from_arrays(
            evaluation_points=model.nodes,
            supports=supports,
            values=shapes,
            gradients=gradients,
            hessians=hessians,
        )
        assembler = LinearElasticRKPMAssembler(
            model, approximation, np.diag([2.0, 3.0, 4.0]))

        result = assembler.assemble()

        B, _ = strain_displacement_matrices(gradients[0], dimension=2)
        np.testing.assert_allclose(
            result.stiffness.toarray(),
            2.5*B.T @ np.diag([2.0, 3.0, 4.0]) @ B,
        )
        np.testing.assert_allclose(
            result.external_force,
            np.array([3.75, -1.25, 11.25, -3.75]),
        )

    def test_two_dimensional_stiffness_and_body_force(self):
        support = [np.array([0, 1])]
        shape = [np.array([0.25, 0.75])]
        gradient = [np.array([[-1.0, 0.5], [1.0, -0.5]])]
        hessian = [np.zeros((2, 2, 2))]
        material = np.diag([2.0, 3.0, 4.0])
        volume = np.array([2.5])
        body = np.array([[6.0, -2.0]])
        result = assemble_rkpm_elasticity(
            num_nodes=2,
            dimension=2,
            supports=support,
            shapes=shape,
            gradients=gradient,
            hessians=hessian,
            integration_indices=np.array([0]),
            integration_volume=volume,
            material_matrix=material,
            body_force=body,
        )
        B, _ = strain_displacement_matrices(gradient[0], dimension=2)
        np.testing.assert_allclose(result.stiffness.toarray(), volume[0] * B.T @ material @ B)
        np.testing.assert_allclose(
            result.external_force,
            np.array([3.75, -1.25, 11.25, -3.75]),
        )

    def test_surface_load_uses_arbitrary_supports(self):
        force = assemble_vector_load(
            2, 2,
            [np.array([0, 1])],
            [np.array([0.4, 0.6])],
            np.array([3.0]),
            np.array([[0.0, 5.0]]),
        )
        np.testing.assert_allclose(force, [0.0, 6.0, 0.0, 9.0])

    def test_direct_vector_load_bypasses_shape_functions(self):
        force = assemble_direct_vector_load(
            3, 2,
            np.array([2.0, 0.0, 4.0]),
            np.array([[1.0, -3.0], [8.0, 9.0], [-2.0, 0.5]]),
            np.array([0, 2]),
        )
        np.testing.assert_allclose(force, [2.0, -6.0, 0.0, 0.0, -8.0, 2.0])


class PoissonAssemblyTests(unittest.TestCase):
    def test_typed_poisson_assembler(self):
        gradient = np.array([[-1.0, 0.0], [1.0, 0.0]])
        model = ComputationalModel(
            nodes=np.zeros((2, 2)),
            integration_data=NodalIntegrationData(
                indices=np.array([0]),
                volumes=np.array([2.0, 0.0]),
                first_moments=np.zeros((2, 2)),
                second_moments=np.zeros((2, 2, 2)),
            ),
        )
        approximation = RkpmApproximationData.from_arrays(
            evaluation_points=model.nodes,
            supports=(np.array([0, 1]), np.array([0, 1])),
            values=(np.array([0.5, 0.5]), np.array([0.5, 0.5])),
            gradients=(gradient, np.zeros((2, 2))),
            hessians=(np.zeros((2, 2, 2)), np.zeros((2, 2, 2))),
            third_derivatives=(
                np.zeros((2, 2, 2, 2)),
                np.zeros((2, 2, 2, 2)),
            ),
        )

        result = PoissonRKPMAssembler(model, approximation).assemble(
            np.array([4.0, 0.0]))

        np.testing.assert_allclose(
            result.base_stiffness.toarray(), 2.0*gradient @ gradient.T)
        np.testing.assert_allclose(result.nodal_force, [4.0, 4.0])

    def test_base_stiffness_and_nodal_source(self):
        gradient = np.array([[-1.0, 0.0], [1.0, 0.0]])
        result = assemble_rkpm_poisson(
            supports=[np.array([0, 1])],
            shapes=[np.array([0.5, 0.5])],
            gradients=[gradient],
            hessians=[np.zeros((2, 2, 2))],
            third_derivatives=[np.zeros((2, 2, 2, 2))],
            integration_volume=np.array([2.0]),
            first_moment=np.zeros((1, 2)),
            second_moment=np.zeros((1, 2, 2)),
            source_values=np.array([4.0]),
            num_nodes=2,
        )
        np.testing.assert_allclose(
            result.base_stiffness.toarray(), 2.0 * gradient @ gradient.T)
        np.testing.assert_allclose(result.nodal_force, [4.0, 4.0])


if __name__ == "__main__":
    unittest.main()
