from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"tests"))

from assemble import (
    build_structured_fbar_domains,
    reconstruct_fbar_deformation_gradients,
)
from test_updated_lagrangian import synthetic_spatial_assembler


def structured_indices(*shape):
    return np.array(list(np.ndindex(*shape)), dtype=int)


class TestStructuredFBarDomains(unittest.TestCase):
    def test_one_ring_domains_overlap_and_follow_cell_adjacency(self):
        indices = structured_indices(3, 3)
        domains = build_structured_fbar_domains(indices, np.ones(9))
        self.assertEqual(domains.number_of_domains, 9)
        self.assertEqual(domains.ring_depth, 1)
        np.testing.assert_array_equal(
            np.sort(domains.domain_sizes), [3, 3, 3, 3, 4, 4, 4, 4, 5])
        center = np.ravel_multi_index((1, 1), (3, 3))
        np.testing.assert_array_equal(
            domains.domains[center].source_point_ids,
            [1, 3, 4, 5, 7])
        self.assertGreater(
            sum(center in domain.source_point_ids for domain in domains.domains),
            1)

    def test_ring_two_expands_topological_star(self):
        domains = build_structured_fbar_domains(
            structured_indices(5, 5), np.ones(25), ring_depth=2)
        center = np.ravel_multi_index((2, 2), (5, 5))
        corner = np.ravel_multi_index((0, 0), (5, 5))
        self.assertEqual(domains.domains[center].source_point_ids.size, 13)
        self.assertEqual(domains.domains[corner].source_point_ids.size, 6)

    def test_one_ring_works_for_non_even_3d_grid(self):
        domains = build_structured_fbar_domains(
            structured_indices(3, 3, 3), np.ones(27))
        center = np.ravel_multi_index((1, 1, 1), (3, 3, 3))
        corner = np.ravel_multi_index((0, 0, 0), (3, 3, 3))
        self.assertEqual(domains.domains[center].source_point_ids.size, 7)
        self.assertEqual(domains.domains[corner].source_point_ids.size, 4)

    def test_reference_volume_projection_preserves_constants(self):
        indices = structured_indices(4, 3)
        volumes = np.linspace(0.4, 1.6, len(indices))
        domains = build_structured_fbar_domains(indices, volumes)
        projected = domains.project(np.full(len(indices), 1.037))
        np.testing.assert_allclose(projected, 1.037, atol=2.0e-16)
        self.assertLess(domains.maximum_partition_error, 3.0e-16)
        for domain in domains.domains:
            expected = volumes[domain.source_point_ids]/domain.reference_volume
            np.testing.assert_allclose(domain.weights, expected, atol=2.0e-16)
            self.assertGreaterEqual(float(np.min(domain.weights)), 0.0)

    def test_checkerboard_amplitude_is_reduced(self):
        indices = structured_indices(5, 5)
        domains = build_structured_fbar_domains(indices, np.ones(25))
        checkerboard = 1.0+0.17*(-1.0)**np.sum(indices, axis=1)
        projected = domains.project(checkerboard)
        self.assertLess(
            np.linalg.norm(projected-1.0), np.linalg.norm(checkerboard-1.0))
        self.assertLess(np.max(np.abs(projected-1.0)), 0.17)

    def test_material_interfaces_are_never_crossed(self):
        indices = structured_indices(4, 3)
        regions = (indices[:, 0] >= 2).astype(int)
        domains = build_structured_fbar_domains(
            indices, np.ones(len(indices)), regions)
        for domain in domains.domains:
            self.assertEqual(
                np.unique(regions[domain.source_point_ids]).tolist(),
                [regions[domain.target_point_id]])
            self.assertGreaterEqual(domain.source_point_ids.size, 2)

    def test_isolated_material_point_is_rejected(self):
        indices = structured_indices(2, 2)
        regions = np.array([1, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "isolated integration point"):
            build_structured_fbar_domains(
                indices, np.ones(len(indices)), regions)

    def test_fbar_reconstruction_has_projected_determinant(self):
        F2 = np.array([[[1.1, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 1.0]]])
        J2 = np.linalg.det(F2)
        Jbar2 = np.array([1.07])
        Fbar2 = reconstruct_fbar_deformation_gradients(F2, J2, Jbar2, 2)
        np.testing.assert_allclose(np.linalg.det(Fbar2), Jbar2, atol=2.0e-16)
        np.testing.assert_allclose(
            Fbar2[0, :2, :2]/np.sqrt(Jbar2[0]),
            F2[0, :2, :2]/np.sqrt(J2[0]), atol=2.0e-16)

        F3 = np.array([[[1.04, 0.02, 0.01], [0.0, 0.97, 0.03],
                        [0.01, 0.0, 1.02]]])
        J3 = np.linalg.det(F3)
        Jbar3 = np.array([0.99])
        Fbar3 = reconstruct_fbar_deformation_gradients(F3, J3, Jbar3, 3)
        np.testing.assert_allclose(np.linalg.det(Fbar3), Jbar3, atol=3.0e-16)


class TestFBarVolumeAssembly(unittest.TestCase):
    def setUp(self):
        self.domains = build_structured_fbar_domains(
            structured_indices(2, 2), np.full(4, 0.175))
        self.displacement = np.array([
            [0.02, -0.01],
            [0.05, 0.01],
            [-0.01, 0.04],
            [0.00, -0.02],
        ])
        self.direction = np.array([
            [0.013, -0.009],
            [-0.006, 0.011],
            [0.008, 0.004],
            [-0.010, -0.005],
        ])

    def assembler(self, **kwargs):
        return synthetic_spatial_assembler(
            0.0, fbar_domains=self.domains, **kwargs)

    def volume_energy(self, assembler, displacement):
        state = assembler.evaluate_fbar_state(displacement)
        return float(np.dot(
            assembler.integration_volume,
            [assembler.material.volumetric_response(J).energy
             for J in state.projected_jacobian]))

    def test_volumetric_energy_derivatives(self):
        material = self.assembler().material
        J = 1.08
        step = 1.0e-6
        response = material.volumetric_response(J)
        energy_plus = material.volumetric_response(J+step).energy
        energy_minus = material.volumetric_response(J-step).energy
        pressure_plus = material.volumetric_response(J+step).pressure
        pressure_minus = material.volumetric_response(J-step).pressure
        self.assertAlmostEqual(
            (energy_plus-energy_minus)/(2.0*step),
            response.pressure, places=5)
        self.assertAlmostEqual(
            (pressure_plus-pressure_minus)/(2.0*step),
            response.tangent, places=5)

    def test_reference_state_and_rigid_rotation_have_zero_volume_force(self):
        assembler = self.assembler()
        zero = np.zeros((4, 2))
        force, tangent, energy = assembler._assemble_fbar_volume(
            zero, need_tangent=True)
        np.testing.assert_allclose(force, 0.0, atol=1.0e-12)
        self.assertAlmostEqual(energy, 0.0, places=12)
        self.assertLess(
            np.linalg.norm(tangent.toarray()-tangent.toarray().T), 1.0e-10)

        angle = 0.17
        rotation = np.array([
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)]])
        coefficients = np.linalg.lstsq(
            assembler.gradients[0].T,
            (rotation-np.eye(2)).T, rcond=None)[0]
        state = assembler.evaluate_fbar_state(coefficients)
        np.testing.assert_allclose(state.raw_jacobian, 1.0, atol=2.0e-15)
        np.testing.assert_allclose(state.projected_jacobian, 1.0, atol=2.0e-15)
        self.assertLess(state.determinant_reconstruction_error, 3.0e-15)
        np.testing.assert_allclose(
            assembler._assemble_fbar_volume(
                coefficients, need_tangent=False)[0],
            0.0, atol=2.0e-10)

    def test_uniform_state_matches_local_volume_response(self):
        fbar = self.assembler()
        baseline = synthetic_spatial_assembler(0.0)
        fbar_total = fbar.assemble(self.displacement, need_tangent=True)
        baseline_total = baseline.assemble(self.displacement, need_tangent=True)
        np.testing.assert_allclose(
            fbar_total.residual, baseline_total.residual,
            rtol=2.0e-13, atol=2.0e-12)
        np.testing.assert_allclose(
            fbar_total.tangent.toarray(), baseline_total.tangent.toarray(),
            rtol=2.0e-12, atol=2.0e-10)

    def test_volume_residual_is_energy_gradient(self):
        assembler = self.assembler(vary_gradients=True)
        force = assembler._assemble_fbar_volume(
            self.displacement, need_tangent=False)[0]
        analytical = float(force @ self.direction.ravel())
        errors = []
        for step in (1.0e-5, 1.0e-6, 1.0e-7):
            numerical = (
                self.volume_energy(
                    assembler, self.displacement+step*self.direction)
                - self.volume_energy(
                    assembler, self.displacement-step*self.direction)
            )/(2.0*step)
            errors.append(abs(numerical-analytical)/max(1.0, abs(analytical)))
        self.assertLess(min(errors), 2.0e-9)

    def test_consistent_directional_tangent_and_symmetry(self):
        assembler = self.assembler(vary_gradients=True)
        force, tangent, _ = assembler._assemble_fbar_volume(
            self.displacement, need_tangent=True)
        matrix = tangent.toarray()
        symmetry_error = np.linalg.norm(matrix-matrix.T)/max(
            1.0, np.linalg.norm(matrix))
        self.assertLess(symmetry_error, 2.0e-14)
        errors = []
        analytical = tangent @ self.direction.ravel()
        for step in (1.0e-5, 1.0e-6, 1.0e-7):
            plus = assembler._assemble_fbar_volume(
                self.displacement+step*self.direction,
                need_tangent=False)[0]
            minus = assembler._assemble_fbar_volume(
                self.displacement-step*self.direction,
                need_tangent=False)[0]
            numerical = (plus-minus)/(2.0*step)
            errors.append(np.linalg.norm(numerical-analytical)/
                          max(1.0, np.linalg.norm(analytical)))
        self.assertLess(min(errors), 1.0e-8)
        self.assertEqual(force.shape, (assembler.num_dofs,))

    def test_effective_pressure_is_force_equivalent_scatter(self):
        assembler = self.assembler(vary_gradients=True)
        state = assembler.evaluate_fbar_state(self.displacement)
        alpha_from_effective = assembler.integration_volume*state.effective_pressure
        alpha_reference = np.zeros(assembler.num_nodes)
        for domain in self.domains.domains:
            target = domain.target_point_id
            alpha_reference[domain.source_point_ids] += (
                assembler.integration_volume[target]
                * state.projected_pressure[target]*domain.weights)
        np.testing.assert_allclose(alpha_from_effective, alpha_reference)

    def test_fbar_requires_isochoric_or_disabled_dev_taylor(self):
        with self.assertRaisesRegex(ValueError, "isochoric DEV Taylor"):
            synthetic_spatial_assembler(
                1.0, stabilization_mode="full",
                fbar_domains=self.domains)


if __name__ == "__main__":
    unittest.main()
