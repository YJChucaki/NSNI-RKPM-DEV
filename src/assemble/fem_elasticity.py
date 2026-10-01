"""Shared Gauss-channel assembly for small-strain solid elasticity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from integration import (
    GaussIntegrationData, Hex8SelectiveIntegrationData,
    tensor_product_gauss_rule,
)
from materials import LinearElasticIsotropic
from approximation.fem import FiniteElement
from approximation.fem.validation import validate_fem_quadrature
from .elasticity import (
    assemble_model_body_force,
    ElasticAssemblyResult, assemble_elasticity,
    strain_displacement_matrices,
)


@dataclass(frozen=True)
class LinearElasticFields:
    """Integration, element and plotting fields recovered from one solution."""

    integration_strain: np.ndarray
    integration_stress: np.ndarray
    integration_deviatoric_stress: np.ndarray | None
    element_volumetric_strain: np.ndarray
    element_pressure: np.ndarray
    element_stress: np.ndarray
    nodal_pressure: np.ndarray
    nodal_stress: np.ndarray

    def __post_init__(self) -> None:
        for name in (
                "integration_strain", "integration_stress",
                "element_volumetric_strain", "element_pressure",
                "element_stress", "nodal_pressure", "nodal_stress"):
            array = np.array(getattr(self, name), dtype=float, copy=True)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite")
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if self.integration_deviatoric_stress is not None:
            deviatoric = np.array(
                self.integration_deviatoric_stress, dtype=float, copy=True)
            if not np.all(np.isfinite(deviatoric)):
                raise ValueError("integration_deviatoric_stress must be finite")
            deviatoric.setflags(write=False)
            object.__setattr__(self, "integration_deviatoric_stress", deviatoric)


@dataclass(frozen=True)
class GaussElasticityChannel:
    """One material contribution evaluated on a physical quadrature rule."""
    approximation: object
    integration: GaussIntegrationData
    reference_weights: np.ndarray
    material_matrix: np.ndarray
    expected_reference: np.ndarray | None = None

    def __post_init__(self):
        for name in ("reference_weights", "material_matrix", "expected_reference"):
            value = getattr(self, name)
            if value is not None:
                value = np.array(value, dtype=float, copy=True)
                value.setflags(write=False)
                object.__setattr__(self, name, value)


class LinearElasticGaussAssembler:
    """Shared 3-D displacement elasticity for arbitrary FEM Gauss rules.

    Each channel contributes B.T D B once. Body force uses model quadrature
    independently of the number of constitutive channels.
    """
    def __init__(self, model, approximation, material_matrix, *, channels=None,
                 reference_weights=None, integration_config=None):
        if model.dimension != 3:
            raise ValueError("this assembler currently supports 3-D solid elasticity")
        self.model = model
        self.approximation = approximation
        self.material = material_matrix if isinstance(material_matrix, LinearElasticIsotropic) else None
        self.material_matrix = np.array(self.material.three_dimensional_matrix
            if self.material is not None else material_matrix, dtype=float, copy=True)
        if integration_config is not None:
            if channels is not None or reference_weights is not None:
                raise ValueError("integration_config cannot be combined with explicit channels or weights")
            if self.material is None:
                raise TypeError("selective integration requires LinearElasticIsotropic material data")
            if integration_config.full is not model.integration_data:
                raise ValueError("selective full rule must be model.integration_data")
            channels = []
            for index, (rule, part, reference, weight) in enumerate(integration_config.channels):
                evaluation = approximation if index == 0 else FiniteElement(
                    element=approximation.topology.element).evaluate_reference(model, reference)
                channels.append(GaussElasticityChannel(evaluation, rule,
                    np.full(len(evaluation.shape_data), weight),
                    getattr(self.material, f"three_dimensional_{part}_matrix"), reference))
        if channels is None:
            if reference_weights is None:
                raise ValueError("supply reference_weights or an integration_config")
            channels = (GaussElasticityChannel(approximation, model.integration_data,
                reference_weights, self.material_matrix),)
        elif reference_weights is not None:
            raise ValueError("explicit channels already contain reference weights")
        self.channels = tuple(channels)
        if not self.channels:
            raise ValueError("at least one material channel is required")
        for channel in self.channels:
            matrix = np.asarray(channel.material_matrix)
            if (matrix.shape != (6, 6) or not np.all(np.isfinite(matrix))
                    or not np.allclose(matrix, matrix.T, rtol=1.e-12, atol=1.e-14)):
                raise ValueError("material_matrix must be a finite symmetric 6-by-6 matrix")
        self._validate_alignment()

    def _validate_alignment(self):
        for channel in self.channels:
            if not np.array_equal(channel.approximation.topology.model_cell_indices,
                                  self.approximation.topology.model_cell_indices):
                raise ValueError("material channels must refer to the same ordered elements")
            reference_weights = np.asarray(channel.reference_weights)
            if (reference_weights.shape != (len(channel.approximation.shape_data),)
                    or not np.all(np.isfinite(reference_weights))):
                raise ValueError("reference weights must match channel evaluations")
            validate_fem_quadrature(self.model, channel.approximation,
                channel.integration, reference_weights, channel.expected_reference)
        if self.channels[0].integration is not self.model.integration_data:
            raise ValueError("first channel must use model.integration_data for body forces")
        if self.channels[0].approximation is not self.approximation:
            raise ValueError("first channel must use the supplied approximation")

    def _assemble_stiffness(self, approximation, weights, material) -> csr_matrix:
        point_count = len(approximation.shape_data)
        return assemble_elasticity(
            num_nodes=self.model.number_of_nodes, dimension=3,
            supports=approximation.supports, shapes=approximation.values,
            gradients=approximation.gradients, hessians=(None,)*point_count,
            integration_indices=np.arange(point_count),
            integration_volume=weights, material_matrix=material,
        ).stiffness

    def assemble(self, external_force=None):
        self._validate_alignment()
        stiffness = csr_matrix((3*self.model.number_of_nodes,)*2)
        for channel in self.channels:
            stiffness += self._assemble_stiffness(channel.approximation,
                channel.integration.flatten()[1], channel.material_matrix)
        force = assemble_model_body_force(self.model, self.approximation)
        if external_force is not None:
            additional = np.asarray(external_force, dtype=float).reshape(-1)
            if additional.shape != force.shape or not np.all(np.isfinite(additional)):
                raise ValueError("external_force must have one finite entry per DOF")
            force += additional
        return ElasticAssemblyResult(stiffness.tocsr(), force)

    def evaluate_fields(self, displacement):
        """Recover channel stresses, with cell-constant channels broadcast for output."""
        self._validate_alignment()
        displacement = np.asarray(displacement, dtype=float)
        if displacement.shape == (3*self.model.number_of_nodes,):
            displacement = displacement.reshape(-1, 3)
        if displacement.shape != (self.model.number_of_nodes, 3) or not np.all(np.isfinite(displacement)):
            raise ValueError("displacement must have shape (number_of_nodes, 3)")
        all_strains, all_stresses = [], []
        for channel in self.channels:
            strain = np.array([strain_displacement_matrices(g, dimension=3)[0]
                @ displacement[s].ravel() for s, g in zip(
                channel.approximation.supports, channel.approximation.gradients)])
            all_strains.append(strain)
            all_stresses.append(strain @ channel.material_matrix.T)
        strains = all_strains[0]
        stresses = all_stresses[0].copy()
        # Project each channel before adding hydrostatic stresses, avoiding
        # cancellation of small deviatoric terms in nearly incompressible solids.
        all_deviatoric = []
        for stress in all_stresses:
            deviatoric = stress.copy()
            deviatoric[:, :3] -= stress[:, :3].mean(axis=1)[:, None]
            all_deviatoric.append(deviatoric)
        dev = all_deviatoric[0].copy()
        count_elements = self.approximation.topology.element_count
        volume_strain = np.empty(count_elements)
        pressure = np.empty(count_elements)
        element_stress = np.empty((count_elements, 6))
        for e in range(count_elements):
            sl = self.model.integration_data.cell_point_slice(e)
            weights = self.model.integration_data.cells[e].weights
            volume_strain[e] = np.average(strains[sl, :3].sum(axis=1), weights=weights)
            for channel, strain, stress, deviatoric in zip(
                    self.channels[1:], all_strains[1:], all_stresses[1:], all_deviatoric[1:]):
                cs = channel.integration.cell_point_slice(e)
                if len(stress[cs]) == 1:
                    stresses[sl] += stress[cs][0]
                    dev[sl] += deviatoric[cs][0]
                    volume_strain[e] = strain[cs][0, :3].sum()
                elif np.array_equal(channel.approximation.evaluation_points[cs],
                                    self.approximation.evaluation_points[sl]):
                    stresses[sl] += stress[cs]
                    dev[sl] += deviatoric[cs]
                else:
                    raise ValueError("output requires coincident points or a cell-constant channel")
            element_stress[e] = np.average(stresses[sl], axis=0, weights=weights)
            pressure[e] = -element_stress[e, :3].mean()
        nodal_pressure = np.zeros(self.model.number_of_nodes)
        nodal_stress = np.zeros((self.model.number_of_nodes, 6))
        counts = np.zeros(self.model.number_of_nodes)
        for e, support in enumerate(self.approximation.topology.connectivity):
            nodal_pressure[support] += pressure[e]
            nodal_stress[support] += element_stress[e]
            counts[support] += 1
        used = counts > 0
        nodal_pressure[used] /= counts[used]
        nodal_stress[used] /= counts[used, None]
        return LinearElasticFields(strains, stresses, dev, volume_strain,
                                   pressure, element_stress, nodal_pressure, nodal_stress)


class LinearElasticHex8Assembler(LinearElasticGaussAssembler):
    """Compatibility constructor for the standard HEX8 full/H8R1 configurations."""
    def __init__(self, model, approximation, material_matrix, *, integration_mode="full",
                 selective_integration=None):
        if integration_mode not in ("full", "h8r1"):
            raise ValueError("integration_mode must be 'full' or 'h8r1'")
        reference, _ = tensor_product_gauss_rule(2, 3)
        material = material_matrix if isinstance(material_matrix, LinearElasticIsotropic) else None
        matrix = material.three_dimensional_matrix if material is not None else material_matrix
        if integration_mode == "h8r1":
            if material is None:
                raise TypeError("H8R1 requires LinearElasticIsotropic material data")
            if not isinstance(selective_integration, Hex8SelectiveIntegrationData):
                raise TypeError("H8R1 requires Hex8SelectiveIntegrationData")
            if selective_integration.full is not model.integration_data:
                raise ValueError("selective full rule must be model.integration_data")
            self.integration_mode = integration_mode
            self.selective_integration = selective_integration
            super().__init__(model, approximation, material_matrix,
                             integration_config=selective_integration)
            self.volumetric_approximation = self.channels[1].approximation
            return
        else:
            if selective_integration is not None:
                raise ValueError("selective_integration is only valid for H8R1")
            channels = (GaussElasticityChannel(approximation, model.integration_data,
                np.ones(len(approximation.shape_data)), matrix, reference),)
            self.volumetric_approximation = None
        self.integration_mode = integration_mode
        self.selective_integration = selective_integration
        super().__init__(model, approximation, material_matrix, channels=channels)

Hex8LinearElasticFields = LinearElasticFields
