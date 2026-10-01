"""Reference-form finite-strain Gauss assembly for the shared Newton API."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from approximation.fem import FiniteElement, FiniteElementApproximationData, HEX8
from approximation.fem.validation import validate_fem_quadrature
from core.tensor import stress_to_voigt
from formulations.hyperelastic.kinematics import b_green_3d
from formulations.hyperelastic.weak_form import reference_internal_force, reference_tangent
from integration import GaussIntegrationData, Hex8SelectiveIntegrationData
from materials import UpdatedLagrangianNeoHookean
from .elasticity import assemble_model_body_force
from .updated_lagrangian import SpatialAssemblyResult
from .updated_lagrangian_backend import resolve_assembly_threads


@dataclass(frozen=True)
class FiniteStrainFields:
    """Primary-rule plotting fields and element channel averages.

    energy_density combines channels for plotting only. Obtain discrete
    energy from assemble(), which uses each channel's own weights.
    """

    deformation_jacobian: np.ndarray
    cauchy_stress: np.ndarray
    pressure: np.ndarray
    energy_density: np.ndarray
    element_jacobian: np.ndarray
    element_pressure: np.ndarray


@dataclass(frozen=True)
class FiniteStrainGaussChannel:
    """An evaluated rule and one energy-consistent material contribution."""

    approximation: FiniteElementApproximationData
    integration: GaussIntegrationData
    reference_weights: np.ndarray
    part: str = "total"
    expected_reference: np.ndarray | None = None

    def __post_init__(self):
        if self.part not in ("total", "isochoric", "volumetric"):
            raise ValueError("unknown material channel")
        weights = np.array(self.reference_weights, dtype=float, copy=True)
        if (weights.shape != (len(self.approximation.shape_data),)
                or not np.all(np.isfinite(weights)) or np.any(weights <= 0)):
            raise ValueError("reference weights must be positive and match evaluations")
        weights.setflags(write=False)
        object.__setattr__(self, "reference_weights", weights)
        if self.expected_reference is not None:
            points = np.array(self.expected_reference, dtype=float, copy=True)
            points.setflags(write=False)
            object.__setattr__(self, "expected_reference", points)


class FiniteStrainGaussAssembler:
    """3-D hyperelastic Gauss assembly, independent of element and rule size.

    Uses reference gradients, PK2 stress and the Green strain operator.
    The resulting equilibrium state implements the shared spatial Newton
    solver interface; the solver name does not change this reference form.
    """

    def __init__(self, model, approximation, material, *, channels=None,
                 reference_weights=None, integration_config=None,
                 assembly_backend="python", assembly_threads=0):
        if model.dimension != 3:
            raise ValueError("finite-strain Gauss assembly requires a 3-D model")
        if not isinstance(approximation, FiniteElementApproximationData):
            raise TypeError("approximation must be finite-element data")
        if integration_config is not None:
            if channels is not None or reference_weights is not None:
                raise ValueError("integration_config cannot be combined with channels or weights")
            channels = []
            for index, (rule, part, reference, weight) in enumerate(integration_config.channels):
                evaluation = approximation if index == 0 else FiniteElement(
                    element=approximation.topology.element).evaluate_reference(model, reference)
                channels.append(FiniteStrainGaussChannel(
                    evaluation, rule, np.full(len(evaluation.shape_data), weight),
                    "isochoric" if part == "deviatoric" else part, reference))
        if channels is None:
            if reference_weights is None:
                raise ValueError("supply reference_weights, channels or integration_config")
            channels = (FiniteStrainGaussChannel(
                approximation, model.integration_data, reference_weights),)
        elif reference_weights is not None:
            raise ValueError("explicit channels already contain reference weights")
        self.channels = tuple(channels)
        parts = tuple(channel.part for channel in self.channels)
        if parts not in (("total",), ("isochoric", "volumetric")):
            raise ValueError("use one total channel or paired isochoric/volumetric channels")
        if parts != ("total",) and not getattr(material, "supports_energy_split", False):
            raise ValueError("selective integration requires an energy-consistent material split")
        self.model = model
        self.approximation = approximation
        self.material = material
        self.dimension = 3
        self.num_nodes = model.number_of_nodes
        self.num_dofs = 3*self.num_nodes
        self.element_count = approximation.topology.element_count
        self.connectivity = approximation.topology.connectivity
        self.nodes_per_element = approximation.topology.element.node_count
        self.local_dof_count = 3*self.nodes_per_element
        self.assembly_backend = str(assembly_backend)
        if self.assembly_backend not in ("python", "taichi_cpu"):
            raise ValueError(
                "FEM assembly_backend must be python or taichi_cpu")
        self.assembly_threads = resolve_assembly_threads(assembly_threads)
        self.assembly_backend_used = self.assembly_backend
        self.assembly_call_count = 0
        self.assembly_seconds = 0.0
        self.last_assembly_seconds = 0.0
        self._validate_alignment()
        self._build_static_assembly_data()
        self._taichi_backend = None
        if self.assembly_backend == "taichi_cpu":
            from .taichi_fem import AVAILABLE, TaichiFiniteStrainGaussBackend
            if not AVAILABLE:
                raise ImportError(
                    "the Taichi FEM backend requires the optional 'taichi' package")
            self._taichi_backend = TaichiFiniteStrainGaussBackend(self)

    def _build_static_assembly_data(self) -> None:
        """Cache topology-only scatter indices shared by all backends."""
        components = np.arange(3, dtype=np.int64)
        self.element_dofs = (
            3*np.asarray(self.connectivity, dtype=np.int64)[:, :, None]
            + components[None, None, :]).reshape(
                self.element_count, self.local_dof_count)
        self.local_rows = np.repeat(
            self.element_dofs, self.local_dof_count, axis=1)
        self.local_columns = np.tile(
            self.element_dofs, (1, self.local_dof_count))
        for data in (self.element_dofs, self.local_rows, self.local_columns):
            data.setflags(write=False)

    def _validate_alignment(self):
        if (self.channels[0].integration is not self.model.integration_data
                or self.channels[0].approximation is not self.approximation):
            raise ValueError("first channel must use model.integration_data and approximation")
        for channel in self.channels:
            if (channel.approximation.topology.element != self.approximation.topology.element
                    or not np.array_equal(channel.approximation.topology.model_cell_indices,
                                          self.approximation.topology.model_cell_indices)):
                raise ValueError("channels must use the same ordered elements")
            validate_fem_quadrature(self.model, channel.approximation,
                channel.integration, channel.reference_weights, channel.expected_reference)

    @staticmethod
    def _local_dofs(support: np.ndarray) -> np.ndarray:
        return (3*support[:, None]+np.arange(3)[None, :]).reshape(-1)

    @staticmethod
    def _channel_response(
            displacement: np.ndarray,
            support: np.ndarray,
            gradients: np.ndarray,
            weight: float,
            material: UpdatedLagrangianNeoHookean,
            channel: str,
            need_tangent: bool,
            ) -> tuple[np.ndarray, np.ndarray | None, float, float]:
        local_displacement = displacement[support]
        deformation = np.eye(3)+local_displacement.T @ gradients
        response = material.evaluate(
            deformation, need_tangent=need_tangent)
        if channel == "isochoric":
            stress_tensor = response.second_piola_iso
            stress = stress_to_voigt(stress_tensor)
            tangent = response.tangent_iso if need_tangent else None
            energy = response.energy_iso
        elif channel == "volumetric":
            stress_tensor = response.second_piola_vol
            stress = stress_to_voigt(stress_tensor)
            tangent = response.tangent_vol if need_tangent else None
            energy = response.energy_vol
        else:
            stress_tensor = response.second_piola
            stress = stress_to_voigt(stress_tensor)
            tangent = response.tangent if need_tangent else None
            energy = response.energy

        B = np.hstack([
            b_green_3d(deformation, gradient) for gradient in gradients])
        force = reference_internal_force(B, stress, weight)
        stiffness = (reference_tangent(B, tangent, gradients, stress_tensor, weight)
                     if need_tangent else None)
        return force, stiffness, response.jacobian, energy

    def assemble(
            self,
            displacement_coefficients: np.ndarray,
            external_force: np.ndarray | None = None,
            need_tangent: bool = True) -> SpatialAssemblyResult:
        """Assemble split internal force, consistent tangent and energy."""
        started = time.perf_counter()
        self._validate_alignment()
        displacement = np.asarray(displacement_coefficients, dtype=float)
        if (displacement.shape != (self.num_nodes, 3)
                or not np.all(np.isfinite(displacement))):
            raise ValueError(
                f"displacement must have finite shape ({self.num_nodes}, 3)")
        force_external = assemble_model_body_force(self.model, self.approximation)
        if external_force is not None:
            additional = np.asarray(external_force, dtype=float).reshape(-1)
            if (additional.shape != (self.num_dofs,)
                    or not np.all(np.isfinite(additional))):
                raise ValueError("external force has an invalid shape")
            force_external += additional

        if self._taichi_backend is not None:
            result = self._taichi_backend.assemble(
                displacement, force_external, need_tangent)
            self._record_assembly_time(started)
            return result

        force_internal = np.zeros(self.num_dofs)
        rows: list[np.ndarray] = []
        columns: list[np.ndarray] = []
        values: list[np.ndarray] = []
        minimum_jacobian = np.inf
        strain_energy = 0.0
        for element, support in enumerate(self.connectivity):
            dofs = self.element_dofs[element]
            element_force = np.zeros(dofs.size)
            element_stiffness = np.zeros((dofs.size, dofs.size)) if need_tangent else None
            for channel in self.channels:
                point_slice = channel.integration.cell_point_slice(element)
                weights = channel.integration.cells[element].weights
                for local_point, point in enumerate(range(point_slice.start, point_slice.stop)):
                    weight = float(weights[local_point])
                    force, stiffness, jacobian, energy = self._channel_response(
                        displacement, support, channel.approximation.gradients[point],
                        weight, self.material, channel.part, need_tangent)
                    element_force += force
                    if need_tangent:
                        element_stiffness += stiffness
                    minimum_jacobian = min(minimum_jacobian, jacobian)
                    strain_energy += weight*energy
            np.add.at(force_internal, dofs, element_force)

            if need_tangent:
                rows.append(np.repeat(dofs, dofs.size))
                columns.append(np.tile(dofs, dofs.size))
                values.append(element_stiffness.reshape(-1))

        tangent: csr_matrix | None = None
        if need_tangent:
            tangent = coo_matrix((
                np.concatenate(values),
                (np.concatenate(rows), np.concatenate(columns))),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        result = SpatialAssemblyResult(
            residual=force_internal-force_external,
            internal_force=force_internal,
            tangent=tangent,
            minimum_jacobian=float(minimum_jacobian),
            strain_energy=float(strain_energy),
        )
        self._record_assembly_time(started)
        return result

    def _record_assembly_time(self, started: float) -> None:
        self.last_assembly_seconds = time.perf_counter()-started
        self.assembly_seconds += self.last_assembly_seconds
        self.assembly_call_count += 1

    def evaluate_fields(
            self, displacement_coefficients: np.ndarray) -> FiniteStrainFields:
        """Recover full-rule Cauchy fields with the center volume response."""
        self._validate_alignment()
        displacement = np.asarray(displacement_coefficients, dtype=float)
        if displacement.shape != (self.num_nodes, 3) or not np.all(np.isfinite(displacement)):
            raise ValueError(
                f"displacement must have shape ({self.num_nodes}, 3)")
        primary = self.channels[0]
        point_count = len(primary.approximation.shape_data)
        jacobian = np.empty(point_count)
        stress = np.zeros((point_count, 3, 3))
        energy = np.zeros(point_count)
        element_jacobian = np.empty(self.element_count)
        element_pressure = np.zeros(self.element_count)
        for element, support in enumerate(self.connectivity):
            target = primary.integration.cell_point_slice(element)
            for index, channel in enumerate(self.channels):
                source = channel.integration.cell_point_slice(element)
                responses = [self.material.evaluate(
                    np.eye(3)+displacement[support].T @ channel.approximation.gradients[q],
                    need_tangent=False)
                    for q in range(source.start, source.stop)]
                suffix = {"total": "", "isochoric": "_iso", "volumetric": "_vol"}[channel.part]
                channel_stress = np.array([getattr(r, "cauchy"+suffix) for r in responses])
                channel_energy = np.array([getattr(r, "energy"+suffix) for r in responses])
                if len(responses) != 1 and not np.array_equal(
                        channel.approximation.evaluation_points[source],
                        primary.approximation.evaluation_points[target]):
                    raise ValueError("field output requires coincident points or a constant cell channel")
                stress[target] += channel_stress
                energy[target] += channel_energy
                if index == 0:
                    jacobian[target] = [r.jacobian for r in responses]
                weights = channel.integration.cells[element].weights
                element_jacobian[element] = np.average([r.jacobian for r in responses], weights=weights)
                element_pressure[element] += np.average(
                    -np.trace(channel_stress, axis1=1, axis2=2)/3, weights=weights)
        pressure = -np.trace(stress, axis1=1, axis2=2)/3.0
        return FiniteStrainFields(jacobian, stress, pressure, energy,
                                 element_jacobian, element_pressure)


class UpdatedLagrangianHex8H8R1Assembler(FiniteStrainGaussAssembler):
    """Compatibility constructor; H8R1 is only an integration configuration."""

    def __init__(
            self, model, full_approximation, material, integration, *,
            assembly_backend="python", assembly_threads=0):
        if full_approximation.topology.element is not HEX8:
            raise ValueError("H8R1 requires HEX8")
        if not isinstance(integration, Hex8SelectiveIntegrationData):
            raise TypeError("integration must be Hex8SelectiveIntegrationData")
        super().__init__(
            model, full_approximation, material,
            integration_config=integration,
            assembly_backend=assembly_backend,
            assembly_threads=assembly_threads)
        self.integration = integration
        self.full_approximation = full_approximation
        self.center_approximation = self.channels[1].approximation


SelectiveHex8Fields = FiniteStrainFields


__all__ = [
    "FiniteStrainGaussAssembler", "FiniteStrainGaussChannel", "FiniteStrainFields",
    "SelectiveHex8Fields", "UpdatedLagrangianHex8H8R1Assembler",
]
