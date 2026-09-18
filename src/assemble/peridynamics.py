"""Weak-form assembly for typed correspondence-peridynamic operators."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix

from approximation.peridynamics import PeridynamicGradientData
from core.model import ComputationalModel
from integration.quadrature import resolve_quadrature
from .elasticity import (
    assemble_direct_vector_load,
    assemble_rkpm_elasticity,
)
from .result import LinearSystem


class LinearElasticPDAssembler:
    r"""Assemble a linear-elastic weak-form correspondence-PD system.

    At each particle ``K``, the nonlocal strain is ``epsilon_K = B_K d``.
    Discrete virtual work gives

    ``K = sum_K V_K B_K^T D B_K`` and ``f_K = V_K b_K``.

    The direct nodal body-force rule is intentional: CPD-GL supplies a vector
    gradient operator but no scalar interpolation shape for consistent load
    reconstruction.
    """

    def __init__(
            self,
            model: ComputationalModel,
            approximation: PeridynamicGradientData,
            material_matrix: np.ndarray,
            *,
            stabilization_material: np.ndarray | None = None,
            stabilization_scale: float = 0.0):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, PeridynamicGradientData):
            raise TypeError("approximation must be PeridynamicGradientData")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        if not resolve_quadrature(model.nodes, model.integration_data).is_nodal:
            raise ValueError(
                "peridynamic assemblers require nodal integration data; "
                "background-cell Gauss quadrature is not supported")
        if model.dimension not in (2, 3):
            raise ValueError("CPD-GL elasticity requires a 2-D or 3-D model")
        if len(approximation.supports) != model.number_of_nodes:
            raise ValueError("approximation must have one evaluation per model node")
        if (approximation.evaluation_points.shape != model.nodes.shape
                or not np.allclose(
                    approximation.evaluation_points, model.nodes,
                    rtol=1.0e-12, atol=1.0e-14)):
            raise ValueError("CPD-GL approximation must be evaluated at model nodes")
        material = np.asarray(material_matrix, dtype=float)
        strain_size = 3 if model.dimension == 2 else 6
        if material.shape != (strain_size, strain_size):
            raise ValueError("material_matrix has an invalid Voigt shape")
        if not np.all(np.isfinite(material)):
            raise ValueError("material_matrix must be finite")
        if not np.isfinite(stabilization_scale) or stabilization_scale < 0.0:
            raise ValueError("stabilization_scale must be non-negative and finite")
        stabilization = (
            None if stabilization_material is None
            else np.asarray(stabilization_material, dtype=float))
        if stabilization is not None:
            if stabilization.shape != material.shape or not np.all(np.isfinite(stabilization)):
                raise ValueError("stabilization_material has an invalid Voigt shape")
        if stabilization_scale > 0.0 and stabilization is None:
            raise ValueError(
                "positive stabilization_scale requires stabilization_material")
        self.model = model
        self.approximation = approximation
        self.material_matrix = material.copy()
        self.stabilization_material = (
            None if stabilization is None else stabilization.copy())
        self.stabilization_scale = float(stabilization_scale)

    def assemble(self) -> LinearSystem:
        """Return the symmetric CPD-GL stiffness and lumped body load."""
        integration = self.model.integration_data
        assert integration is not None
        result = assemble_rkpm_elasticity(
            num_nodes=self.model.number_of_nodes,
            dimension=self.model.dimension,
            supports=self.approximation.supports,
            shapes=self.approximation.values,
            gradients=self.approximation.gradients,
            hessians=self.approximation.hessians,
            integration_indices=integration.indices,
            integration_volume=integration.volumes,
            material_matrix=self.material_matrix,
            first_moment=integration.first_moments,
            second_moment=integration.second_moments,
            stabilization_material=self.stabilization_material,
            stabilization_scale=self.stabilization_scale,
        )
        body_force = np.zeros((self.model.number_of_nodes, self.model.dimension))
        for load in self.model.loads:
            indices = (
                np.arange(self.model.number_of_nodes)
                if load.node_set is None
                else self.model.node_sets[load.node_set])
            body_force[indices] += load.values_for(indices.size, self.model.dimension)
        external_force = assemble_direct_vector_load(
            self.model.number_of_nodes,
            self.model.dimension,
            integration.volumes,
            body_force,
            integration.indices,
        )
        return LinearSystem(result.stiffness, external_force)


class CPDGLAssembler(LinearElasticPDAssembler):
    """Unstabilized Galerkin correspondence-PD assembler."""


class PDAssembler(LinearElasticPDAssembler):
    """Volume-integrated linear correspondence-PD equilibrium assembler.

    For the linear model, multiplying the historical strong-form balance at
    each particle by its volume produces this same weak sparse system.  The
    integrated form is better conditioned and works directly with the common
    linear solver.
    """


class NSCPDAssembler(LinearElasticPDAssembler):
    """NSNI correspondence-PD assembler using the full material tangent."""

    def __init__(
            self,
            model: ComputationalModel,
            approximation: PeridynamicGradientData,
            material_matrix: np.ndarray,
            *,
            stabilization_scale: float = 1.0):
        super().__init__(
            model,
            approximation,
            material_matrix,
            stabilization_material=material_matrix,
            stabilization_scale=stabilization_scale,
        )


class NSCPDDEVAssembler(LinearElasticPDAssembler):
    """NSNI correspondence-PD assembler with a deviatoric tangent channel."""

    def __init__(
            self,
            model: ComputationalModel,
            approximation: PeridynamicGradientData,
            material_matrix: np.ndarray,
            *,
            deviatoric_material_matrix: np.ndarray,
            stabilization_scale: float = 1.0):
        super().__init__(
            model,
            approximation,
            material_matrix,
            stabilization_material=deviatoric_material_matrix,
            stabilization_scale=stabilization_scale,
        )


class BondAssociatedPDAssembler:
    r"""Assemble the linear bond-associated correspondence-PD tangent.

    Each bond uses a corrected bond gradient

    ``H_KI = Hbar_KI + (u_I-u_K-Hbar_KI xi_KI) otimes xi_KI/|xi_KI|^2``.

    ``BAPD`` takes ``Hbar_KI`` from the center Taylor expansion, while
    ``BAPDSYM`` uses the average of the two endpoint gradients.  Bond forces
    are assembled in equal-and-opposite volume-weighted pairs.  The local
    tangent is formed on the one-/two-ring support of each center, avoiding a
    global finite-difference Jacobian.
    """

    operator = "BAPD"

    def __init__(
            self,
            model: ComputationalModel,
            approximation: PeridynamicGradientData,
            material_matrix: np.ndarray):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, PeridynamicGradientData):
            raise TypeError("approximation must be PeridynamicGradientData")
        if model.dimension != 2:
            raise ValueError("bond-associated PD currently supports two dimensions")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        if not resolve_quadrature(model.nodes, model.integration_data).is_nodal:
            raise ValueError(
                "peridynamic assemblers require nodal integration data; "
                "background-cell Gauss quadrature is not supported")
        if approximation.operator != self.operator:
            raise ValueError(
                f"{type(self).__name__} requires {self.operator} approximation data")
        material = np.asarray(material_matrix, dtype=float)
        if material.shape != (3, 3) or not np.all(np.isfinite(material)):
            raise ValueError("material_matrix must be a finite 3-by-3 matrix")
        self.model = model
        self.approximation = approximation
        self.material_matrix = material.copy()

    def _particle_volumes(self) -> np.ndarray:
        if self.model.nodal_weights is not None:
            return self.model.nodal_weights
        integration = self.model.integration_data
        assert integration is not None
        return integration.volumes

    def _model_body_force(self, weights: np.ndarray) -> np.ndarray:
        body_force = np.zeros((self.model.number_of_nodes, 2))
        for load in self.model.loads:
            indices = (
                np.arange(self.model.number_of_nodes)
                if load.node_set is None
                else self.model.node_sets[load.node_set])
            body_force[indices] += load.values_for(indices.size, 2)
        integration = self.model.integration_data
        assert integration is not None
        return assemble_direct_vector_load(
            self.model.number_of_nodes,
            2,
            weights,
            body_force,
            integration.indices,
        )

    def _center_tangent(
            self,
            center: int,
            particle_volumes: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray]:
        data = self.approximation
        neighbors = data.bonds.neighbors[center]
        local_set = set(map(int, data.supports[center]))
        if self.operator == "BAPDSYM":
            for neighbor in neighbors:
                local_set.update(map(int, data.supports[int(neighbor)]))
        local_nodes = np.asarray(sorted(local_set), dtype=int)
        local_position = {
            int(node): position for position, node in enumerate(local_nodes)}
        local_size = local_nodes.size
        column_count = 2*local_size
        basis_displacement = np.zeros((column_count, local_size, 2))
        for node_position in range(local_size):
            for component in range(2):
                basis_displacement[2*node_position+component, node_position, component] = 1.0

        gradient_cache: dict[int, np.ndarray] = {}

        def displacement_gradient(node: int) -> np.ndarray:
            if node not in gradient_cache:
                positions = np.asarray([
                    local_position[int(item)] for item in data.supports[node]
                ])
                gradient_cache[node] = np.einsum(
                    "qsa,sb->qab",
                    basis_displacement[:, positions],
                    data.gradients[node],
                )
            return gradient_cache[node]

        center_gradient = displacement_gradient(center)
        center_hessian = None
        center_third = None
        if self.operator == "BAPD" and data.order > 1:
            center_hessian = np.einsum(
                "qsa,sbc->qabc",
                basis_displacement[:, [
                    local_position[int(item)] for item in data.supports[center]
                ]],
                data.hessians[center],
            )
        if self.operator == "BAPD" and data.order > 2:
            assert data.third_derivatives is not None
            center_third = np.einsum(
                "qsa,sbcd->qabcd",
                basis_displacement[:, [
                    local_position[int(item)] for item in data.supports[center]
                ]],
                data.third_derivatives[center],
            )

        relative = data.bonds.relative_positions[center]
        lengths = data.bonds.lengths[center]
        alpha = data.bonds.normalized_influences[center]
        neighbor_volumes = data.bonds.neighbor_volumes[center]
        phi = data.gradients[center][1:]/neighbor_volumes[:, None]
        stress = np.zeros((column_count, neighbors.size, 2, 2))
        identity = np.eye(2)
        projectors = np.zeros((neighbors.size, 2, 2))
        center_position = local_position[center]
        for bond, neighbor in enumerate(neighbors):
            neighbor = int(neighbor)
            vector = relative[bond]
            inverse_length_squared = 1.0/lengths[bond]**2
            if self.operator == "BAPDSYM":
                expansion_gradient = 0.5*(
                    center_gradient+displacement_gradient(neighbor))
            else:
                expansion_gradient = center_gradient
            difference = (
                basis_displacement[:, local_position[neighbor]]
                - basis_displacement[:, center_position])
            nonuniform = difference-np.einsum(
                "qab,b->qa", expansion_gradient, vector)
            if center_hessian is not None:
                nonuniform -= 0.5*np.einsum(
                    "qabc,b,c->qa", center_hessian, vector, vector)
            if center_third is not None:
                nonuniform -= (1.0/6.0)*np.einsum(
                    "qabcd,b,c,d->qa", center_third,
                    vector, vector, vector)
            bond_gradient = expansion_gradient+np.einsum(
                "qa,b->qab", nonuniform, vector)*inverse_length_squared
            strain = np.column_stack((
                bond_gradient[:, 0, 0],
                bond_gradient[:, 1, 1],
                bond_gradient[:, 0, 1]+bond_gradient[:, 1, 0],
            ))
            stress_voigt = strain @ self.material_matrix.T
            stress[:, bond, 0, 0] = stress_voigt[:, 0]
            stress[:, bond, 1, 1] = stress_voigt[:, 1]
            stress[:, bond, 0, 1] = stress_voigt[:, 2]
            stress[:, bond, 1, 0] = stress_voigt[:, 2]
            projectors[bond] = identity-np.outer(vector, vector)*inverse_length_squared

        correction = np.einsum(
            "i,qiab,ibc,i->qac",
            alpha, stress, projectors, neighbor_volumes)
        force_state = np.zeros((column_count, neighbors.size, 2))
        for bond, neighbor in enumerate(neighbors):
            vector = relative[bond]
            force_state[:, bond] = (
                alpha[bond]*np.einsum(
                    "qab,b->qa", stress[:, bond], vector)/lengths[bond]**2
                + np.einsum("qab,b->qa", correction, phi[bond]))

        force_density = np.zeros((column_count, local_size, 2))
        force_density[:, center_position] += np.einsum(
            "qia,i->qa", force_state, neighbor_volumes)
        center_volume = particle_volumes[center]
        for bond, neighbor in enumerate(neighbors):
            force_density[:, local_position[int(neighbor)]] -= (
                force_state[:, bond]*center_volume)
        # Legacy force is the negative internal-force density.  Multiplication
        # by the row particle volume yields the balanced nodal weak form.
        internal_force = -force_density*particle_volumes[local_nodes][None, :, None]
        local_matrix = internal_force.transpose(1, 2, 0).reshape(
            column_count, column_count)
        return local_nodes, local_matrix

    def assemble(self) -> LinearSystem:
        """Build the sparse analytic tangent and direct particle body load."""
        particle_volumes = self._particle_volumes()
        rows: list[int] = []
        columns: list[int] = []
        entries: list[float] = []
        for center in range(self.model.number_of_nodes):
            local_nodes, local_matrix = self._center_tangent(
                center, particle_volumes)
            dofs = np.empty(2*local_nodes.size, dtype=int)
            dofs[0::2] = 2*local_nodes
            dofs[1::2] = 2*local_nodes+1
            rows.extend(np.repeat(dofs, dofs.size))
            columns.extend(np.tile(dofs, dofs.size))
            entries.extend(local_matrix.ravel())
        size = 2*self.model.number_of_nodes
        stiffness = coo_matrix(
            (entries, (rows, columns)), shape=(size, size)).tocsr()
        stiffness.eliminate_zeros()
        return LinearSystem(
            stiffness,
            self._model_body_force(particle_volumes),
        )


class BAPDAssembler(BondAssociatedPDAssembler):
    """Assembler for center-expanded bond-associated PD."""


class BAPDSYMAssembler(BondAssociatedPDAssembler):
    """Assembler for endpoint-symmetric bond-associated PD."""

    operator = "BAPDSYM"


__all__ = [
    "BAPDAssembler",
    "BAPDSYMAssembler",
    "BondAssociatedPDAssembler",
    "CPDGLAssembler",
    "LinearElasticPDAssembler",
    "NSCPDAssembler",
    "NSCPDDEVAssembler",
    "PDAssembler",
]
