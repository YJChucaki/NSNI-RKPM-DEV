r"""Dimension-independent RKPM assembly for small-strain elasticity.

Mechanical operators
--------------------
With ``u_h = sum_A phi_A d_A``, the engineering strain and Cauchy stress are
``epsilon_h = B d`` and ``sigma_h = D epsilon_h``.  The discrete virtual-work
equation and direct-nodal-integration (DNI) operators are

``delta(d)^T (K d - f_ext) = 0``,
``K = sum_I V_I B_I^T D B_I``,
``f_ext = sum_I V_I N_I^T b_I``.

Here ``V_I`` is the nodal-cell volume, not the RKPM particle weight used to
construct ``phi``.  Taylor stabilization expands the strain operator inside
each nodal cell with normalized first and second moments ``m_I`` and ``M_I``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, kron

from approximation.meshfree.geometry import RkpmApproximationData
from approximation.result import ApproximationEvaluation
from core.model import ComputationalModel
from integration.quadrature import (
    QuadratureData,
    resolve_quadrature,
    validate_quadrature_evaluation,
)
from .result import LinearSystem


@dataclass(frozen=True)
class ElasticAssemblyResult(LinearSystem):
    """Assembled linear system ``K u = f_external``."""


@dataclass(frozen=True)
class PressureProjectionResult:
    """Pressure-projection stabilization and its diagnostic operators."""

    stiffness: csr_matrix
    pressure_operator: csr_matrix
    tau: np.ndarray


class LinearElasticRKPMAssembler:
    """Assemble linear elasticity from typed model and approximation data."""

    def __init__(
            self, model: ComputationalModel,
            approximation: RkpmApproximationData,
            material_matrix: np.ndarray, *,
            stabilization_material: np.ndarray | None = None,
            stabilization_scale: float = 0.0,
            gradient_mode: str = "explicit",
            bulk_modulus: float | None = None,
            pressure_projection_scale: float = 0.0):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, RkpmApproximationData):
            raise TypeError("approximation must be RkpmApproximationData")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        quadrature = resolve_quadrature(model.nodes, model.integration_data)
        validate_quadrature_evaluation(approximation, quadrature)
        if gradient_mode not in ("explicit", "implicit"):
            raise ValueError("gradient_mode must be explicit or implicit")
        if stabilization_scale < 0.0 or pressure_projection_scale < 0.0:
            raise ValueError("stabilization scales must be non-negative")
        if pressure_projection_scale > 0.0 and bulk_modulus is None:
            raise ValueError("bulk_modulus is required for pressure projection")
        if not quadrature.is_nodal:
            if stabilization_scale > 0.0:
                raise ValueError(
                    "Taylor stabilization requires nodal integration; "
                    "background-cell Gauss quadrature must use "
                    "stabilization_scale=0")
            if pressure_projection_scale > 0.0:
                raise ValueError(
                    "pressure projection requires nodal integration")
        self.model = model
        self.quadrature = quadrature
        self.approximation = approximation
        self.material_matrix = np.asarray(material_matrix, dtype=float)
        self.stabilization_material = (
            None if stabilization_material is None
            else np.asarray(stabilization_material, dtype=float))
        self.stabilization_scale = float(stabilization_scale)
        self.gradient_mode = gradient_mode
        self.bulk_modulus = bulk_modulus
        self.pressure_projection_scale = float(pressure_projection_scale)
        size = model.number_of_nodes*model.dimension
        self.pressure_projection_stiffness = coo_matrix((size, size)).tocsr()
        self.pressure_projection_operator = coo_matrix(
            (model.number_of_nodes, size)).tocsr()
        self.pressure_projection_tau = np.zeros(model.number_of_nodes)

    def assemble(self) -> ElasticAssemblyResult:
        """Return stiffness and loads already declared on ``model``."""
        integration = self.quadrature
        explicit_material = (
            self.stabilization_material
            if self.gradient_mode == "explicit" else None)
        asm = assemble_rkpm_elasticity(
            num_nodes=self.model.number_of_nodes,
            dimension=self.model.dimension,
            supports=self.approximation.supports,
            shapes=self.approximation.values,
            gradients=self.approximation.gradients,
            hessians=self.approximation.hessians,
            integration_indices=integration.active,
            integration_volume=integration.weights,
            material_matrix=self.material_matrix,
            body_force=None,
            first_moment=integration.first_moments,
            second_moment=integration.second_moments,
            stabilization_material=explicit_material,
            stabilization_scale=self.stabilization_scale,
        )
        K = asm.stiffness
        if self.gradient_mode == "implicit" and self.stabilization_scale > 0.0:
            if self.stabilization_material is None:
                raise ValueError("implicit stabilization requires a material matrix")
            if self.approximation.implicit_gradients is None:
                raise ValueError("implicit stabilization requires implicit gradients")
            K = K+self.stabilization_scale*assemble_implicit_taylor_stiffness(
                supports=self.approximation.supports,
                gradients=self.approximation.gradients,
                implicit_gradients=self.approximation.implicit_gradients,
                num_nodes=self.model.number_of_nodes,
                dimension=self.model.dimension,
                integration_volume=integration.weights,
                second_moment=integration.second_moments,
                material_matrix=self.stabilization_material,
            )
        if self.pressure_projection_scale > 0.0:
            proj = assemble_pressure_projection_stiffness(
                supports=self.approximation.supports,
                shapes=self.approximation.values,
                gradients=self.approximation.gradients,
                num_nodes=self.model.number_of_nodes,
                dimension=self.model.dimension,
                integration_indices=integration.active,
                integration_volume=integration.weights,
                bulk_modulus=float(self.bulk_modulus),
                stabilization_scale=self.pressure_projection_scale,
            )
            self.pressure_projection_stiffness = proj.stiffness
            self.pressure_projection_operator = proj.pressure_operator
            self.pressure_projection_tau = proj.tau
            K = K+proj.stiffness
        K = (0.5*(K+K.T)).tocsr()
        f_ext = assemble_model_body_force(
            self.model, self.approximation, self.quadrature)
        return ElasticAssemblyResult(K, f_ext)


def _vector_dofs(support: np.ndarray, dimension: int) -> np.ndarray:
    support = np.asarray(support, dtype=int)
    dofs = np.empty(dimension * support.size, dtype=int)
    for component in range(dimension):
        dofs[component::dimension] = dimension * support + component
    return dofs


def strain_displacement_matrices(
        grad_φ_I: np.ndarray,
        hess_φ_I: np.ndarray | None = None,
        dimension: int | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    r"""Build engineering-Voigt ``B`` and spatial derivatives ``B_,a``.

    For a local coefficient vector ``d_I``,
    ``epsilon = sym(grad(u_h)) <-> B d_I`` and
    ``partial_a(epsilon) <-> B_,a d_I``.  Engineering shear strains are used.
    """
    grad_φ_I = np.asarray(grad_φ_I, dtype=float)
    dimension = grad_φ_I.shape[1] if dimension is None else int(dimension)
    n_I = grad_φ_I.shape[0]
    if dimension == 2:
        B = np.zeros((3, 2*n_I))
        B[0, 0::2] = grad_φ_I[:, 0]
        B[1, 1::2] = grad_φ_I[:, 1]
        B[2, 0::2] = grad_φ_I[:, 1]
        B[2, 1::2] = grad_φ_I[:, 0]
        pairs = ((0, 0, 0), (1, 1, 1), (2, 0, 1), (2, 1, 0))
    elif dimension == 3:
        B = np.zeros((6, 3*n_I))
        B[0, 0::3] = grad_φ_I[:, 0]
        B[1, 1::3] = grad_φ_I[:, 1]
        B[2, 2::3] = grad_φ_I[:, 2]
        B[3, 0::3] = grad_φ_I[:, 1]
        B[3, 1::3] = grad_φ_I[:, 0]
        B[4, 1::3] = grad_φ_I[:, 2]
        B[4, 2::3] = grad_φ_I[:, 1]
        B[5, 0::3] = grad_φ_I[:, 2]
        B[5, 2::3] = grad_φ_I[:, 0]
        pairs = (
            (0, 0, 0), (1, 1, 1), (2, 2, 2),
            (3, 0, 1), (3, 1, 0),
            (4, 1, 2), (4, 2, 1),
            (5, 0, 2), (5, 2, 0),
        )
    else:
        raise ValueError("dimension must be 2 or 3")
    if hess_φ_I is None:
        return B, None
    hess_φ_I = np.asarray(hess_φ_I, dtype=float)
    grad_B = np.zeros((dimension, B.shape[0], dimension*n_I))
    for direction in range(dimension):
        for row, component, derivative in pairs:
            grad_B[direction, row, component::dimension] = (
                hess_φ_I[:, derivative, direction])
    return B, grad_B


def assemble_vector_load(
        num_nodes: int,
        dimension: int,
        supports: Sequence[np.ndarray],
        shapes: Sequence[np.ndarray],
        weights: np.ndarray,
        values: np.ndarray,
        integration_indices: np.ndarray | None = None) -> np.ndarray:
    """Assemble ``f = sum_q w_q N_q^T b_q`` for vector-valued loads."""
    w_I = np.asarray(weights, dtype=float)
    b = np.asarray(values, dtype=float)
    indices = (np.arange(len(supports), dtype=int) if integration_indices is None
               else np.asarray(integration_indices, dtype=int))
    f_ext = np.zeros(int(num_nodes) * int(dimension))
    for ip in indices:
        support = np.asarray(supports[ip], dtype=int)
        φ_I = np.asarray(shapes[ip], dtype=float)
        for component in range(dimension):
            f_ext[dimension * support + component] += (
                w_I[ip] * φ_I * b[ip, component])
    return f_ext


def assemble_direct_vector_load(
        num_nodes: int,
        dimension: int,
        weights: np.ndarray,
        values: np.ndarray,
        node_indices: np.ndarray | None = None) -> np.ndarray:
    r"""Assemble ``f_I = w_I b_I`` directly on selected nodal DOFs.

    Unlike :func:`assemble_vector_load`, this routine does not reconstruct the
    load with meshfree shape functions.  It is therefore the force analogue of
    directly prescribing nodal displacement coefficients: each selected node
    receives its own weighted load even when the approximation is
    non-interpolatory.
    """
    num_nodes = int(num_nodes)
    dimension = int(dimension)
    if num_nodes < 0 or dimension <= 0:
        raise ValueError("num_nodes must be non-negative and dimension positive")
    weights = np.asarray(weights, dtype=float)
    values = np.asarray(values, dtype=float)
    if weights.shape != (num_nodes,):
        raise ValueError("weights must have shape (num_nodes,)")
    if values.shape != (num_nodes, dimension):
        raise ValueError("values must have shape (num_nodes, dimension)")
    indices = (np.arange(num_nodes, dtype=int) if node_indices is None
               else np.asarray(node_indices, dtype=int))
    if indices.ndim != 1:
        raise ValueError("node_indices must be one-dimensional")
    if np.any(indices < 0) or np.any(indices >= num_nodes):
        raise IndexError("node_indices contains an out-of-range node")
    force = np.zeros((num_nodes, dimension))
    np.add.at(force, indices, weights[indices, None]*values[indices])
    return force.ravel()


def _interpolate_nodal_field(
        nodal_values: np.ndarray,
        approximation: ApproximationEvaluation,
        quadrature: QuadratureData) -> np.ndarray:
    """Sample a nodal density at every integration point with supplied shapes."""
    nodal_values = np.asarray(nodal_values, dtype=float)
    values = np.zeros((quadrature.point_count, nodal_values.shape[1]))
    for ip in quadrature.active:
        support = np.asarray(approximation.shape_data.supports[ip], dtype=int)
        φ_I = np.asarray(approximation.shape_data.values[ip], dtype=float)
        values[ip] = φ_I @ nodal_values[support]
    return values


def assemble_model_body_force(
        model: ComputationalModel,
        approximation: ApproximationEvaluation,
        quadrature: QuadratureData | None = None) -> np.ndarray:
    r"""Integrate all model body forces as ``f_A=sum_q w_q phi_A(x_q)b(x_q)``.

    For nodal integration the density is read directly from the integration
    nodes, preserving the historical ``f_A=sum_I V_I phi_A(X_I)b_I``.  For
    background-cell quadrature the nodal density is first sampled at the
    integration points with the supplied shape functions, so a constant body force
    is reproduced exactly by the partition of unity.
    """
    if not isinstance(model, ComputationalModel):
        raise TypeError("model must be a ComputationalModel")
    if model.integration_data is None:
        raise ValueError("model.integration_data is required for assembly")
    if quadrature is None:
        quadrature = resolve_quadrature(model.nodes, model.integration_data)
    validate_quadrature_evaluation(approximation, quadrature)
    b = np.zeros((model.number_of_nodes, model.dimension))
    for load in model.loads:
        if load.node_set is None:
            indices = np.arange(model.number_of_nodes)
        else:
            indices = model.node_sets[load.node_set]
        b[indices] += load.values_for(indices.size, model.dimension)
    if not model.loads:
        return np.zeros(model.number_of_nodes*model.dimension)
    if quadrature.is_nodal:
        values = b
    else:
        values = _interpolate_nodal_field(b, approximation, quadrature)
    return assemble_vector_load(
        model.number_of_nodes,
        model.dimension,
        approximation.shape_data.supports,
        approximation.shape_data.values,
        quadrature.weights,
        values,
        quadrature.active,
    )


def assemble_elasticity(
        *,
        num_nodes: int,
        dimension: int,
        supports: Sequence[np.ndarray],
        shapes: Sequence[np.ndarray],
        gradients: Sequence[np.ndarray],
        hessians: Sequence[np.ndarray],
        integration_indices: np.ndarray,
        integration_volume: np.ndarray,
        material_matrix: np.ndarray,
        body_force: np.ndarray | None = None,
        first_moment: np.ndarray | None = None,
        second_moment: np.ndarray | None = None,
        stabilization_material: np.ndarray | None = None,
        stabilization_scale: float = 0.0) -> ElasticAssemblyResult:
    r"""Assemble elasticity from evaluated shapes and physical integration weights.

    Gauss rules use the base operator; nodal schemes may add Taylor stabilization.

    The cell operator is ``K_I^0 = V_I B_I^T D B_I``.  With
    ``B(X_I+r) ~= B_I + r_a B_I,a``, its stabilized contribution is

    ``K_I^stab = gamma V_I [m_a(B_,a^T Ds B + B^T Ds B_,a)``
    ``                         + M_ab B_,a^T Ds B_,b]``.

    Repeated spatial indices are summed.  ``m`` and ``M`` are normalized cell
    moments, so the common factor ``V_I`` remains outside the brackets.
    """
    dimension = int(dimension)
    size = int(num_nodes) * dimension
    D = np.asarray(material_matrix, dtype=float)
    D_stab = (None if stabilization_material is None
              else np.asarray(stabilization_material, dtype=float))
    indices = np.asarray(integration_indices, dtype=int)
    V = np.asarray(integration_volume, dtype=float)
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for ip in indices:
        support = np.asarray(supports[ip], dtype=int)
        B, grad_B = strain_displacement_matrices(
            gradients[ip], hessians[ip], dimension)
        V_I = V[ip]
        # K_I^0 = V_I B_I^T D B_I: material virtual-work operator.
        K_I = V_I*(B.T @ D @ B)
        if D_stab is not None and stabilization_scale > 0.0:
            if first_moment is None or second_moment is None:
                raise ValueError("Taylor stabilization requires cell moments")
            # First Taylor derivative is weighted by m_a; the product of two
            # strain-operator derivatives is weighted by M_ab.
            K_stab = np.zeros_like(K_I)
            for a in range(dimension):
                K_stab += first_moment[ip, a] * (
                    grad_B[a].T @ D_stab @ B
                    + B.T @ D_stab @ grad_B[a])
                for b in range(dimension):
                    K_stab += second_moment[ip, a, b] * (
                        grad_B[a].T @ D_stab @ grad_B[b])
            K_I += stabilization_scale*V_I*K_stab
        dof_I = _vector_dofs(support, dimension)
        rows.extend(np.repeat(dof_I, dof_I.size))
        columns.extend(np.tile(dof_I, dof_I.size))
        values.extend(K_I.ravel())
    K = coo_matrix(
        (values, (rows, columns)), shape=(size, size)).tocsr()
    K = (0.5*(K+K.T)).tocsr()
    if body_force is None:
        f_ext = np.zeros(size)
    else:
        f_ext = assemble_vector_load(
            num_nodes, dimension, supports, shapes, V, body_force, indices)
    return ElasticAssemblyResult(K, f_ext)


def _global_strain_operator(supports, gradients, num_nodes, dimension):
    """Assemble the global kinematic map ``epsilon = B_global d``."""
    rows, columns, values = [], [], []
    strain_size = 3 if dimension == 2 else 6
    for point, support in enumerate(supports):
        B, _ = strain_displacement_matrices(gradients[point], dimension=dimension)
        dofs = _vector_dofs(support, dimension)
        row_ids = np.arange(strain_size) + strain_size * point
        rows.extend(np.repeat(row_ids, dofs.size))
        columns.extend(np.tile(dofs, strain_size))
        values.extend(B.ravel())
    return coo_matrix(
        (values, (rows, columns)),
        shape=(strain_size * len(supports), dimension * num_nodes)).tocsr()


def assemble_implicit_taylor_stiffness(
        *, supports, gradients, implicit_gradients, num_nodes, dimension,
        integration_volume, second_moment, material_matrix) -> csr_matrix:
    r"""Assemble two-stage implicit-gradient NSNI Taylor stiffness.

    For direction ``a``, ``G_a`` reconstructs nodal derivatives and
    ``dB_a = B_global (G_a kron I_dim)``.  The implemented diagonal-moment
    operator is ``K_stab=sum_a dB_a^T diag(V_I M_I,aa) Ds dB_a``.
    """
    B_op = _global_strain_operator(
        supports, gradients, num_nodes, dimension)
    I_dim = eye(dimension, format="csr")
    strain_size = material_matrix.shape[0]
    K = coo_matrix((dimension * num_nodes, dimension * num_nodes)).tocsr()
    for direction in range(dimension):
        rows, columns, values = [], [], []
        for point, support in enumerate(supports):
            rows.extend(np.full(len(support), point, dtype=int))
            columns.extend(support)
            values.extend(implicit_gradients[point][:, direction])
        G_a = coo_matrix(
            (values, (rows, columns)), shape=(num_nodes, num_nodes)).tocsr()
        G_vec = kron(G_a, I_dim, format="csr")
        dB = B_op @ G_vec
        w_I = integration_volume * second_moment[:, direction, direction]
        D_w = kron(diags(w_I), coo_matrix(material_matrix), format="csr")
        K = K + dB.T @ D_w @ dB
    if K.shape != (dimension * num_nodes, dimension * num_nodes):
        raise RuntimeError(f"invalid implicit stiffness with strain size {strain_size}")
    return K.tocsr()


def assemble_pressure_projection_stiffness(
        *, supports, shapes, gradients, num_nodes, dimension,
        integration_indices, integration_volume, bulk_modulus,
        stabilization_scale) -> PressureProjectionResult:
    r"""Assemble pressure-projection stabilization.

    ``epsilon_v=D d`` is the volumetric strain, ``P`` reconstructs its nodal
    projection, and ``p'=G d`` with ``G=kappa(I-P)D``.  The energy
    ``1/2 sum_I tau_I V_I (p'_I)^2`` gives
    ``K_p=G^T diag(tau_I V_I)G``.
    """
    if bulk_modulus <= 0.0 or not np.isfinite(bulk_modulus):
        raise ValueError("bulk_modulus must be positive and finite")
    shape_rows, shape_columns, shape_values = [], [], []
    div_rows, div_columns, div_values = [], [], []
    for ip, support in enumerate(supports):
        support = np.asarray(support, dtype=int)
        shape_rows.extend(np.full(support.size, ip, dtype=int))
        shape_columns.extend(support)
        shape_values.extend(shapes[ip])
        grad_φ_I = gradients[ip]
        for component in range(dimension):
            div_rows.extend(np.full(support.size, ip, dtype=int))
            div_columns.extend(dimension * support + component)
            div_values.extend(grad_φ_I[:, component])
    P = coo_matrix(
        (shape_values, (shape_rows, shape_columns)),
        shape=(num_nodes, num_nodes)).tocsr()
    D = coo_matrix(
        (div_values, (div_rows, div_columns)),
        shape=(num_nodes, dimension * num_nodes)).tocsr()
    # G d = kappa (I-P) div(u_h): unresolved pressure content.
    G = bulk_modulus * (eye(num_nodes, format="csr") - P) @ D
    h2 = np.zeros(num_nodes)
    indices = np.asarray(integration_indices, dtype=int)
    h2[indices] = integration_volume[indices]
    τ = stabilization_scale * h2 / bulk_modulus
    # Hessian of Pi_stab = 1/2 (Gd)^T diag(tau_I V_I) (Gd).
    K = G.T @ diags(τ * integration_volume) @ G
    return PressureProjectionResult(K.tocsr(), G.tocsr(), τ)

# Historical name retained for meshfree callers.
assemble_rkpm_elasticity = assemble_elasticity
