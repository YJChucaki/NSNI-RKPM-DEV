r"""RKPM assembly operators for scalar Poisson problems.

For ``-laplacian(u)=f`` with ``u_h=sum_A phi_A d_A``, the weak form is
``integral grad(v_h).grad(u_h)dOmega = integral v_h f dOmega``.  Thus
``K_AB=integral grad(phi_A).grad(phi_B)dOmega`` and
``f_A=integral phi_A f dOmega``.  The routines below use nodal-cell quadrature,
Taylor-corrected nodal integration, or background Gauss cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix, csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from core.model import ComputationalModel
from integration.background_cells import BackgroundCell
from integration.quadrature import (
    resolve_quadrature,
    validate_quadrature_evaluation,
)
from .result import LinearSystem


@dataclass(frozen=True)
class PoissonAssemblyResult:
    base_stiffness: csr_matrix
    first_order_taylor_stiffness: csr_matrix
    second_order_taylor_stiffness: csr_matrix
    complete_second_order_taylor_stiffness: csr_matrix
    nodal_force: np.ndarray

    @property
    def stabilization_stiffness(self) -> csr_matrix:
        return self.first_order_taylor_stiffness + self.second_order_taylor_stiffness

    def linear_system(
            self, stiffness: str = "base",
            external_force: np.ndarray | None = None) -> LinearSystem:
        """Select one assembled Poisson operator for an independent solve."""
        operators = {
            "base": self.base_stiffness,
            "first-order": (
                self.base_stiffness+self.first_order_taylor_stiffness),
            "stabilized": self.base_stiffness+self.stabilization_stiffness,
            "complete-second-order": (
                self.base_stiffness
                + self.first_order_taylor_stiffness
                + self.complete_second_order_taylor_stiffness),
        }
        if stiffness not in operators:
            raise ValueError(f"unknown Poisson stiffness selection: {stiffness}")
        f_ext = self.nodal_force if external_force is None else external_force
        return LinearSystem(operators[stiffness], f_ext)


class PoissonRKPMAssembler:
    """Assemble scalar RKPM operators from typed model/approximation data."""

    def __init__(
            self, model: ComputationalModel,
            approximation: RkpmApproximationData):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, RkpmApproximationData):
            raise TypeError("approximation must be RkpmApproximationData")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        quadrature = resolve_quadrature(model.nodes, model.integration_data)
        validate_quadrature_evaluation(approximation, quadrature)
        if quadrature.is_nodal and approximation.third_derivatives is None:
            raise ValueError(
                "Poisson Taylor assembly requires approximation third derivatives")
        self.model = model
        self.approximation = approximation
        self.quadrature = quadrature

    def assemble(
            self, source_values: np.ndarray, *, source_location: str = "auto",
            ) -> PoissonAssemblyResult:
        """Assemble the nodal operators for sampled scalar source values.

        Nodal integration returns the DNI/Taylor operator family.  Background
        Gauss cells return the base stiffness in ``base_stiffness`` and zero
        Taylor matrices, because the cell-moment channel is nodal-only.
        """
        source_values = np.asarray(source_values, dtype=float)
        if source_location not in ("auto", "nodes", "integration-points"):
            raise ValueError(
                "source_location must be auto, nodes, or integration-points")
        integration = self.quadrature
        if integration.is_nodal:
            if source_values.shape != (self.model.number_of_nodes,):
                raise ValueError("source_values must have one value per model node")
            third = self.approximation.third_derivatives
            assert third is not None
            return assemble_rkpm_poisson(
                supports=self.approximation.supports,
                shapes=self.approximation.values,
                gradients=self.approximation.gradients,
                hessians=self.approximation.hessians,
                third_derivatives=third,
                integration_volume=integration.weights,
                first_moment=integration.first_moments,
                second_moment=integration.second_moments,
                source_values=source_values,
                num_nodes=self.model.number_of_nodes,
                integration_indices=integration.active,
            )
        node_shape = (self.model.number_of_nodes,)
        point_shape = (integration.point_count,)
        if (source_location == "auto" and node_shape == point_shape
                and source_values.shape == node_shape):
            raise ValueError(
                "source_values are ambiguous because the node and integration-"
                "point counts are equal; set source_location explicitly")
        if source_location == "nodes" or (
                source_location == "auto" and source_values.shape == node_shape):
            if source_values.shape != node_shape:
                raise ValueError("nodal source_values must have one value per node")
            source_values = _interpolate_nodal_scalar(
                source_values, self.approximation, integration)
        if source_values.shape != point_shape:
            raise ValueError(
                "source_values must have one value per model node or per "
                "integration point")
        base, f_ext = assemble_rkpm_poisson_base(
            supports=self.approximation.supports,
            shapes=self.approximation.values,
            gradients=self.approximation.gradients,
            integration_volume=integration.weights,
            source_values=source_values,
            num_nodes=self.model.number_of_nodes,
            integration_indices=integration.active,
        )
        zero = coo_matrix((self.model.number_of_nodes,)*2).tocsr()
        return PoissonAssemblyResult(base, zero, zero, zero, f_ext)


def _symmetric_sparse(values, rows, columns, size):
    K = coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()
    return (0.5 * (K + K.T)).tocsr()


def _interpolate_nodal_scalar(
        nodal_values: np.ndarray,
        approximation: RkpmApproximationData,
        quadrature) -> np.ndarray:
    """Sample a nodal scalar field at every integration point."""
    nodal_values = np.asarray(nodal_values, dtype=float)
    values = np.zeros(quadrature.point_count)
    for ip in quadrature.active:
        support = np.asarray(approximation.supports[ip], dtype=int)
        φ_I = np.asarray(approximation.values[ip], dtype=float)
        values[ip] = float(φ_I @ nodal_values[support])
    return values


def assemble_rkpm_poisson_base(
        *, supports: Sequence[np.ndarray], shapes: Sequence[np.ndarray],
        gradients: Sequence[np.ndarray], integration_volume: np.ndarray,
        source_values: np.ndarray, num_nodes: int,
        integration_indices: np.ndarray | None = None,
        ) -> tuple[csr_matrix, np.ndarray]:
    r"""Assemble the direct (under-integrated) Poisson operator.

    ``K0_AB = sum_q w_q grad(phi_A).grad(phi_B)`` and
    ``f_A = sum_q w_q phi_A(x_q) f(x_q)``.  This is the Gauss/background-cell
    counterpart of :func:`assemble_rkpm_poisson` without the cell-moment
    Taylor channel.
    """
    rows, columns = [], []
    base_values = []
    f_ext = np.zeros(num_nodes)
    indices = (np.arange(len(supports), dtype=int)
               if integration_indices is None
               else np.asarray(integration_indices, dtype=int))
    for ip in indices:
        V_I = integration_volume[ip]
        support = np.asarray(supports[ip], dtype=int)
        φ_I = np.asarray(shapes[ip], dtype=float)
        grad_φ_I = np.asarray(gradients[ip], dtype=float)
        K_0 = V_I * (grad_φ_I @ grad_φ_I.T)
        rows.extend(np.repeat(support, support.size))
        columns.extend(np.tile(support, support.size))
        base_values.extend(K_0.ravel())
        f_ext[support] += V_I * φ_I * source_values[ip]
    return _symmetric_sparse(base_values, rows, columns, num_nodes), f_ext


def assemble_rkpm_poisson(
        *, supports: Sequence[np.ndarray], shapes: Sequence[np.ndarray],
        gradients: Sequence[np.ndarray], hessians: Sequence[np.ndarray],
        third_derivatives: Sequence[np.ndarray], integration_volume: np.ndarray,
        first_moment: np.ndarray, second_moment: np.ndarray,
        source_values: np.ndarray, num_nodes: int,
        integration_indices: np.ndarray | None = None) -> PoissonAssemblyResult:
    r"""Assemble DNI and Taylor-expanded Poisson operators and nodal load.

    At cell ``I``, let ``g_A=grad(phi_A)``, ``g_A,a=partial_a g_A`` and
    ``g_A,ab=partial_ab g_A``.  The returned operators are

    ``K0_AB = V_I g_A.g_B``,
    ``K1_AB = V_I m_a (g_A,a.g_B + g_A.g_B,a)``,
    ``K2_AB = V_I M_ab g_A,a.g_B,b``.

    ``K2c`` is the complete term ``(V_I/2)M_ab partial_ab(g_A.g_B)``;
    ``f_A=sum_I V_I phi_A(X_I)f(X_I)``.
    """
    rows, columns = [], []
    base_values, first_values, second_values, complete_values = [], [], [], []
    f_ext = np.zeros(num_nodes)
    indices = (np.arange(len(supports), dtype=int)
               if integration_indices is None
               else np.asarray(integration_indices, dtype=int))
    for ip in indices:
        V_I = integration_volume[ip]
        support = np.asarray(supports[ip], dtype=int)
        φ_I = np.asarray(shapes[ip], dtype=float)
        grad_φ_I = np.asarray(gradients[ip], dtype=float)
        hess_φ_I = np.asarray(hessians[ip], dtype=float)
        d3_φ_I = np.asarray(third_derivatives[ip], dtype=float)
        # K0_AB = V_I grad(phi_A) . grad(phi_B).
        K_0 = V_I * (grad_φ_I @ grad_φ_I.T)
        K_1 = np.zeros_like(K_0)
        K_2 = np.zeros_like(K_0)
        K_2c = np.zeros_like(K_0)
        dim = grad_φ_I.shape[1]
        for a in range(dim):
            d_a = hess_φ_I[:, :, a]
            # m_a partial_a[g_A.g_B].
            K_1 += first_moment[ip, a] * (
                d_a @ grad_φ_I.T + grad_φ_I @ d_a.T)
            for b in range(dim):
                d_b = hess_φ_I[:, :, b]
                # M_ab g_A,a.g_B,b: product-only quadratic stabilization.
                K_2 += second_moment[ip, a, b] * (d_a @ d_b.T)
                d_ab = d3_φ_I[:, :, a, b]
                # (M_ab/2) partial_ab[g_A.g_B]: complete Taylor curvature.
                K_2c += 0.5 * second_moment[ip, a, b] * (
                    d_ab @ grad_φ_I.T
                    + d_a @ d_b.T
                    + d_b @ d_a.T
                    + grad_φ_I @ d_ab.T)
        rows.extend(np.repeat(support, support.size))
        columns.extend(np.tile(support, support.size))
        base_values.extend(K_0.ravel())
        first_values.extend((V_I * K_1).ravel())
        second_values.extend((V_I * K_2).ravel())
        complete_values.extend((V_I * K_2c).ravel())
        f_ext[support] += V_I * φ_I * source_values[ip]
    return PoissonAssemblyResult(
        _symmetric_sparse(base_values, rows, columns, num_nodes),
        _symmetric_sparse(first_values, rows, columns, num_nodes),
        _symmetric_sparse(second_values, rows, columns, num_nodes),
        _symmetric_sparse(complete_values, rows, columns, num_nodes),
        f_ext,
    )


def assemble_gauss_load(
        *, coordinates: np.ndarray, gauss_order: int,
        shape_at: Callable[[np.ndarray], tuple],
        source: Callable[[np.ndarray], np.ndarray], num_nodes: int) -> np.ndarray:
    r"""Assemble ``f_A=int_Omega phi_A f dOmega`` by tensor-product Gauss rules."""
    ξ, w = leggauss(gauss_order)
    f_ext = np.zeros(num_nodes)
    for xa, xb in zip(coordinates[:-1], coordinates[1:]):
        # x(xi)=(xa+xb)/2 + (xb-xa)xi/2; dx/dxi=(xb-xa)/2.
        x_ip = 0.5 * (xa + xb) + 0.5 * (xb - xa) * ξ
        w_x = 0.5 * (xb - xa) * w
        for ya, yb in zip(coordinates[:-1], coordinates[1:]):
            y_ip = 0.5 * (ya + yb) + 0.5 * (yb - ya) * ξ
            w_y = 0.5 * (yb - ya) * w
            for ix, x in enumerate(x_ip):
                for iy, y in enumerate(y_ip):
                    x_I = np.array([x, y])
                    support, φ_I = shape_at(x_I)[:2]
                    f_ext[support] += (
                        w_x[ix] * w_y[iy] * φ_I
                        * source(x_I[None, :])[0])
    return f_ext


def assemble_gauss_stiffness(
        *, coordinates: np.ndarray, gauss_order: int,
        shape_gradient_at: Callable[[np.ndarray], tuple],
        num_nodes: int) -> np.ndarray:
    r"""Assemble ``K_AB=int grad(phi_A).grad(phi_B)dOmega`` by Gauss rules."""
    if gauss_order < 1:
        raise ValueError("gauss_order must be positive")
    ξ, w = leggauss(gauss_order)
    K = np.zeros((num_nodes, num_nodes))
    for xa, xb in zip(coordinates[:-1], coordinates[1:]):
        x_ip = 0.5 * (xa + xb) + 0.5 * (xb - xa) * ξ
        w_x = 0.5 * (xb - xa) * w
        for ya, yb in zip(coordinates[:-1], coordinates[1:]):
            y_ip = 0.5 * (ya + yb) + 0.5 * (yb - ya) * ξ
            w_y = 0.5 * (yb - ya) * w
            for ix, x in enumerate(x_ip):
                for iy, y in enumerate(y_ip):
                    support, _φ_I, grad_φ_I = shape_gradient_at(
                        np.array([x, y]))[:3]
                    K_I = w_x[ix] * w_y[iy] * (grad_φ_I @ grad_φ_I.T)
                    K[np.ix_(support, support)] += K_I
    return 0.5 * (K + K.T)


def assemble_gauss_cells_stiffness(
        *, cells: Sequence[BackgroundCell],
        shape_gradient_at: Callable[[np.ndarray], tuple],
        num_nodes: int) -> csr_matrix:
    r"""Assemble ``K_AB=int grad(phi_A).grad(phi_B)dOmega`` over background cells.

    ``shape_gradient_at(x)`` must return ``(support, grad_phi_I)`` at the
    physical point ``x``; ``support`` holds the global model-node indices and
    ``grad_phi_I`` has shape ``(support.size, dimension)``.  Each cell already
    stores physical quadrature points and weights, so no coordinate mapping is
    required and any cell shape or dimension is supported.
    """
    rows, columns, values = [], [], []
    for cell in cells:
        if not isinstance(cell, BackgroundCell):
            raise TypeError("cells must contain BackgroundCell objects")
        for point, weight in zip(cell.points, cell.weights):
            support, grad_φ_I = shape_gradient_at(point)
            support = np.asarray(support, dtype=int)
            grad_φ_I = np.asarray(grad_φ_I, dtype=float)
            K_I = float(weight) * (grad_φ_I @ grad_φ_I.T)
            rows.extend(np.repeat(support, support.size))
            columns.extend(np.tile(support, support.size))
            values.extend(K_I.ravel())
    return _symmetric_sparse(values, rows, columns, int(num_nodes))


def assemble_gauss_cells_load(
        *, cells: Sequence[BackgroundCell],
        shape_at: Callable[[np.ndarray], tuple],
        source: Callable[[np.ndarray], float],
        num_nodes: int) -> np.ndarray:
    r"""Assemble ``f_A=int phi_A f dOmega`` over background cells.

    ``shape_at(x)`` must return ``(support, phi_I)`` and ``source(x)`` the
    scalar source density at the physical point ``x``.
    """
    f_ext = np.zeros(int(num_nodes))
    for cell in cells:
        if not isinstance(cell, BackgroundCell):
            raise TypeError("cells must contain BackgroundCell objects")
        for point, weight in zip(cell.points, cell.weights):
            support, φ_I = shape_at(point)
            support = np.asarray(support, dtype=int)
            φ_I = np.asarray(φ_I, dtype=float)
            f_ext[support] += float(weight) * φ_I * float(source(point))
    return f_ext


def assemble_second_order_taylor_load(
        *, supports, shapes, shape_gradients, shape_hessians,
        integration_volume, first_moment, second_moment,
        source_values, source_gradients, source_hessians, num_nodes):
    r"""Assemble ``int phi_A f dOmega`` through its complete cell expansion.

    For ``q_A=phi_A f``, use
    ``int_OmegaI q_A dOmega ~= V_I[q_A + m_a q_A,a + 1/2 M_ab q_A,ab]``.
    The product rules for ``q_,a`` and ``q_,ab`` are expanded below.
    """
    f_ext = np.zeros(num_nodes)
    for ip, V_I in enumerate(integration_volume):
        support = supports[ip]
        φ_I = shapes[ip]
        grad_φ_I = shape_gradients[ip]
        hess_φ_I = shape_hessians[ip]
        # Zeroth-order integrand q_A(X_I) = phi_A(X_I) f(X_I).
        f_I = φ_I * source_values[ip]
        dim = grad_φ_I.shape[1]
        for a in range(dim):
            f_I += first_moment[ip, a] * (
                grad_φ_I[:, a] * source_values[ip]
                + φ_I * source_gradients[ip, a])
            for b in range(dim):
                f_I += 0.5 * second_moment[ip, a, b] * (
                    hess_φ_I[:, a, b] * source_values[ip]
                    + grad_φ_I[:, a] * source_gradients[ip, b]
                    + grad_φ_I[:, b] * source_gradients[ip, a]
                    + φ_I * source_hessians[ip, a, b])
        f_ext[support] += V_I * f_I
    return f_ext
