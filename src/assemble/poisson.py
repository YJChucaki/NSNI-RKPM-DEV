"""RKPM assembly operators for scalar Poisson problems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix, csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from core.model import ComputationalModel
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
        if len(approximation.supports) != model.number_of_nodes:
            raise ValueError("approximation must have one evaluation per model node")
        if approximation.third_derivatives is None:
            raise ValueError(
                "Poisson Taylor assembly requires approximation third derivatives")
        self.model = model
        self.approximation = approximation

    def assemble(self, source_values: np.ndarray) -> PoissonAssemblyResult:
        """Assemble the nodal operators for sampled scalar source values."""
        source_values = np.asarray(source_values, dtype=float)
        if source_values.shape != (self.model.number_of_nodes,):
            raise ValueError("source_values must have one value per model node")
        integration = self.model.integration_data
        assert integration is not None
        third = self.approximation.third_derivatives
        assert third is not None
        return assemble_rkpm_poisson(
            supports=self.approximation.supports,
            shapes=self.approximation.values,
            gradients=self.approximation.gradients,
            hessians=self.approximation.hessians,
            third_derivatives=third,
            integration_volume=integration.volumes,
            first_moment=integration.first_moments,
            second_moment=integration.second_moments,
            source_values=source_values,
            num_nodes=self.model.number_of_nodes,
            integration_indices=integration.indices,
        )


def _symmetric_sparse(values, rows, columns, size):
    K = coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()
    return (0.5 * (K + K.T)).tocsr()


def assemble_rkpm_poisson(
        *, supports: Sequence[np.ndarray], shapes: Sequence[np.ndarray],
        gradients: Sequence[np.ndarray], hessians: Sequence[np.ndarray],
        third_derivatives: Sequence[np.ndarray], integration_volume: np.ndarray,
        first_moment: np.ndarray, second_moment: np.ndarray,
        source_values: np.ndarray, num_nodes: int,
        integration_indices: np.ndarray | None = None) -> PoissonAssemblyResult:
    """Assemble DNI and Taylor-expanded Poisson operators and nodal load."""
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
        K_0 = V_I * (grad_φ_I @ grad_φ_I.T)
        K_1 = np.zeros_like(K_0)
        K_2 = np.zeros_like(K_0)
        K_2c = np.zeros_like(K_0)
        dim = grad_φ_I.shape[1]
        for a in range(dim):
            d_a = hess_φ_I[:, :, a]
            K_1 += first_moment[ip, a] * (
                d_a @ grad_φ_I.T + grad_φ_I @ d_a.T)
            for b in range(dim):
                d_b = hess_φ_I[:, :, b]
                K_2 += second_moment[ip, a, b] * (d_a @ d_b.T)
                d_ab = d3_φ_I[:, :, a, b]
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
    """Assemble a two-dimensional tensor-product Gauss source vector."""
    ξ, w = leggauss(gauss_order)
    f_ext = np.zeros(num_nodes)
    for xa, xb in zip(coordinates[:-1], coordinates[1:]):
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
    """Assemble ``integral grad(N).T grad(N)`` on 2-D background cells."""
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


def assemble_second_order_taylor_load(
        *, supports, shapes, shape_gradients, shape_hessians,
        integration_volume, first_moment, second_moment,
        source_values, source_gradients, source_hessians, num_nodes):
    """Assemble ``N f`` using its complete second-order cell expansion."""
    f_ext = np.zeros(num_nodes)
    for ip, V_I in enumerate(integration_volume):
        support = supports[ip]
        φ_I = shapes[ip]
        grad_φ_I = shape_gradients[ip]
        hess_φ_I = shape_hessians[ip]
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
