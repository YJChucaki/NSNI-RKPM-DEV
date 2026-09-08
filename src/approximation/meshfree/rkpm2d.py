"""Standalone two-dimensional reproducing-kernel particle approximation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from approximation.result import ShapeFunctionData
from core.model import ComputationalModel

from .geometry import RkpmApproximationData, RkpmReproductionDiagnostics
from .kernels import bspline_with_derivatives
from .polynomial_basis import evaluate_basis, monomial_exponents


KernelEvaluator = Callable[
    [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class RKPMOptions:
    """Configuration of a two-dimensional RKPM approximation."""

    horizon: float
    order: int = 1
    influence_function: str = "B-spline"
    kernel_geometry: str = "radial"
    condition_limit: float = 1.0e14
    support_tolerance: float = 1.0e-14

    def __post_init__(self) -> None:
        if not np.isfinite(self.horizon) or self.horizon <= 0.0:
            raise ValueError("horizon must be positive and finite")
        if self.order not in (1, 2):
            raise ValueError("RKPM2D supports linear or quadratic bases")
        if self.influence_function != "B-spline":
            raise ValueError("RKPM2D currently supports the B-spline kernel only")
        if self.kernel_geometry not in ("radial", "tensor-product"):
            raise ValueError("kernel_geometry must be radial or tensor-product")
        if not np.isfinite(self.condition_limit) or self.condition_limit <= 1.0:
            raise ValueError("condition_limit must be finite and greater than one")
        if not np.isfinite(self.support_tolerance) or self.support_tolerance < 0.0:
            raise ValueError("support_tolerance must be non-negative and finite")


class RKPM2D:
    """Evaluate RKPM functions without solver or mutable-host dependencies.

    Particle quadrature weights are read from ``model.nodal_weights``.  When
    they are omitted, equal unit weights are used; this is appropriate for a
    uniform cloud because a common scaling cancels from corrected shapes.
    ``kernel_evaluator`` is an extension point for compatibility with research
    kernels and otherwise defaults to the configured B-spline geometry.
    """

    dimension = 2

    def __init__(
            self, options: RKPMOptions,
            kernel_evaluator: KernelEvaluator | None = None):
        self.options = options
        self.exponents = monomial_exponents(options.order)
        self._kernel_evaluator = kernel_evaluator

    def _kernel(self, r: np.ndarray):
        if self._kernel_evaluator is not None:
            return self._kernel_evaluator(r)
        return bspline_with_derivatives(
            r, self.options.horizon,
            self.options.kernel_geometry)

    def _shape_at(
            self, source_points: np.ndarray, particle_weights: np.ndarray,
            evaluation_point: np.ndarray, support_indices: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        r = source_points[support_indices]-evaluation_point
        p, dp, ddp = evaluate_basis(r, self.exponents)
        w_I, grad_w_I, hess_w_I = self._kernel(r)
        V_I = particle_weights[support_indices]
        wV_I = w_I*V_I
        basis_size = p.shape[1]

        M = np.einsum('i,ik,il->kl', wV_I, p, p)
        cond_M = float(np.linalg.cond(M))
        if (not np.isfinite(cond_M)
                or cond_M > self.options.condition_limit):
            raise np.linalg.LinAlgError(
                'RKPM M matrix is singular/ill-conditioned at '
                f'{evaluation_point}; cond(M)={cond_M:.3e}. '
                'Increase the horizon or add ghost particles.')
        M_inv = np.linalg.inv(M)

        dM = np.zeros((self.dimension, basis_size, basis_size))
        ddM = np.zeros((self.dimension, self.dimension, basis_size, basis_size))
        for a in range(self.dimension):
            dM[a] = (
                np.einsum('i,ik,il->kl', V_I*grad_w_I[:, a], p, p)
                + np.einsum('i,ik,il->kl', wV_I, dp[:, :, a], p)
                + np.einsum('i,ik,il->kl', wV_I, p, dp[:, :, a]))
            for b in range(self.dimension):
                ddM[a, b] = (
                    np.einsum(
                        'i,ik,il->kl', V_I*hess_w_I[:, a, b], p, p)
                    + np.einsum(
                        'i,ik,il->kl', V_I*grad_w_I[:, a], dp[:, :, b], p)
                    + np.einsum(
                        'i,ik,il->kl', V_I*grad_w_I[:, a], p, dp[:, :, b])
                    + np.einsum(
                        'i,ik,il->kl', V_I*grad_w_I[:, b], dp[:, :, a], p)
                    + np.einsum('i,ik,il->kl', wV_I, ddp[:, :, a, b], p)
                    + np.einsum('i,ik,il->kl', wV_I, dp[:, :, a], dp[:, :, b])
                    + np.einsum(
                        'i,ik,il->kl', V_I*grad_w_I[:, b], p, dp[:, :, a])
                    + np.einsum('i,ik,il->kl', wV_I, dp[:, :, b], dp[:, :, a])
                    + np.einsum('i,ik,il->kl', wV_I, p, ddp[:, :, a, b]))

        dM_inv = np.empty_like(dM)
        ddM_inv = np.empty_like(ddM)
        for a in range(self.dimension):
            dM_inv[a] = -M_inv @ dM[a] @ M_inv
        for a in range(self.dimension):
            for b in range(self.dimension):
                ddM_inv[a, b] = (
                    M_inv @ dM[b] @ M_inv
                    @ dM[a] @ M_inv
                    + M_inv @ dM[a] @ M_inv
                    @ dM[b] @ M_inv
                    - M_inv @ ddM[a, b] @ M_inv)

        e_0 = np.zeros(basis_size)
        e_0[0] = 1.0
        a_0 = e_0 @ M_inv
        grad_a = np.array([
            e_0 @ dM_inv[a] for a in range(self.dimension)])
        hess_a = np.empty((self.dimension, self.dimension, basis_size))
        for a in range(self.dimension):
            for b in range(self.dimension):
                hess_a[a, b] = e_0 @ ddM_inv[a, b]

        a_p = p @ a_0
        φ_I = V_I*w_I*a_p
        grad_φ_I = np.zeros((support_indices.size, self.dimension))
        hess_φ_I = np.zeros((support_indices.size, self.dimension, self.dimension))
        for a in range(self.dimension):
            grad_φ_I[:, a] = V_I*(
                w_I*(p @ grad_a[a]+dp[:, :, a] @ a_0)
                + grad_w_I[:, a]*a_p)
            for b in range(self.dimension):
                hess_φ_I[:, a, b] = V_I*(
                    w_I*(p @ hess_a[a, b]
                            + dp[:, :, b] @ grad_a[a]
                            + dp[:, :, a] @ grad_a[b]
                            + ddp[:, :, a, b] @ a_0)
                    + grad_w_I[:, b]*(p @ grad_a[a]+dp[:, :, a] @ a_0)
                    + grad_w_I[:, a]*(p @ grad_a[b]+dp[:, :, b] @ a_0)
                    + hess_w_I[:, a, b]*a_p)

        grad_φ_impl = np.zeros((support_indices.size, self.dimension))
        for direction, exponent in enumerate(((1, 0), (0, 1))):
            e_a = np.zeros(basis_size)
            e_a[self.exponents.index(exponent)] = 1.0
            a_impl = e_a @ M_inv
            grad_φ_impl[:, direction] = (
                V_I*w_I*(p @ a_impl))
        return φ_I, grad_φ_I, hess_φ_I, grad_φ_impl, cond_M

    def evaluate(
            self, model: ComputationalModel,
            evaluation_points: np.ndarray | None = None,
            ) -> RkpmApproximationData:
        """Evaluate corrected shapes and exact derivatives at supplied points."""
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if model.dimension != self.dimension:
            raise ValueError("RKPM2D requires a two-dimensional model")
        source_points = model.nodes
        points = (source_points if evaluation_points is None
                  else np.asarray(evaluation_points, dtype=float))
        if (points.ndim != 2 or points.shape[1] != self.dimension
                or not np.all(np.isfinite(points))):
            raise ValueError("evaluation_points must have finite shape (count, 2)")
        particle_weights = (np.ones(model.number_of_nodes)
                            if model.nodal_weights is None
                            else model.nodal_weights)
        tree = cKDTree(source_points)
        query_radius = self.options.horizon
        if self.options.kernel_geometry == "tensor-product":
            query_radius *= np.sqrt(self.dimension)

        supports: list[np.ndarray] = []
        shapes: list[np.ndarray] = []
        gradients: list[np.ndarray] = []
        hessians: list[np.ndarray] = []
        implicit_gradients: list[np.ndarray] = []
        conditions = np.zeros(points.shape[0])
        diagnostics = np.zeros(8)
        I = np.eye(self.dimension)
        for index, evaluation_point in enumerate(points):
            support = np.asarray(tree.query_ball_point(
                evaluation_point, query_radius*(1.0+1.0e-12)), dtype=int)
            r = source_points[support]-evaluation_point
            w_I = self._kernel(r)[0]
            support = support[w_I > self.options.support_tolerance]
            φ_I, grad_φ_I, hess_φ_I, grad_φ_impl, cond_M = (
                self._shape_at(
                    source_points, particle_weights, evaluation_point, support))
            supports.append(support)
            shapes.append(φ_I)
            gradients.append(grad_φ_I)
            hessians.append(hess_φ_I)
            implicit_gradients.append(grad_φ_impl)
            conditions[index] = cond_M
            diagnostics[0] = max(diagnostics[0], abs(float(np.sum(φ_I))-1.0))
            diagnostics[1] = max(
                diagnostics[1],
                float(np.max(np.abs(φ_I @ source_points[support]-evaluation_point))))
            diagnostics[2] = max(
                diagnostics[2],
                float(np.max(np.abs(source_points[support].T @ grad_φ_I-I))))
            diagnostics[3] = max(
                diagnostics[3],
                float(np.max(np.abs(
                    source_points[support].T @ grad_φ_impl-I))))
            diagnostics[4] = max(
                diagnostics[4], float(np.max(np.abs(np.sum(grad_φ_impl, axis=0)))))
            diagnostics[5] = max(
                diagnostics[5], float(np.max(np.abs(np.sum(hess_φ_I, axis=0)))))
            hess_lin = np.einsum(
                'ia,ijk->ajk', source_points[support], hess_φ_I)
            diagnostics[6] = max(
                diagnostics[6], float(np.max(np.abs(hess_lin))))
            diagnostics[7] = max(
                diagnostics[7],
                float(np.max(np.abs(hess_φ_I-hess_φ_I.transpose(0, 2, 1)))))

        shape_data = ShapeFunctionData(
            supports=tuple(supports),
            values=tuple(shapes),
            gradients=tuple(gradients),
            hessians=tuple(hessians),
        )
        reproduction = RkpmReproductionDiagnostics(*map(float, diagnostics))
        return RkpmApproximationData(
            evaluation_points=points,
            shape_data=shape_data,
            implicit_gradients=tuple(implicit_gradients),
            moment_condition=conditions,
            exponents=self.exponents,
            diagnostics=reproduction,
        )
