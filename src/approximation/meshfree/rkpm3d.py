"""Solver-independent three-dimensional reproducing-kernel approximation.

For particles ``X_I`` around an evaluation point ``x``, define

``M(x) = sum_I V_I w_I p_I p_I^T``

and ``a(x) = e_0^T M(x)^-1``. The corrected RKPM shape is

``φ_I(x) = V_I w_I a p_I``.

The implementation differentiates this equation analytically to obtain
``grad_φ_I`` and ``hess_φ_I``. It owns no solver, material, integration, or
benchmark state; its output is the typed :class:`RkpmApproximationData` used
directly by formulation and assembly layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from approximation.result import ShapeFunctionData
from core.model import ComputationalModel

from .geometry import RkpmApproximationData, RkpmReproductionDiagnostics
from .polynomial_basis import evaluate_basis_nd, monomial_exponents_nd
from approximation.kernels import radial_bspline


@dataclass(frozen=True)
class RKPM3DOptions:
    """Configuration of a three-dimensional radial RKPM approximation."""

    horizon: float
    order: int = 1
    condition_limit: float = 1.0e14
    support_tolerance: float = 1.0e-14

    def __post_init__(self) -> None:
        if not np.isfinite(self.horizon) or self.horizon <= 0.0:
            raise ValueError("horizon must be positive and finite")
        if self.order not in (1, 2):
            raise ValueError("RKPM3D supports linear or quadratic bases")
        if not np.isfinite(self.condition_limit) or self.condition_limit <= 1.0:
            raise ValueError("condition_limit must be finite and greater than one")
        if not np.isfinite(self.support_tolerance) or self.support_tolerance < 0.0:
            raise ValueError("support_tolerance must be non-negative and finite")


class RKPM3D:
    """Evaluate 3-D RKPM functions from a typed point-cloud model."""

    dimension = 3

    def __init__(self, options: RKPM3DOptions):
        self.options = options
        self.exponents = monomial_exponents_nd(options.order, self.dimension)

    def _shape_at(
            self, X: np.ndarray, V: np.ndarray,
            x: np.ndarray, support: np.ndarray,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        r = X[support]-x
        p, dp, ddp = evaluate_basis_nd(r, self.exponents)
        w_I, grad_w_I, hess_w_I = radial_bspline(
            r, self.options.horizon)
        V_I = V[support]
        wV_I = w_I*V_I
        n_p = p.shape[1]

        # M = Σ_I V_I w_I p_I p_I^T
        M = np.einsum("i,ik,il->kl", wV_I, p, p)
        cond_M = float(np.linalg.cond(M))
        if (not np.isfinite(cond_M)
                or cond_M > self.options.condition_limit):
            raise np.linalg.LinAlgError(
                "RKPM3D moment matrix is singular/ill-conditioned at "
                f"{x}; cond(M)={cond_M:.3e}. Increase the horizon.")
        M_inv = np.linalg.inv(M)

        # First and second derivatives of M with respect to x.
        dM = np.zeros((3, n_p, n_p))
        ddM = np.zeros((3, 3, n_p, n_p))
        for a in range(3):
            dM[a] = (
                np.einsum("i,ik,il->kl", V_I*grad_w_I[:, a], p, p)
                + np.einsum("i,ik,il->kl", wV_I, dp[:, :, a], p)
                + np.einsum("i,ik,il->kl", wV_I, p, dp[:, :, a]))
            for b in range(3):
                ddM[a, b] = (
                    np.einsum(
                        "i,ik,il->kl", V_I*hess_w_I[:, a, b], p, p)
                    + np.einsum(
                        "i,ik,il->kl", V_I*grad_w_I[:, a], dp[:, :, b], p)
                    + np.einsum(
                        "i,ik,il->kl", V_I*grad_w_I[:, a], p, dp[:, :, b])
                    + np.einsum(
                        "i,ik,il->kl", V_I*grad_w_I[:, b], dp[:, :, a], p)
                    + np.einsum("i,ik,il->kl", wV_I, ddp[:, :, a, b], p)
                    + np.einsum("i,ik,il->kl", wV_I, dp[:, :, a], dp[:, :, b])
                    + np.einsum(
                        "i,ik,il->kl", V_I*grad_w_I[:, b], p, dp[:, :, a])
                    + np.einsum("i,ik,il->kl", wV_I, dp[:, :, b], dp[:, :, a])
                    + np.einsum("i,ik,il->kl", wV_I, p, ddp[:, :, a, b]))

        # d(M^-1) = -M^-1 (dM) M^-1.
        dM_inv = np.array([-M_inv @ dM[a] @ M_inv for a in range(3)])
        ddM_inv = np.empty_like(ddM)
        for a in range(3):
            for b in range(3):
                ddM_inv[a, b] = (
                    M_inv @ dM[b] @ M_inv @ dM[a] @ M_inv
                    + M_inv @ dM[a] @ M_inv @ dM[b] @ M_inv
                    - M_inv @ ddM[a, b] @ M_inv)

        e_0 = np.zeros(n_p)
        e_0[0] = 1.0
        a_0 = e_0 @ M_inv
        grad_a = np.array([e_0 @ dM_inv[a] for a in range(3)])
        hess_a = np.empty((3, 3, n_p))
        for a in range(3):
            for b in range(3):
                hess_a[a, b] = e_0 @ ddM_inv[a, b]

        a_p = p @ a_0
        φ_I = V_I*w_I*a_p
        grad_φ_I = np.zeros((support.size, 3))
        hess_φ_I = np.zeros((support.size, 3, 3))
        for a in range(3):
            grad_φ_I[:, a] = V_I*(
                w_I*(p @ grad_a[a]+dp[:, :, a] @ a_0)
                + grad_w_I[:, a]*a_p)
            for b in range(3):
                hess_φ_I[:, a, b] = V_I*(
                    w_I*(p @ hess_a[a, b]
                         + dp[:, :, b] @ grad_a[a]
                         + dp[:, :, a] @ grad_a[b]
                         + ddp[:, :, a, b] @ a_0)
                    + grad_w_I[:, b]*(p @ grad_a[a]+dp[:, :, a] @ a_0)
                    + grad_w_I[:, a]*(p @ grad_a[b]+dp[:, :, b] @ a_0)
                    + hess_w_I[:, a, b]*a_p)
        return φ_I, grad_φ_I, hess_φ_I, cond_M

    def evaluate(
            self, model: ComputationalModel,
            evaluation_points: np.ndarray | None = None,
            ) -> RkpmApproximationData:
        """Evaluate corrected shapes and derivatives at supplied points."""
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if model.dimension != self.dimension:
            raise ValueError("RKPM3D requires a three-dimensional model")
        X = model.nodes
        x = (X if evaluation_points is None
             else np.asarray(evaluation_points, dtype=float))
        if (x.ndim != 2 or x.shape[1] != 3
                or not np.all(np.isfinite(x))):
            raise ValueError("evaluation_points must have finite shape (count, 3)")
        V = (np.ones(model.number_of_nodes)
             if model.nodal_weights is None else model.nodal_weights)
        tree = cKDTree(X)

        supports: list[np.ndarray] = []
        values: list[np.ndarray] = []
        gradients: list[np.ndarray] = []
        hessians: list[np.ndarray] = []
        cond = np.zeros(x.shape[0])
        err = np.zeros(8)
        I = np.eye(3)
        for ip, x_ip in enumerate(x):
            support = np.asarray(tree.query_ball_point(
                x_ip, self.options.horizon*(1.0+1.0e-12)), dtype=int)
            r = X[support]-x_ip
            w_I = radial_bspline(r, self.options.horizon)[0]
            support = support[w_I > self.options.support_tolerance]
            φ_I, grad_φ_I, hess_φ_I, cond_M = self._shape_at(
                X, V, x_ip, support)
            supports.append(support)
            values.append(φ_I)
            gradients.append(grad_φ_I)
            hessians.append(hess_φ_I)
            cond[ip] = cond_M
            err[0] = max(err[0], abs(float(np.sum(φ_I))-1.0))
            err[1] = max(err[1], float(np.max(np.abs(φ_I @ X[support]-x_ip))))
            err[2] = max(
                err[2], float(np.max(np.abs(X[support].T @ grad_φ_I-I))))
            err[5] = max(err[5], float(np.max(np.abs(np.sum(hess_φ_I, axis=0)))))
            hess_lin = np.einsum("ia,ijk->ajk", X[support], hess_φ_I)
            err[6] = max(err[6], float(np.max(np.abs(hess_lin))))
            err[7] = max(err[7], float(np.max(np.abs(
                hess_φ_I-hess_φ_I.transpose(0, 2, 1)))))

        return RkpmApproximationData(
            evaluation_points=x,
            shape_data=ShapeFunctionData(
                supports=tuple(supports),
                values=tuple(values),
                gradients=tuple(gradients),
                hessians=tuple(hessians)),
            implicit_gradients=None,
            moment_condition=cond,
            exponents=self.exponents,
            diagnostics=RkpmReproductionDiagnostics(*map(float, err)),
        )


__all__ = ["RKPM3D", "RKPM3DOptions"]
