"""Pure sparse solution of already prepared linear systems ``A x = b``."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import MatrixRankWarning, minres, spsolve


def _validated_sparse_system(
        matrix: csr_matrix,
        right_hand_side: np.ndarray,
        ) -> tuple[csr_matrix, np.ndarray]:
    """Normalize and validate a square sparse system."""
    A = csr_matrix(matrix)
    b = np.asarray(right_hand_side, dtype=float).reshape(-1)
    if A.shape[0] != A.shape[1]:
        raise ValueError("matrix must be square")
    if b.shape != (A.shape[0],):
        raise ValueError("right_hand_side size must match matrix")
    if A.data.size and not np.all(np.isfinite(A.data)):
        raise ValueError("matrix entries must be finite")
    if not np.all(np.isfinite(b)):
        raise ValueError("right_hand_side must be finite")
    return A, b


@dataclass(frozen=True)
class AlgebraicSystem:
    """Validated sparse algebraic system ``A x = b``."""

    matrix: csr_matrix
    right_hand_side: np.ndarray

    def __post_init__(self) -> None:
        A, b = _validated_sparse_system(
            self.matrix, self.right_hand_side)
        object.__setattr__(self, "matrix", A)
        object.__setattr__(self, "right_hand_side", b.copy())


@dataclass(frozen=True)
class AlgebraicSolveResult:
    """Solution and residual diagnostics for ``A x = b`` only."""

    solution: np.ndarray
    residual: np.ndarray
    residual_norm: float
    relative_residual: float
    converged: bool


class LinearSystemSolver:
    """Solve sparse algebraic systems, optionally with Jacobi equilibration."""

    def __init__(
            self, residual_tolerance: float = 1.0e-10,
            equilibrate: bool = False):
        if not np.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
            raise ValueError("residual_tolerance must be positive and finite")
        self.residual_tolerance = float(residual_tolerance)
        self.equilibrate = bool(equilibrate)

    @staticmethod
    def _sparse_solve(
            A: csr_matrix, b: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            try:
                x = np.asarray(spsolve(A, b), dtype=float).reshape(-1)
            except MatrixRankWarning as error:
                raise np.linalg.LinAlgError(
                    "linear system is singular") from error
        if not np.all(np.isfinite(x)):
            raise np.linalg.LinAlgError(
                "linear solve produced non-finite values")
        return x

    @classmethod
    def _equilibrated_solve(
            cls, A: csr_matrix, b: np.ndarray) -> np.ndarray:
        """Solve ``A x = b`` using symmetric Jacobi equilibration."""
        # S = diag(|A_ii|^(-1/2))
        diag_A = np.abs(A.diagonal())
        scale_A = max(1.0, float(diag_A.max(initial=0.0)))
        floor = np.finfo(float).eps*scale_A
        inv_sqrt = 1.0/np.sqrt(np.maximum(diag_A, floor))
        S = diags(inv_sqrt, format="csr")

        # S A S y = S b
        A_eq = (S @ A @ S).tocsr()
        b_eq = inv_sqrt*b
        y = cls._sparse_solve(A_eq, b_eq)

        # x = S y
        return inv_sqrt*y

    def solve(
            self,
            system: AlgebraicSystem,
            ) -> AlgebraicSolveResult:
        """Solve ``A x = b`` and evaluate ``r = A x - b``."""
        if not isinstance(system, AlgebraicSystem):
            raise TypeError("system must be an AlgebraicSystem")

        A = system.matrix
        b = system.right_hand_side

        # A x = b
        if A.shape[0] == 0:
            x = np.zeros(0)
        elif self.equilibrate:
            x = self._equilibrated_solve(A, b)
        else:
            x = self._sparse_solve(A, b)

        # r = A x - b
        r = np.asarray(A @ x-b, dtype=float).reshape(-1)
        norm_r = float(np.linalg.norm(r))

        # r_rel = ||r|| / max(||b||, 1)
        scale_b = max(float(np.linalg.norm(b)), 1.0)
        rel_r = norm_r/scale_b
        return AlgebraicSolveResult(
            solution=x,
            residual=r,
            residual_norm=norm_r,
            relative_residual=rel_r,
            converged=rel_r <= self.residual_tolerance,
        )


class KrylovLinearSystemSolver:
    """Solve large symmetric systems with equilibrated MINRES."""

    def __init__(
            self, residual_tolerance: float = 1.0e-9,
            krylov_tolerance: float = 1.0e-10,
            maximum_iterations: int = 10_000):
        if not np.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
            raise ValueError("residual_tolerance must be positive and finite")
        if not np.isfinite(krylov_tolerance) or krylov_tolerance <= 0.0:
            raise ValueError("krylov_tolerance must be positive and finite")
        if maximum_iterations < 1:
            raise ValueError("maximum_iterations must be positive")
        self.residual_tolerance = float(residual_tolerance)
        self.krylov_tolerance = float(krylov_tolerance)
        self.maximum_iterations = int(maximum_iterations)

    def solve(self, system: AlgebraicSystem) -> AlgebraicSolveResult:
        """Apply symmetric Jacobi scaling and solve with MINRES."""
        if not isinstance(system, AlgebraicSystem):
            raise TypeError("system must be an AlgebraicSystem")
        A = system.matrix
        b = system.right_hand_side
        if A.shape[0] == 0:
            x = np.zeros(0)
        else:
            diag_A = np.abs(A.diagonal())
            scale_A = max(1.0, float(diag_A.max(initial=0.0)))
            floor = np.finfo(float).eps*scale_A
            inv_sqrt = 1.0/np.sqrt(np.maximum(diag_A, floor))
            A_eq = (diags(inv_sqrt, format="csr")
                    @ A @ diags(inv_sqrt, format="csr")).tocsr()
            b_eq = inv_sqrt*b
            y, info = minres(
                A_eq, b_eq,
                rtol=self.krylov_tolerance,
                maxiter=self.maximum_iterations,
                check=False,
            )
            if info < 0:
                raise np.linalg.LinAlgError(
                    f"MINRES failed with status {info}")
            x = inv_sqrt*np.asarray(y, dtype=float).reshape(-1)
        r = np.asarray(A @ x-b, dtype=float).reshape(-1)
        norm_r = float(np.linalg.norm(r))
        rel_r = norm_r/max(float(np.linalg.norm(b)), 1.0)
        return AlgebraicSolveResult(
            solution=x,
            residual=r,
            residual_norm=norm_r,
            relative_residual=rel_r,
            converged=rel_r <= self.residual_tolerance,
        )


class PardisoLinearSystemSolver:
    """Solve large sparse systems with the optional MKL PARDISO backend."""

    def __init__(self, residual_tolerance: float = 1.0e-10):
        if not np.isfinite(residual_tolerance) or residual_tolerance <= 0.0:
            raise ValueError("residual_tolerance must be positive and finite")
        self.residual_tolerance = float(residual_tolerance)

    def solve(self, system: AlgebraicSystem) -> AlgebraicSolveResult:
        """Equilibrate, factorize and verify one sparse algebraic system."""
        if not isinstance(system, AlgebraicSystem):
            raise TypeError("system must be an AlgebraicSystem")
        try:
            from pypardiso import spsolve as pardiso_spsolve
        except ImportError as error:
            raise RuntimeError(
                "PARDISO solve requested; install the performance extra") from error
        A = system.matrix
        b = system.right_hand_side
        if A.shape[0] == 0:
            x = np.zeros(0)
        else:
            diag_A = np.abs(A.diagonal())
            scale_A = max(1.0, float(diag_A.max(initial=0.0)))
            floor = np.finfo(float).eps*scale_A
            inv_sqrt = 1.0/np.sqrt(np.maximum(diag_A, floor))
            S = diags(inv_sqrt, format="csr")
            A_eq = (S @ A @ S).tocsr()
            b_eq = inv_sqrt*b
            y = pardiso_spsolve(A_eq, b_eq)
            x = inv_sqrt*np.asarray(y, dtype=float).reshape(-1)
        r = np.asarray(A @ x-b, dtype=float).reshape(-1)
        norm_r = float(np.linalg.norm(r))
        rel_r = norm_r/max(float(np.linalg.norm(b)), 1.0)
        return AlgebraicSolveResult(
            solution=x,
            residual=r,
            residual_norm=norm_r,
            relative_residual=rel_r,
            converged=rel_r <= self.residual_tolerance,
        )
