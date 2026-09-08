"""Method-neutral results passed from assembly to linear solvers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class LinearSystem:
    """Sparse linear equilibrium system ``stiffness @ x = external_force``."""

    stiffness: csr_matrix
    external_force: np.ndarray

    def __post_init__(self) -> None:
        K = csr_matrix(self.stiffness)
        f_ext = np.asarray(self.external_force, dtype=float).reshape(-1)
        if K.shape[0] != K.shape[1]:
            raise ValueError("stiffness must be square")
        if f_ext.shape != (K.shape[0],):
            raise ValueError("external_force size must match stiffness")
        if not np.all(np.isfinite(f_ext)):
            raise ValueError("external_force must be finite")
        if K.data.size and not np.all(np.isfinite(K.data)):
            raise ValueError("stiffness entries must be finite")
        object.__setattr__(self, "stiffness", K)
        object.__setattr__(self, "external_force", f_ext.copy())
