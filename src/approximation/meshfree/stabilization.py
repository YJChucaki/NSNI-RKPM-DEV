"""Material-channel policies for small-strain RKPM stabilization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StabilizationPolicy:
    """Select the constitutive channel used by Taylor stabilization."""

    kind: str
    volumetric_alpha: float = 0.0

    def material_matrix(self, solver) -> np.ndarray:
        if self.kind == "none":
            return np.zeros_like(solver.C_MAT_VOIGT)
        if self.kind == "full":
            return solver.C_MAT_VOIGT
        if self.kind == "deviatoric":
            return solver.C_DEV_VOIGT
        if self.kind == "shear-scaled":
            direction = np.array([1.0, 1.0, 0.0])
            volumetric = self.volumetric_alpha*solver.shear_modulus*np.outer(direction, direction)
            solver.C_STAB_VOL_VOIGT = volumetric
            solver.C_STAB_VOIGT = solver.C_DEV_VOIGT+volumetric
            return solver.C_STAB_VOIGT
        raise ValueError(f"unknown stabilization policy {self.kind!r}")


NONE = StabilizationPolicy("none")
FULL = StabilizationPolicy("full")
DEVIATORIC = StabilizationPolicy("deviatoric")


def shear_scaled(volumetric_alpha: float) -> StabilizationPolicy:
    if volumetric_alpha < 0.0:
        raise ValueError("volumetric stabilization alpha must be non-negative")
    return StabilizationPolicy("shear-scaled", float(volumetric_alpha))
