"""Small-strain isotropic linear elasticity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearElasticIsotropic:
    """Isotropic linear-elastic constants and engineering-Voigt matrices.

    The three-dimensional Voigt ordering is ``[11, 22, 33, 12, 23, 13]``.
    The two-dimensional matrices use ``[11, 22, 12]``.
    """

    shear_modulus: float
    bulk_modulus: float

    def __post_init__(self) -> None:
        μ = float(self.shear_modulus)
        κ = float(self.bulk_modulus)
        if not np.isfinite(μ) or μ <= 0.0:
            raise ValueError("shear_modulus must be positive and finite")
        if not np.isfinite(κ) or κ <= 0.0:
            raise ValueError("bulk_modulus must be positive and finite")
        object.__setattr__(self, "shear_modulus", μ)
        object.__setattr__(self, "bulk_modulus", κ)

    @classmethod
    def from_young_poisson(
            cls, E: float, ν: float) -> "LinearElasticIsotropic":
        """Construct the material from Young's modulus and Poisson's ratio."""
        E = float(E)
        ν = float(ν)
        if not np.isfinite(E) or E <= 0.0:
            raise ValueError("young_modulus must be positive and finite")
        if not np.isfinite(ν) or not -1.0 < ν < 0.5:
            raise ValueError("poisson_ratio must satisfy -1 < nu < 0.5")
        μ = E/(2.0*(1.0+ν))
        κ = E/(3.0*(1.0-2.0*ν))
        return cls(μ, κ)

    @property
    def lame_lambda(self) -> float:
        return self.bulk_modulus - 2.0 * self.shear_modulus / 3.0

    @property
    def young_modulus(self) -> float:
        μ = self.shear_modulus
        κ = self.bulk_modulus
        return 9.0*κ*μ/(3.0*κ+μ)

    @property
    def poisson_ratio(self) -> float:
        μ = self.shear_modulus
        κ = self.bulk_modulus
        return (3.0*κ-2.0*μ)/(2.0*(3.0*κ+μ))

    @property
    def three_dimensional_matrix(self) -> np.ndarray:
        """Return the 6-by-6 three-dimensional constitutive matrix."""
        μ = self.shear_modulus
        λ = self.lame_lambda
        C = np.zeros((6, 6))
        C[:3, :3] = λ
        np.fill_diagonal(C[:3, :3], λ+2.0*μ)
        C[3:, 3:] = μ*np.eye(3)
        return C

    @property
    def three_dimensional_volumetric_matrix(self) -> np.ndarray:
        """Return the ``kappa * m m.T`` volumetric engineering-Voigt channel."""
        direction = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        return self.bulk_modulus*np.outer(direction, direction)

    @property
    def three_dimensional_deviatoric_matrix(self) -> np.ndarray:
        """Return the volume-preserving channel without subtracting large terms."""
        μ = self.shear_modulus
        C = np.zeros((6, 6))
        normal = 2.0*μ/3.0
        C[:3, :3] = -normal
        np.fill_diagonal(C[:3, :3], 2.0*normal)
        C[3:, 3:] = μ*np.eye(3)
        return C

    @property
    def plane_strain_matrix(self) -> np.ndarray:
        """Return the 3-by-3 plane-strain constitutive matrix."""
        μ = self.shear_modulus
        λ = self.lame_lambda
        return np.array([
            [λ+2.0*μ, λ, 0.0],
            [λ, λ+2.0*μ, 0.0],
            [0.0, 0.0, μ],
        ])

    @property
    def plane_stress_matrix(self) -> np.ndarray:
        """Return the 3-by-3 plane-stress constitutive matrix."""
        E = self.young_modulus
        ν = self.poisson_ratio
        c = E/(1.0-ν**2)
        return c*np.array([
            [1.0, ν, 0.0],
            [ν, 1.0, 0.0],
            [0.0, 0.0, 0.5*(1.0-ν)],
        ])


__all__ = ["LinearElasticIsotropic"]
