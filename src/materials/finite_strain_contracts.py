"""Contracts shared by finite-strain material and assembly code."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


def _readonly(value: np.ndarray, *, dtype=float) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


class InvalidDeformationError(ValueError):
    """Raised when a trial deformation is not physically admissible."""


class InvalidMaterialStateError(ValueError):
    """Raised when a committed finite-strain state is invalid."""


class FiniteStrainMaterialIntegrationError(RuntimeError):
    """Raised when a local finite-strain constitutive update fails."""


class FiniteStrainNewtonConvergenceError(RuntimeError):
    """Raised after a global finite-strain Newton solve exhausts recovery."""


@dataclass(frozen=True)
class FiniteStrainJ2State:
    """Committed history at every quadrature point.

    ``plastic_metric_inverse`` is ``C_p^{-1}`` in the reference frame.  The
    array is immutable by convention and is copied on every state operation.
    """

    plastic_metric_inverse: np.ndarray
    equivalent_plastic_strain: np.ndarray

    def __post_init__(self) -> None:
        cp_inv = np.asarray(self.plastic_metric_inverse, dtype=float)
        eqp = np.asarray(self.equivalent_plastic_strain, dtype=float)
        if cp_inv.ndim != 3 or cp_inv.shape[1:] != (3, 3):
            raise InvalidMaterialStateError(
                "plastic_metric_inverse must have shape (point_count, 3, 3)")
        if eqp.shape != (cp_inv.shape[0],):
            raise InvalidMaterialStateError(
                "equivalent_plastic_strain must have shape (point_count,)")
        if not np.all(np.isfinite(cp_inv)) or not np.all(np.isfinite(eqp)):
            raise InvalidMaterialStateError("finite-strain state must be finite")
        if np.any(eqp < 0.0):
            raise InvalidMaterialStateError(
                "equivalent_plastic_strain must be non-negative")
        for index, tensor in enumerate(cp_inv):
            symmetric = 0.5*(tensor+tensor.T)
            if not np.allclose(tensor, symmetric, atol=1.0e-12, rtol=1.0e-12):
                raise InvalidMaterialStateError(
                    f"plastic_metric_inverse[{index}] must be symmetric")
            if np.any(np.linalg.eigvalsh(symmetric) <= 0.0):
                raise InvalidMaterialStateError(
                    f"plastic_metric_inverse[{index}] must be positive definite")
            if not np.isclose(np.linalg.det(symmetric), 1.0,
                              atol=2.0e-10, rtol=2.0e-10):
                raise InvalidMaterialStateError(
                    f"plastic_metric_inverse[{index}] must have determinant one")
        object.__setattr__(self, "plastic_metric_inverse", _readonly(cp_inv))
        object.__setattr__(self, "equivalent_plastic_strain", _readonly(eqp))

    @property
    def point_count(self) -> int:
        return int(self.equivalent_plastic_strain.size)

    @classmethod
    def virgin(cls, point_count: int) -> "FiniteStrainJ2State":
        count = int(point_count)
        if count < 0:
            raise ValueError("point_count must be non-negative")
        return cls(np.broadcast_to(np.eye(3), (count, 3, 3)), np.zeros(count))

    def copy(self) -> "FiniteStrainJ2State":
        return FiniteStrainJ2State(
            self.plastic_metric_inverse, self.equivalent_plastic_strain)

    def take(self, point_ids: np.ndarray) -> "FiniteStrainJ2State":
        ids = np.asarray(point_ids, dtype=int).reshape(-1)
        if np.any(ids < 0) or np.any(ids >= self.point_count):
            raise IndexError("state point index is out of range")
        if np.unique(ids).size != ids.size:
            raise ValueError("state point ids must be unique")
        return FiniteStrainJ2State(
            self.plastic_metric_inverse[ids],
            self.equivalent_plastic_strain[ids])

    def with_points(
            self, point_ids: np.ndarray,
            replacement: "FiniteStrainJ2State") -> "FiniteStrainJ2State":
        ids = np.asarray(point_ids, dtype=int).reshape(-1)
        if replacement.point_count != ids.size:
            raise ValueError("replacement state does not match point_ids")
        if np.any(ids < 0) or np.any(ids >= self.point_count):
            raise IndexError("state point index is out of range")
        if np.unique(ids).size != ids.size:
            raise ValueError("state point ids must be unique")
        cp_inv = np.array(self.plastic_metric_inverse, copy=True)
        eqp = np.array(self.equivalent_plastic_strain, copy=True)
        cp_inv[ids] = replacement.plastic_metric_inverse
        eqp[ids] = replacement.equivalent_plastic_strain
        return FiniteStrainJ2State(cp_inv, eqp)


@dataclass(frozen=True)
class FiniteStrainObservedFields:
    """Read-only fields reconstructed without changing material history."""

    elastic_left_cauchy_green: np.ndarray
    elastic_log_strain: np.ndarray
    first_piola: np.ndarray
    kirchhoff: np.ndarray
    cauchy: np.ndarray
    jacobian: np.ndarray
    elastic_energy_density: np.ndarray
    equivalent_kirchhoff_stress: np.ndarray
    equivalent_cauchy_stress: np.ndarray

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = np.asarray(getattr(self, name), dtype=float)
            object.__setattr__(self, name, _readonly(value))


@dataclass(frozen=True)
class FiniteStrainMaterialResponse:
    """Constitutive response and trial history for one batch of points."""

    first_piola: np.ndarray
    kirchhoff: np.ndarray
    cauchy: np.ndarray
    dP_dF: np.ndarray | None
    state_trial: FiniteStrainJ2State
    jacobian: np.ndarray
    elastic_energy_density: np.ndarray
    plastic_increment: np.ndarray
    yielded_this_update: np.ndarray
    local_iterations: np.ndarray

    def __post_init__(self) -> None:
        for name in (
                "first_piola", "kirchhoff", "cauchy", "jacobian",
                "elastic_energy_density", "plastic_increment",
                "yielded_this_update", "local_iterations"):
            value = getattr(self, name)
            dtype = bool if name == "yielded_this_update" else (
                int if name == "local_iterations" else float)
            object.__setattr__(self, name, _readonly(value, dtype=dtype))
        if self.dP_dF is not None:
            object.__setattr__(self, "dP_dF", _readonly(self.dP_dF))


class FiniteStrainJ2Material(Protocol):
    def initial_state(self, point_count: int) -> FiniteStrainJ2State: ...

    def integrate(
            self, deformation_gradients: np.ndarray,
            state_n: FiniteStrainJ2State, *,
            need_tangent: bool = True) -> FiniteStrainMaterialResponse: ...

    def observe(
            self, deformation_gradients: np.ndarray,
            state: FiniteStrainJ2State) -> FiniteStrainObservedFields: ...


__all__ = [
    "FiniteStrainJ2Material",
    "FiniteStrainJ2State",
    "FiniteStrainMaterialIntegrationError",
    "FiniteStrainMaterialResponse",
    "FiniteStrainNewtonConvergenceError",
    "FiniteStrainObservedFields",
    "InvalidDeformationError",
    "InvalidMaterialStateError",
]
