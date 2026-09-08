"""Data containers shared by RKPM approximation and formulation layers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from approximation.result import ShapeFunctionData


@dataclass(frozen=True)
class RkpmReproductionDiagnostics:
    """Maximum polynomial-reproduction errors over evaluation points."""

    partition: float
    linear: float
    gradient: float
    implicit_gradient: float
    implicit_constant_gradient: float
    constant_hessian: float
    linear_hessian: float
    hessian_symmetry: float


@dataclass(frozen=True)
class RkpmApproximationData:
    """Solver-neutral RKPM evaluation result consumed by formulations."""

    evaluation_points: np.ndarray
    shape_data: ShapeFunctionData
    implicit_gradients: tuple[np.ndarray, ...] | None
    moment_condition: np.ndarray
    exponents: tuple[tuple[int, ...], ...]
    diagnostics: RkpmReproductionDiagnostics

    def __post_init__(self) -> None:
        points = np.asarray(self.evaluation_points, dtype=float)
        if (points.ndim != 2 or points.shape[1] not in (1, 2, 3)
                or not np.all(np.isfinite(points))):
            raise ValueError("evaluation_points must be finite with dimension 1, 2, or 3")
        count = points.shape[0]
        if len(self.shape_data.supports) != count:
            raise ValueError("shape data must have one entry per evaluation point")
        if (self.implicit_gradients is not None
                and len(self.implicit_gradients) != count):
            raise ValueError("implicit gradients must match evaluation points")
        conditions = np.asarray(self.moment_condition, dtype=float)
        if conditions.shape != (count,) or not np.all(np.isfinite(conditions)):
            raise ValueError("moment_condition must contain one finite value per point")
        object.__setattr__(self, "evaluation_points", points.copy())
        object.__setattr__(self, "moment_condition", conditions.copy())

    @classmethod
    def from_arrays(
            cls, *, evaluation_points, supports, gradients, hessians,
            values=None, third_derivatives=None, implicit_gradients=None,
            moment_condition=None,
            exponents=(), diagnostics=None):
        """Build typed approximation data from existing geometry arrays."""
        points = np.asarray(evaluation_points, dtype=float)
        support_tuple = tuple(np.asarray(item, dtype=int) for item in supports)
        if values is None:
            value_tuple = tuple(np.zeros(item.size) for item in support_tuple)
        else:
            value_tuple = tuple(np.asarray(item, dtype=float) for item in values)
        gradient_tuple = tuple(np.asarray(item, dtype=float) for item in gradients)
        hessian_tuple = tuple(np.asarray(item, dtype=float) for item in hessians)
        third_tuple = (None if third_derivatives is None else tuple(
            np.asarray(item, dtype=float) for item in third_derivatives))
        implicit_tuple = (None if implicit_gradients is None else tuple(
            np.asarray(item, dtype=float) for item in implicit_gradients))
        conditions = (np.ones(points.shape[0]) if moment_condition is None
                      else np.asarray(moment_condition, dtype=float))
        if diagnostics is None:
            diagnostics = RkpmReproductionDiagnostics(*(0.0 for _ in range(8)))
        return cls(
            evaluation_points=points,
            shape_data=ShapeFunctionData(
                supports=support_tuple,
                values=value_tuple,
                gradients=gradient_tuple,
                hessians=hessian_tuple,
                third_derivatives=third_tuple),
            implicit_gradients=implicit_tuple,
            moment_condition=conditions,
            exponents=tuple(tuple(item) for item in exponents),
            diagnostics=diagnostics)

    @property
    def supports(self) -> tuple[np.ndarray, ...]:
        return self.shape_data.supports

    @property
    def values(self) -> tuple[np.ndarray, ...]:
        return self.shape_data.values

    @property
    def gradients(self) -> tuple[np.ndarray, ...]:
        assert self.shape_data.gradients is not None
        return self.shape_data.gradients

    @property
    def hessians(self) -> tuple[np.ndarray, ...]:
        assert self.shape_data.hessians is not None
        return self.shape_data.hessians

    @property
    def third_derivatives(self) -> tuple[np.ndarray, ...] | None:
        return self.shape_data.third_derivatives


@dataclass(frozen=True)
class RkpmGeometry2D:
    """Reference RKPM support and nodal-integration data for a 2-D field."""

    supports: tuple[np.ndarray, ...]
    shapes: tuple[np.ndarray, ...]
    gradients: tuple[np.ndarray, ...]
    hessians: tuple[np.ndarray, ...]
    implicit_gradients: tuple[np.ndarray, ...]
    integration_indices: np.ndarray
    integration_volume: np.ndarray
    integration_first_moment: np.ndarray
    integration_second_moment: np.ndarray

    @property
    def shape_data(self) -> ShapeFunctionData:
        return ShapeFunctionData(
            supports=self.supports,
            values=self.shapes,
            gradients=self.gradients,
            hessians=self.hessians)
