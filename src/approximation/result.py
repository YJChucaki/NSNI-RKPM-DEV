"""Method-neutral output of a shape-function evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


def _readonly_array(value, *, dtype) -> np.ndarray:
    array = np.ascontiguousarray(value, dtype=dtype)
    if array.base is not None or not array.flags.owndata:
        array = array.copy()
    array.setflags(write=False)
    return array


def _restore_shape_data(cls, offsets, *flat_fields):
    """Rebuild views through the constructor after copying or unpickling."""
    return cls(*(None if flat is None else cls._views(flat, offsets)
                 for flat in flat_fields))


@dataclass(frozen=True)
class ShapeFunctionData:
    """CSR-style shape-function data with one shared support-entry index.

    ``offsets[q]:offsets[q+1]`` selects every field belonging to evaluation
    point ``q``. The tuple fields are zero-copy compatibility views over
    the flat arrays and can be removed gradually as consumers adopt the pool.
    Construction and ``dataclasses.replace`` accept per-point fields; copying
    and serialization rebuild the readonly views from the flat pools.
    """

    supports: tuple[np.ndarray, ...]
    values: tuple[np.ndarray, ...]
    gradients: tuple[np.ndarray, ...] | None = None
    hessians: tuple[np.ndarray, ...] | None = None
    third_derivatives: tuple[np.ndarray, ...] | None = None
    offsets: np.ndarray = field(init=False, repr=False, compare=False)
    flat_supports: np.ndarray = field(init=False, repr=False, compare=False)
    flat_values: np.ndarray = field(init=False, repr=False, compare=False)
    flat_gradients: np.ndarray | None = field(init=False, repr=False, compare=False)
    flat_hessians: np.ndarray | None = field(init=False, repr=False, compare=False)
    flat_third_derivatives: np.ndarray | None = field(
        init=False, repr=False, compare=False)

    def __post_init__(self):
        support_items = tuple(
            np.asarray(item, dtype=np.int64).reshape(-1) for item in self.supports)
        count = len(support_items)
        sizes = np.fromiter(
            (item.size for item in support_items), dtype=np.int64, count=count)
        offsets = np.empty(count+1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])
        flat_supports = _readonly_array(
            np.concatenate(support_items) if count else np.empty(0),
            dtype=np.int64)
        offsets = _readonly_array(offsets, dtype=np.int64)

        flat_values = self._pack_field(
            "values", self.values, sizes, trailing_shape=())
        flat_gradients = self._pack_field("gradients", self.gradients, sizes)
        flat_hessians = self._pack_field("hessians", self.hessians, sizes)
        flat_third = self._pack_field(
            "third derivatives", self.third_derivatives, sizes)

        object.__setattr__(self, "offsets", offsets)
        object.__setattr__(self, "flat_supports", flat_supports)
        object.__setattr__(self, "flat_values", flat_values)
        object.__setattr__(self, "flat_gradients", flat_gradients)
        object.__setattr__(self, "flat_hessians", flat_hessians)
        object.__setattr__(self, "flat_third_derivatives", flat_third)
        object.__setattr__(self, "supports", self._views(flat_supports, offsets))
        object.__setattr__(self, "values", self._views(flat_values, offsets))
        object.__setattr__(self, "gradients", self._optional_views(
            flat_gradients, offsets))
        object.__setattr__(self, "hessians", self._optional_views(
            flat_hessians, offsets))
        object.__setattr__(self, "third_derivatives", self._optional_views(
            flat_third, offsets))

    def __reduce__(self):
        # Serialize only the pools; cached views must never be copied separately.
        return (_restore_shape_data, (
            type(self), self.offsets, self.flat_supports, self.flat_values,
            self.flat_gradients, self.flat_hessians, self.flat_third_derivatives))

    @staticmethod
    def _pack_field(
            name: str, items, sizes: np.ndarray,
            trailing_shape: tuple[int, ...] | None = None,
            ) -> np.ndarray | None:
        if items is None:
            return None
        arrays = tuple(np.asarray(item, dtype=float) for item in items)
        if len(arrays) != sizes.size:
            raise ValueError(f"{name} count must equal the evaluation count")
        inferred_shape = trailing_shape
        for point, (array, size) in enumerate(zip(arrays, sizes)):
            if inferred_shape is None:
                if array.ndim < 1:
                    raise ValueError(f"{name} at point {point} must be an array")
                inferred_shape = array.shape[1:]
            expected = (int(size),)+inferred_shape
            if array.shape != expected:
                raise ValueError(
                    f"{name} at point {point} must have shape {expected}")
        if inferred_shape is None:
            inferred_shape = ()
        flat = (
            np.concatenate(arrays, axis=0)
            if arrays else np.empty((0,)+inferred_shape))
        return _readonly_array(flat, dtype=float)

    @staticmethod
    def _views(
            flat: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(
            flat[int(start):int(stop)]
            for start, stop in zip(offsets[:-1], offsets[1:]))

    @classmethod
    def _optional_views(
            cls, flat: np.ndarray | None, offsets: np.ndarray,
            ) -> tuple[np.ndarray, ...] | None:
        return None if flat is None else cls._views(flat, offsets)

    def __len__(self) -> int:
        return int(self.offsets.size-1)

    @property
    def support_sizes(self) -> np.ndarray:
        """Number of support entries at each evaluation point."""
        sizes = np.diff(self.offsets)
        sizes.setflags(write=False)
        return sizes

    def point_slice(self, point: int) -> slice:
        """Return the flat-pool slice for one evaluation point."""
        if point < 0:
            point += len(self)
        if point < 0 or point >= len(self):
            raise IndexError("evaluation point is out of range")
        return slice(int(self.offsets[point]), int(self.offsets[point+1]))


class ApproximationEvaluation(Protocol):
    """Common result interface returned by approximation implementations."""

    evaluation_points: np.ndarray
    shape_data: ShapeFunctionData
