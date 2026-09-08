"""Compatibility mixin delegating historical shape calls to :class:`RKPM2D`."""

from __future__ import annotations

import numpy as np

from core.model import ComputationalModel

from .kernels import (
    bspline_with_derivatives,
    cubic_bspline_1d,
    tensor_product_bspline,
)
from .polynomial_basis import evaluate_basis, monomial_exponents
from .rkpm2d import RKPM2D, RKPMOptions


class RkpmShapeEvaluator2D:
    """Preserve legacy RKPM method names while using standalone ``RKPM2D``.

    Existing solver classes supply their historical mutable attributes. New
    code should instantiate :class:`RKPM2D` directly with a
    :class:`~core.model.ComputationalModel`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @staticmethod
    def _monomial_exponents(order):
        """Compatibility proxy for :func:`monomial_exponents`."""
        return list(monomial_exponents(order))

    def _polynomial_basis(self, relative_position):
        """Return p, p_,a and p_,ab; derivatives are with respect to x."""
        return evaluate_basis(relative_position, tuple(self.rkpm_exponents))

    @staticmethod
    def _cubic_bspline_1d(z):
        """Compatibility proxy for the RKPM cubic B-spline."""
        return cubic_bspline_1d(z)

    def _tensor_product_kernel_with_derivatives(self, relative_position):
        return tensor_product_bspline(relative_position, self.horizon)

    def _kernel_with_derivatives(self, relative_position):
        """Cubic B-spline kernel and exact first/second derivatives."""
        if self.influence_function != 'B-spline':
            raise ValueError('RKPM2D currently supports the B-spline kernel only.')
        return bspline_with_derivatives(
            relative_position, self.horizon, self.kernel_geometry)

    def _standalone_approximation(self) -> RKPM2D:
        options = RKPMOptions(
            horizon=self.horizon,
            order=self.N_order,
            influence_function=self.influence_function,
            kernel_geometry=self.kernel_geometry,
        )
        # Passing the bound method preserves research subclasses that override
        # the kernel during the compatibility period.
        return RKPM2D(options, kernel_evaluator=self._kernel_with_derivatives)

    def _rkpm_shape_at(self, evaluation_point, support_indices):
        """Compatibility wrapper for one standalone RKPM point evaluation."""
        approximation = self._standalone_approximation()
        return approximation._shape_at(
            np.asarray(self.nodes, dtype=float),
            np.asarray(self.vol, dtype=float),
            np.asarray(evaluation_point, dtype=float),
            np.asarray(support_indices, dtype=int),
        )

    def compute_rkpm_shape_functions(self):
        """Evaluate through ``RKPM2D`` and populate historical attributes."""
        model = ComputationalModel(nodes=self.nodes, nodal_weights=self.vol)
        result = self._standalone_approximation().evaluate(model)
        self.rkpm_approximation_data = result
        self.rkpm_exponents = list(result.exponents)
        self.rkpm_supports = list(result.supports)
        self.rkpm_shape = list(result.values)
        self.rkpm_gradient = list(result.gradients)
        self.rkpm_hessian = list(result.hessians)
        self.rkpm_implicit_gradient = list(result.implicit_gradients)
        self.rkpm_moment_condition = result.moment_condition.copy()
        diagnostics = result.diagnostics
        self.rkpm_partition_error = diagnostics.partition
        self.rkpm_linear_reproduction_error = diagnostics.linear
        self.rkpm_gradient_reproduction_error = diagnostics.gradient
        self.rkpm_implicit_gradient_reproduction_error = (
            diagnostics.implicit_gradient)
        self.rkpm_implicit_constant_gradient_error = (
            diagnostics.implicit_constant_gradient)
        self.rkpm_constant_hessian_reproduction_error = (
            diagnostics.constant_hessian)
        self.rkpm_linear_hessian_reproduction_error = diagnostics.linear_hessian
        self.rkpm_hessian_symmetry_error = diagnostics.hessian_symmetry
