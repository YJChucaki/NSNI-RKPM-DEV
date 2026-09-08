"""Reproduction (completeness) checks for the 3-D RKPM shape functions.

Corrected RKPM with a complete monomial basis of degree ``order`` enforces
the pointwise identities (partition of unity, linear/quadratic reproduction,
and their first/second-derivative analogues)

    sum_I phi_I(x) p(X_I) = p(x)
    sum_I grad phi_I(x) p(X_I) = grad p(x)
    sum_I hess phi_I(x) p(X_I) = hess p(x)

for every basis monomial ``p`` and every evaluation point ``x`` where the
moment matrix is invertible.  Errors are therefore pure roundoff scaled by
``cond(M)``: machine precision in the interior, growing mildly at
corners/edges for an order-2 basis (``cond(M) ~ 1e6``), never O(1).
These identities are the strongest available check of the *analytic*
gradient/Hessian differentiation inside ``RKPM3D._shape_at``: any sign or
chain-rule mistake in ``dM``/``ddM`` breaks them at O(1) level.
"""

from __future__ import annotations

import unittest

import numpy as np

from approximation.meshfree import RKPM3D, RKPM3DOptions
from preprocessing import build_model, create_structured_box

DOMAIN = (np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0]))
INTERVALS = (8, 8, 8)
PERTURB = 0.1  # perturbation amplitude, in units of h


def _monomial_value(powers, x):
    value = 1.0
    for axis, power in enumerate(powers):
        if power:
            value *= x[axis]**power
    return value


def _monomial_gradient(powers, x):
    gradient = np.zeros(3)
    for axis, power in enumerate(powers):
        if not power:
            continue
        term = power*x[axis]**(power-1)
        for other_axis, other_power in enumerate(powers):
            if other_axis != axis and other_power:
                term *= x[other_axis]**other_power
        gradient[axis] = term
    return gradient


def _monomial_hessian(powers, x):
    hessian = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            if powers[a] == 0 or powers[b] == 0:
                continue
            if a == b:
                if powers[a] < 2:
                    continue
                factor = powers[a]*(powers[a]-1)
            else:
                factor = powers[a]*powers[b]
            term = factor
            for c, other in enumerate(powers):
                term *= x[c]**(other-(c == a)-(c == b))
            hessian[a, b] = term
    return hessian


def _monomial_matrix(coordinates, exponents):
    """coordinates: (n, 3) -> M[n, k] = monomial_k(coordinates)."""
    matrix = np.ones((coordinates.shape[0], len(exponents)))
    for column, powers in enumerate(exponents):
        for axis, power in enumerate(powers):
            if power:
                matrix[:, column] *= coordinates[:, axis]**power
    return matrix


def measure_reproduction(data, X):
    """Independently measure reproduction errors of the returned shapes."""
    exponents = data.exponents
    value_error = np.zeros(len(exponents))
    gradient_error = np.zeros(len(exponents))
    hessian_error = np.zeros(len(exponents))
    symmetry_error = 0.0
    for point, x in enumerate(data.evaluation_points):
        support = data.supports[point]
        shapes = data.values[point]
        gradients = data.gradients[point]
        hessians = data.hessians[point]
        monomials = _monomial_matrix(X[support], exponents)
        targets = np.array([_monomial_value(e, x) for e in exponents])
        value_error = np.maximum(
            value_error, np.abs(monomials.T @ shapes-targets))
        gradient_targets = np.array([
            _monomial_gradient(e, x) for e in exponents])
        gradient_error = np.maximum(
            gradient_error,
            np.abs(monomials.T @ gradients-gradient_targets).max(axis=1))
        hessian_targets = np.array([
            _monomial_hessian(e, x) for e in exponents])
        hessian_error = np.maximum(
            hessian_error,
            np.abs(np.einsum("ik,iab->kab", monomials, hessians)
                   - hessian_targets).reshape(len(exponents), -1).max(axis=1))
        symmetry_error = max(
            symmetry_error,
            float(np.max(np.abs(
                hessians-hessians.transpose(0, 2, 1)))))
    return {
        "value": float(np.max(value_error)),
        "gradient": float(np.max(gradient_error)),
        "hessian": float(np.max(hessian_error)),
        "symmetry": symmetry_error,
        "condition": float(np.max(data.moment_condition)),
    }


class TestRKPM3DReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lower, cls.upper = DOMAIN
        cls.disc = create_structured_box(cls.lower, cls.upper, INTERVALS)
        cls.X = cls.disc.geometry.points
        cls.h = float(np.min(cls.disc.spacing))
        cls.model = build_model(
            cls.disc.geometry,
            nodal_weights=cls.disc.particle_weights,
            integration_data=cls.disc.integration,
        )
        generator = np.random.default_rng(7)
        perturbed = cls.X + generator.uniform(
            -PERTURB*cls.h, PERTURB*cls.h, cls.X.shape)
        cls.perturbed_model = build_model(
            cls.disc.geometry.__class__(
                perturbed, dict(cls.disc.geometry.point_sets)),
            nodal_weights=cls.disc.particle_weights,
            integration_data=cls.disc.integration,
        )

    def _evaluate(self, order, model, points=None, horizon_factor=None):
        if horizon_factor is None:
            horizon_factor = 1.7 if order == 1 else 2.1
        approximation = RKPM3D(
            RKPM3DOptions(horizon=horizon_factor*self.h, order=order))
        return approximation.evaluate(model, points)

    def _assert_reproduction(
            self, data, X, *, value, gradient, hessian, symmetry,
            condition=None, label=""):
        measured = measure_reproduction(data, X)
        prefix = f"{label}: " if label else ""
        self.assertLess(
            measured["value"], value,
            prefix + f"value reproduction error {measured['value']:.3e}")
        self.assertLess(
            measured["gradient"], gradient,
            prefix + f"gradient reproduction error {measured['gradient']:.3e}")
        self.assertLess(
            measured["hessian"], hessian,
            prefix + f"Hessian reproduction error {measured['hessian']:.3e}")
        self.assertLess(
            measured["symmetry"], symmetry,
            prefix + f"Hessian symmetry error {measured['symmetry']:.3e}")
        if condition is not None:
            self.assertLess(
                measured["condition"], condition,
                prefix + f"max cond(M) {measured['condition']:.3e}")

    def test_order1_uniform_all_nodes(self):
        data = self._evaluate(1, self.model)
        self._assert_reproduction(
            data, self.X, value=1.0e-12, gradient=1.0e-11,
            hessian=1.0e-11, symmetry=1.0e-12, condition=1.0e5,
            label="order-1 uniform, all nodes")

    def test_order1_uniform_off_grid_interior(self):
        generator = np.random.default_rng(11)
        points = np.column_stack([
            generator.uniform(-0.6, 0.6, 40) for _ in range(3)])
        data = self._evaluate(1, self.model, points)
        self._assert_reproduction(
            data, self.X, value=1.0e-12, gradient=1.0e-11,
            hessian=1.0e-11, symmetry=1.0e-12, condition=1.0e5,
            label="order-1 uniform, off-grid interior")

    def test_order1_perturbed_all_nodes(self):
        data = self._evaluate(1, self.perturbed_model)
        self._assert_reproduction(
            data, self.perturbed_model.nodes, value=1.0e-12,
            gradient=1.0e-11, hessian=1.0e-11, symmetry=1.0e-12,
            condition=1.0e5,
            label="order-1 perturbed, all nodes")

    def test_order2_uniform_all_nodes(self):
        data = self._evaluate(2, self.model)
        self._assert_reproduction(
            data, self.X, value=1.0e-10, gradient=1.0e-9,
            hessian=1.0e-6, symmetry=1.0e-9, condition=1.0e8,
            label="order-2 uniform, all nodes (corners ill-conditioned)")

    def test_order2_uniform_interior_and_off_grid(self):
        generator = np.random.default_rng(13)
        off_grid = np.column_stack([
            generator.uniform(-0.5, 0.5, 30) for _ in range(3)])
        data = self._evaluate(2, self.model, off_grid)
        self._assert_reproduction(
            data, self.X, value=1.0e-11, gradient=1.0e-11,
            hessian=1.0e-10, symmetry=1.0e-11, condition=1.0e7,
            label="order-2 uniform, off-grid interior")

    def test_order2_perturbed_interior(self):
        points = self.perturbed_model.nodes
        horizon = 2.1*self.h
        # Only points whose support ball stays inside the particle cloud.
        interior = np.all(
            (points >= -1.0+horizon) & (points <= 1.0-horizon), axis=1)
        self.assertGreater(int(interior.sum()), 10)
        data = self._evaluate(2, self.perturbed_model, points[interior])
        self._assert_reproduction(
            data, self.perturbed_model.nodes, value=1.0e-11,
            gradient=1.0e-11, hessian=1.0e-10, symmetry=1.0e-11,
            condition=1.0e7,
            label="order-2 perturbed, interior nodes")

    def test_module_diagnostics_match_independent_measurement(self):
        for order in (1, 2):
            data = self._evaluate(order, self.model)
            measured = measure_reproduction(data, self.X)
            diagnostics = data.diagnostics
            # partition / linear / gradient / constant hessian /
            # linear hessian / hessian symmetry diagnostics fields.
            self.assertAlmostEqual(
                diagnostics.partition, measured["value"], delta=1.0e-12)
            self.assertAlmostEqual(
                diagnostics.gradient, measured["gradient"], delta=1.0e-11)


if __name__ == "__main__":
    unittest.main()
