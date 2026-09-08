"""Complete polynomial bases used by RKPM correction functions."""

from __future__ import annotations

import numpy as np


def monomial_exponents_nd(
        order: int, dimension: int) -> tuple[tuple[int, ...], ...]:
    """Return complete-monomial exponents through ``order`` in ``dimension``.

    Terms are grouped by total degree. Within one degree, powers of the first
    coordinate descend first, matching the conventional RKPM basis ordering.
    """
    if order < 0:
        raise ValueError("polynomial order must be non-negative")
    if dimension < 1:
        raise ValueError("polynomial dimension must be positive")

    def degree_terms(degree: int, dim: int):
        if dim == 1:
            return ((degree,),)
        return tuple(
            (power,)+tail
            for power in range(degree, -1, -1)
            for tail in degree_terms(degree-power, dim-1))

    return tuple(
        powers
        for degree in range(order+1)
        for powers in degree_terms(degree, dimension))


def monomial_exponents(order: int) -> tuple[tuple[int, int], ...]:
    """Return 2-D complete-monomial exponents ordered by total degree."""
    return monomial_exponents_nd(order, 2)


def evaluate_basis_nd(
        r: np.ndarray,
        exponents: tuple[tuple[int, ...], ...],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Evaluate ``p(X-x)``, ``\nabla_x p`` and ``\nabla_x^2 p``.

    Since ``r = X-x``, every first derivative carries a minus sign while
    second derivatives are positive. The explicit loops keep that convention
    visible and avoid special treatment of zero coordinates.
    """
    r = np.asarray(r, dtype=float)
    if r.ndim != 2:
        raise ValueError("relative positions must be a rank-two array")
    dim = r.shape[1]
    if any(len(powers) != dim for powers in exponents):
        raise ValueError("basis exponents and relative positions disagree")
    n_I = r.shape[0]
    n_p = len(exponents)
    p = np.ones((n_I, n_p))
    dp = np.zeros((n_I, n_p, dim))
    ddp = np.zeros((n_I, n_p, dim, dim))
    for col, powers in enumerate(exponents):
        for axis, power in enumerate(powers):
            p[:, col] *= r[:, axis]**power
        for a, power_a in enumerate(powers):
            if power_a:
                term = -power_a*np.ones(n_I)
                for axis, power in enumerate(powers):
                    term *= r[:, axis]**(power-int(axis == a))
                dp[:, col, a] = term
            for b, power_b in enumerate(powers):
                if a == b:
                    if power_a < 2:
                        continue
                    factor = power_a*(power_a-1)
                else:
                    if not power_a or not power_b:
                        continue
                    factor = power_a*power_b
                term = factor*np.ones(n_I)
                for axis, power in enumerate(powers):
                    term *= r[:, axis]**(
                        power-int(axis == a)-int(axis == b))
                ddp[:, col, a, b] = term
    return p, dp, ddp


def evaluate_basis(
        relative_position: np.ndarray,
        exponents: tuple[tuple[int, int], ...],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return complete basis values, gradients and Hessians in 2-D."""
    return evaluate_basis_nd(relative_position, exponents)
