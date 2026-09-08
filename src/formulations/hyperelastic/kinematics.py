"""Total-Lagrangian finite-deformation kinematics.

All quantities are measured with respect to the reference configuration
X (capital indices A, B denote material directions).  Given the RKPM
displacement coefficients ``d_I`` (not interpolatory nodal values) and the
precomputed reference shape-function gradients ``Grad(N_I)``:

.. math::

   F = I + \\sum_I d_I \\otimes \\operatorname{Grad} N_I,  \\qquad
   F_{,A} = \\sum_I d_I \\otimes \\operatorname{Grad}\\operatorname{Grad} N_I,
   \\qquad
   E = \\frac{1}{2}\\left(F^T F - I\\right).

``E`` is the Green--Lagrange strain and ``F_{,A}`` is its reference
derivative, which enters the Taylor stabilization term.
"""

from __future__ import annotations

import numpy as np


def deformation_gradient(
        u: np.ndarray, grad_φ_I: np.ndarray) -> np.ndarray:
    """Compute ``F = I + sum_I d_I (x) Grad(N_I)`` at one point.

    With ``coefficients[I, i] = d_I^i`` and ``gradients[I, A] = N_I,A`` the
    result is ``F[i, A] = delta_iA + sum_I d_I^i N_I,A``.
    """
    u = np.asarray(u, dtype=float)
    grad_φ_I = np.asarray(grad_φ_I, dtype=float)
    if u.ndim != 2 or grad_φ_I.ndim != 2:
        raise ValueError("coefficients and gradients must be rank-two arrays")
    if u.shape != grad_φ_I.shape:
        raise ValueError("coefficients and gradients must have the same shape")
    dim = u.shape[1]
    if dim not in (2, 3):
        raise ValueError("only two- and three-dimensional kinematics are supported")
    return np.eye(dim)+u.T @ grad_φ_I


def deformation_gradient_gradient(
        u: np.ndarray, hess_φ_I: np.ndarray) -> np.ndarray:
    """Compute ``F_,a``; output axes are ``[a, i, A]``.

    ``F_,a[i, A] = sum_I d_I^i N_I,Aa`` -- the reference gradient of the
    deformation gradient, needed by the Taylor stabilization of the
    node-based (direct nodal) integration.
    """
    u = np.asarray(u, dtype=float)
    hess_φ_I = np.asarray(hess_φ_I, dtype=float)
    if u.ndim != 2 or hess_φ_I.ndim != 3:
        raise ValueError("coefficients must be rank two and Hessians rank three")
    n_I, dim = u.shape
    if hess_φ_I.shape != (n_I, dim, dim):
        raise ValueError("Hessians must have shape (support, dim, dim)")
    # Fgrad[a, i, A] = sum_I d[I, i] N[I, A a]
    return np.einsum("Ii,IAa->aiA", u, hess_φ_I)


def embed_plane_strain(tensor_2d: np.ndarray, out_of_plane: float = 1.0) -> np.ndarray:
    """Embed a 2-D deformation-gradient-like tensor in plane strain.

    Plane strain sets ``F33 = 1`` (no stretch along the out-of-plane
    direction) and all out-of-plane shears to zero, so the 3x3
    deformation gradient is block-diagonal with ``[F2d, 0; 0, 1]``.
    """
    tensor = np.asarray(tensor_2d, dtype=float)
    if tensor.shape != (2, 2):
        raise ValueError("plane-strain tensor must have shape (2, 2)")
    result = np.zeros((3, 3))
    result[:2, :2] = tensor
    result[2, 2] = out_of_plane
    return result


def green_lagrange_strain(F: np.ndarray) -> np.ndarray:
    """Green--Lagrange strain ``E = 0.5*(F^T F - I)``.

    ``F^T F = C`` is the right Cauchy--Green deformation tensor, so
    ``E = (C - I)/2``.
    """
    F = np.asarray(F, dtype=float)
    if F.shape not in ((2, 2), (3, 3)):
        raise ValueError("deformation gradient must be square with dimension 2 or 3")
    return 0.5*(F.T @ F-np.eye(F.shape[0]))


def green_lagrange_strain_gradient(
        F: np.ndarray, grad_F: np.ndarray) -> np.ndarray:
    """Compute ``E_,a = sym(F.T F_,a)`` for all reference directions.

    Differentiating ``E = (F^T F - I)/2`` with respect to the material
    coordinate ``X_a`` gives ``E_,a = sym(F^T F_,a)``; this derivative is
    required by the stress-gradient part of the stabilization.
    """
    F = np.asarray(F, dtype=float)
    grad_F = np.asarray(grad_F, dtype=float)
    dim = F.shape[0]
    if F.shape != (dim, dim):
        raise ValueError("deformation gradient must be square")
    if grad_F.shape != (dim, dim, dim):
        raise ValueError("F derivatives must have shape (dim, dim, dim)")
    grad_E_GL = np.empty_like(grad_F)
    for a in range(dim):
        A = F.T @ grad_F[a]
        grad_E_GL[a] = 0.5*(A+A.T)
    return grad_E_GL


def b_green_3d(F: np.ndarray, grad_φ_I: np.ndarray) -> np.ndarray:
    """Return the 6-by-3 Green-Lagrange strain-displacement block.

    For one shape function ``N_I`` with ``g = Grad N_I`` and displacement
    ``delta d``, the strain variation is ``delta E = B_I * delta d`` where
    ``B_I`` (a 6x3 matrix) reads, with ``F[:,k]`` the k-th column of F:

    ``delta E_ij = sym(F_iA g_A delta d_j)``, i.e. for
    ``delta d = e_k``: ``delta E = sym(F^T ... )`` expanded as

    ``[ F^T g1 e1, F^T g2 e2, F^T g3 e3, ... ]`` in engineering Voigt
    order ``[11, 22, 33, 2*12, 2*23, 2*13]``.
    """
    F = np.asarray(F, dtype=float)
    grad_φ_I = np.asarray(grad_φ_I, dtype=float)
    if F.shape != (3, 3) or grad_φ_I.shape != (3,):
        raise ValueError("B_green_3d expects F(3,3) and gradient(3,)")
    g1, g2, g3 = grad_φ_I
    # Each row is one engineering-strain component of sym(F^T (e_k (x) g)).
    return np.array([
        g1*F[:, 0],
        g2*F[:, 1],
        g3*F[:, 2],
        g2*F[:, 0]+g1*F[:, 1],
        g3*F[:, 1]+g2*F[:, 2],
        g3*F[:, 0]+g1*F[:, 2],
    ])


def b_green_plane_strain(
        F: np.ndarray, grad_φ_I: np.ndarray) -> np.ndarray:
    """Return the active [11,22,12] plane-strain 3-by-2 block.

    Same construction as :func:`b_green_3d` restricted to the in-plane
    components ``[11, 22, 2*12]`` and the two in-plane displacement
    directions.
    """
    F = np.asarray(F, dtype=float)
    grad_φ_I = np.asarray(grad_φ_I, dtype=float)
    if F.shape != (2, 2) or grad_φ_I.shape != (2,):
        raise ValueError("plane-strain B expects F(2,2) and gradient(2,)")
    g1, g2 = grad_φ_I
    return np.array([
        g1*F[:, 0],
        g2*F[:, 1],
        g2*F[:, 0]+g1*F[:, 1],
    ])
