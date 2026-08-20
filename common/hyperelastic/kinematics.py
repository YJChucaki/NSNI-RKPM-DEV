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
        displacement_coefficients: np.ndarray,
        shape_gradients: np.ndarray) -> np.ndarray:
    """Compute ``F = I + sum_I d_I (x) Grad(N_I)`` at one point.

    With ``coefficients[I, i] = d_I^i`` and ``gradients[I, A] = N_I,A`` the
    result is ``F[i, A] = delta_iA + sum_I d_I^i N_I,A``.
    """
    coefficients = np.asarray(displacement_coefficients, dtype=float)
    gradients = np.asarray(shape_gradients, dtype=float)
    if coefficients.ndim != 2 or gradients.ndim != 2:
        raise ValueError("coefficients and gradients must be rank-two arrays")
    if coefficients.shape != gradients.shape:
        raise ValueError("coefficients and gradients must have the same shape")
    dimension = coefficients.shape[1]
    if dimension not in (2, 3):
        raise ValueError("only two- and three-dimensional kinematics are supported")
    return np.eye(dimension)+coefficients.T @ gradients


def deformation_gradient_gradient(
        displacement_coefficients: np.ndarray,
        shape_hessians: np.ndarray) -> np.ndarray:
    """Compute ``F_,a``; output axes are ``[a, i, A]``.

    ``F_,a[i, A] = sum_I d_I^i N_I,Aa`` -- the reference gradient of the
    deformation gradient, needed by the Taylor stabilization of the
    node-based (direct nodal) integration.
    """
    coefficients = np.asarray(displacement_coefficients, dtype=float)
    hessians = np.asarray(shape_hessians, dtype=float)
    if coefficients.ndim != 2 or hessians.ndim != 3:
        raise ValueError("coefficients must be rank two and Hessians rank three")
    support_size, dimension = coefficients.shape
    if hessians.shape != (support_size, dimension, dimension):
        raise ValueError("Hessians must have shape (support, dim, dim)")
    # Fgrad[a, i, A] = sum_I d[I, i] N[I, A a]
    return np.einsum("Ii,IAa->aiA", coefficients, hessians)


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


def green_lagrange_strain(deformation: np.ndarray) -> np.ndarray:
    """Green--Lagrange strain ``E = 0.5*(F^T F - I)``.

    ``F^T F = C`` is the right Cauchy--Green deformation tensor, so
    ``E = (C - I)/2``.
    """
    deformation = np.asarray(deformation, dtype=float)
    if deformation.shape not in ((2, 2), (3, 3)):
        raise ValueError("deformation gradient must be square with dimension 2 or 3")
    return 0.5*(deformation.T @ deformation-np.eye(deformation.shape[0]))


def green_lagrange_strain_gradient(
        deformation: np.ndarray,
        deformation_gradient_derivatives: np.ndarray) -> np.ndarray:
    """Compute ``E_,a = sym(F.T F_,a)`` for all reference directions.

    Differentiating ``E = (F^T F - I)/2`` with respect to the material
    coordinate ``X_a`` gives ``E_,a = sym(F^T F_,a)``; this derivative is
    required by the stress-gradient part of the stabilization.
    """
    deformation = np.asarray(deformation, dtype=float)
    derivatives = np.asarray(deformation_gradient_derivatives, dtype=float)
    dimension = deformation.shape[0]
    if deformation.shape != (dimension, dimension):
        raise ValueError("deformation gradient must be square")
    if derivatives.shape != (dimension, dimension, dimension):
        raise ValueError("F derivatives must have shape (dim, dim, dim)")
    result = np.empty_like(derivatives)
    for direction in range(dimension):
        product = deformation.T @ derivatives[direction]
        result[direction] = 0.5*(product+product.T)
    return result


def b_green_3d(deformation: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Return the 6-by-3 Green-Lagrange strain-displacement block.

    For one shape function ``N_I`` with ``g = Grad N_I`` and displacement
    ``delta d``, the strain variation is ``delta E = B_I * delta d`` where
    ``B_I`` (a 6x3 matrix) reads, with ``F[:,k]`` the k-th column of F:

    ``delta E_ij = sym(F_iA g_A delta d_j)``, i.e. for
    ``delta d = e_k``: ``delta E = sym(F^T ... )`` expanded as

    ``[ F^T g1 e1, F^T g2 e2, F^T g3 e3, ... ]`` in engineering Voigt
    order ``[11, 22, 33, 2*12, 2*23, 2*13]``.
    """
    deformation = np.asarray(deformation, dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    if deformation.shape != (3, 3) or gradient.shape != (3,):
        raise ValueError("B_green_3d expects F(3,3) and gradient(3,)")
    g1, g2, g3 = gradient
    # Each row is one engineering-strain component of sym(F^T (e_k (x) g)).
    return np.array([
        g1*deformation[:, 0],
        g2*deformation[:, 1],
        g3*deformation[:, 2],
        g2*deformation[:, 0]+g1*deformation[:, 1],
        g3*deformation[:, 1]+g2*deformation[:, 2],
        g3*deformation[:, 0]+g1*deformation[:, 2],
    ])


def b_green_plane_strain(
        deformation_2d: np.ndarray,
        gradient_2d: np.ndarray) -> np.ndarray:
    """Return the active [11,22,12] plane-strain 3-by-2 block.

    Same construction as :func:`b_green_3d` restricted to the in-plane
    components ``[11, 22, 2*12]`` and the two in-plane displacement
    directions.
    """
    deformation = np.asarray(deformation_2d, dtype=float)
    gradient = np.asarray(gradient_2d, dtype=float)
    if deformation.shape != (2, 2) or gradient.shape != (2,):
        raise ValueError("plane-strain B expects F(2,2) and gradient(2,)")
    g1, g2 = gradient
    return np.array([
        g1*deformation[:, 0],
        g2*deformation[:, 1],
        g2*deformation[:, 0]+g1*deformation[:, 1],
    ])
