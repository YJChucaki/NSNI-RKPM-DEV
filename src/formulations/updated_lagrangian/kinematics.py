"""Spatial kinematics used by the updated-Lagrangian weak form.

In the updated-Lagrangian formulation all quantities are pushed forward to
the current configuration.  With ``F`` the deformation gradient, the spatial
(``current``) gradient of shape function ``N_I`` is

.. math::

   g_I = \\nabla N_I \\, F^{-1},

and its material gradient (reference derivative of the spatial gradient) is

.. math::

   g_{I,a} = F^{-T}\\left(\\nabla(\\nabla N_I)_a - F_{,a}^T\\, g_I\\right),

obtained by differentiating ``g_I = F^{-T} G_I``.  These enter the spatial
test function ``A`` and its derivative ``A_,a`` of the stabilized weak form.
"""

from __future__ import annotations

import numpy as np


def embed_plane_strain(tensor_2d: np.ndarray, identity_out_of_plane: bool) -> np.ndarray:
    """Embed a 2x2 tensor into a 3x3 tensor for plane strain.

    ``identity_out_of_plane=True`` sets ``F33 = 1`` (plane strain keeps the
    out-of-plane direction undeformed); otherwise the third diagonal entry is
    left at zero (used for derivative tensors, where the out-of-plane
    component is genuinely zero).
    """
    value = np.asarray(tensor_2d, dtype=float)
    if value.shape != (2, 2):
        raise ValueError("plane-strain tensor must be 2-by-2")
    result = np.zeros((3, 3))
    result[:2, :2] = value
    if identity_out_of_plane:
        result[2, 2] = 1.0
    return result


def deviatoric(tensor: np.ndarray) -> np.ndarray:
    """Deviatoric projection ``dev(T) = T - tr(T)/3 * I``.

    Used to build the deviatoric test-function channel ``A_dev`` of the
    NSRKPMDEV stabilization (pure volumetric modes are left unstabilized).
    """
    value = np.asarray(tensor, dtype=float)
    if value.ndim < 2 or value.shape[-2:] != (3, 3):
        raise ValueError(
            "deviatoric projection expects one or more 3-by-3 tensors")
    trace = np.trace(value, axis1=-2, axis2=-1)
    return value-trace[..., None, None]*np.eye(3)/3.0


def deformation_kinematics(
        u: np.ndarray, grad_φ_I: np.ndarray,
        hess_φ_I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 3-D ``F`` and material derivatives for 2-D/3-D fields.

    ``F = I + sum_I d_I (x) Grad(N_I)`` and
    ``F_,a = sum_I d_I (x) (N_I),Aa`` (axes ``[a, i, A]``); plane strain is
    embedded with ``F33 = 1``.
    """
    u = np.asarray(u, dtype=float)
    grad_φ_I = np.asarray(grad_φ_I, dtype=float)
    hess_φ_I = np.asarray(hess_φ_I, dtype=float)
    if u.shape != grad_φ_I.shape or u.ndim != 2:
        raise ValueError("coefficients and gradients must have equal rank-2 shapes")
    dim = u.shape[1]
    if dim not in (2, 3):
        raise ValueError("only two- and three-dimensional kinematics are supported")
    if hess_φ_I.shape != (u.shape[0], dim, dim):
        raise ValueError(
            "hessians must have shape (support, dimension, dimension)")
    F_small = np.eye(dim)+u.T @ grad_φ_I
    grad_F_small = np.einsum("Ii,IAa->aiA", u, hess_φ_I)
    if dim == 3:
        return F_small, grad_F_small
    # The einsum result axes are [a, i, A]; embed plane strain in 3-D.
    F = embed_plane_strain(F_small, True)
    grad_F = np.zeros((dim, 3, 3))
    grad_F[:, :dim, :dim] = grad_F_small
    return F, grad_F


def spatial_shape_kinematics(
        F: np.ndarray, grad_F: np.ndarray,
        grad_φ_I: np.ndarray, hess_φ_I: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Return current gradients ``g_I`` and material gradients ``g_I,a``.

    Implements the formulas of the module docstring:

    ``g_I = G_I F^-1`` and
    ``g_I,a = F^-T (G_I,a - F,a^T g_I)``.
    """
    grad_φ_I = np.asarray(grad_φ_I, dtype=float)
    hess_φ_I = np.asarray(hess_φ_I, dtype=float)
    if grad_φ_I.ndim != 2 or grad_φ_I.shape[1] not in (2, 3):
        raise ValueError("gradients must have shape (support, 2) or (support, 3)")
    dim = grad_φ_I.shape[1]
    if hess_φ_I.shape != (grad_φ_I.shape[0], dim, dim):
        raise ValueError("hessians have an incompatible shape")
    if F.shape != (3, 3):
        raise ValueError("deformation must be 3-by-3")
    if grad_F.shape != (dim, 3, 3):
        raise ValueError("deformation derivatives have an incompatible shape")
    F_inv_T = np.linalg.inv(F).T
    n_I = grad_φ_I.shape[0]
    G_I = np.zeros((n_I, 3))
    G_I[:, :dim] = grad_φ_I
    grad_φ_I_cur = G_I @ np.linalg.inv(F)
    grad2_φ_I_cur = np.zeros((n_I, dim, 3))
    for a in range(dim):
        G_Ia = np.zeros((n_I, 3))
        G_Ia[:, :dim] = hess_φ_I[:, :, a]
        for I in range(n_I):
            grad2_φ_I_cur[I, a] = (
                F_inv_T @ G_Ia[I]
                - F_inv_T @ grad_F[a].T @ grad_φ_I_cur[I])
    return grad_φ_I_cur, grad2_φ_I_cur
