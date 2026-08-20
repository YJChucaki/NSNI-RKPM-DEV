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
        coefficients: np.ndarray, gradients: np.ndarray,
        hessians: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 3-D ``F`` and material derivatives for 2-D/3-D fields.

    ``F = I + sum_I d_I (x) Grad(N_I)`` and
    ``F_,a = sum_I d_I (x) (N_I),Aa`` (axes ``[a, i, A]``); plane strain is
    embedded with ``F33 = 1``.
    """
    values = np.asarray(coefficients, dtype=float)
    gradient = np.asarray(gradients, dtype=float)
    hessian = np.asarray(hessians, dtype=float)
    if values.shape != gradient.shape or values.ndim != 2:
        raise ValueError("coefficients and gradients must have equal rank-2 shapes")
    dimension = values.shape[1]
    if dimension not in (2, 3):
        raise ValueError("only two- and three-dimensional kinematics are supported")
    if hessian.shape != (values.shape[0], dimension, dimension):
        raise ValueError(
            "hessians must have shape (support, dimension, dimension)")
    deformation_small = np.eye(dimension)+values.T @ gradient
    derivatives_small = np.einsum("Ii,IAa->aiA", values, hessian)
    if dimension == 3:
        return deformation_small, derivatives_small
    # The einsum result axes are [a, i, A]; embed plane strain in 3-D.
    deformation = embed_plane_strain(deformation_small, True)
    derivatives = np.zeros((dimension, 3, 3))
    derivatives[:, :dimension, :dimension] = derivatives_small
    return deformation, derivatives


def spatial_shape_kinematics(
        deformation: np.ndarray, deformation_derivatives: np.ndarray,
        gradients: np.ndarray, hessians: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return current gradients ``g_I`` and material gradients ``g_I,a``.

    Implements the formulas of the module docstring:

    ``g_I = G_I F^-1`` and
    ``g_I,a = F^-T (G_I,a - F,a^T g_I)``.
    """
    gradient = np.asarray(gradients, dtype=float)
    hessian = np.asarray(hessians, dtype=float)
    if gradient.ndim != 2 or gradient.shape[1] not in (2, 3):
        raise ValueError("gradients must have shape (support, 2) or (support, 3)")
    dimension = gradient.shape[1]
    if hessian.shape != (gradient.shape[0], dimension, dimension):
        raise ValueError("hessians have an incompatible shape")
    if deformation.shape != (3, 3):
        raise ValueError("deformation must be 3-by-3")
    if deformation_derivatives.shape != (dimension, 3, 3):
        raise ValueError("deformation derivatives have an incompatible shape")
    inverse_transpose = np.linalg.inv(deformation).T
    support_size = gradient.shape[0]
    reference_gradients = np.zeros((support_size, 3))
    reference_gradients[:, :dimension] = gradient
    spatial_gradients = reference_gradients @ np.linalg.inv(deformation)
    spatial_gradient_derivatives = np.zeros((support_size, dimension, 3))
    for direction in range(dimension):
        reference_hessian = np.zeros((support_size, 3))
        reference_hessian[:, :dimension] = hessian[:, :, direction]
        for particle in range(support_size):
            spatial_gradient_derivatives[particle, direction] = (
                inverse_transpose @ reference_hessian[particle]
                - inverse_transpose @ deformation_derivatives[direction].T
                @ spatial_gradients[particle])
    return spatial_gradients, spatial_gradient_derivatives
