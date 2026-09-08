"""Engineering-strain Voigt conventions shared by all formulations.

Voigt ordering
--------------
Three-dimensional tensors are stored as six-vectors:

* strain  (engineering shear): ``[E11, E22, E33, 2*E12, 2*E23, 2*E13]``
* stress  (work-conjugate)   : ``[S11, S22, S33, S12,  S23,  S13 ]``

The factor of two on the shear strain keeps the scalar product
``S_hat^T * e_hat = S : E`` (double contraction), so the Voigt pair is
work-conjugate and the 6x6 tangent ``dS_hat/dE_hat`` needs no correction
factor.  Under plane strain the active components ``[11, 22, 12]`` are the
Voigt indices ``[0, 1, 3]``.
"""

from __future__ import annotations

import numpy as np


# [11, 22, 33, 12, 23, 13] in the three-dimensional convention below.
PLANE_STRAIN_ACTIVE = np.array([0, 1, 3], dtype=int)


def _symmetric_tensor(value: np.ndarray, name: str) -> np.ndarray:
    tensor = np.asarray(value, dtype=float)
    if tensor.shape != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3)")
    if not np.allclose(tensor, tensor.T, rtol=1.0e-12, atol=1.0e-14):
        raise ValueError(f"{name} must be symmetric")
    return tensor


def strain_to_voigt(strain: np.ndarray) -> np.ndarray:
    """Map a symmetric strain tensor to engineering-strain Voigt form.

    ``[E11, E22, E33, 2*E12, 2*E23, 2*E13]`` -- the engineering shear
    components carry the factor two so that ``S_hat.T @ e_hat == S : E``.
    """
    strain = _symmetric_tensor(strain, "strain")
    return np.array([
        strain[0, 0], strain[1, 1], strain[2, 2],
        2.0*strain[0, 1], 2.0*strain[1, 2], 2.0*strain[0, 2],
    ])


def stress_to_voigt(stress: np.ndarray) -> np.ndarray:
    """Map a symmetric stress tensor to work-conjugate Voigt form.

    ``[S11, S22, S33, S12, S23, S13]`` -- no factor two, because the
    physical shear stress components are the true tensor components.
    """
    stress = _symmetric_tensor(stress, "stress")
    return np.array([
        stress[0, 0], stress[1, 1], stress[2, 2],
        stress[0, 1], stress[1, 2], stress[0, 2],
    ])


def strain_from_voigt(vector: np.ndarray) -> np.ndarray:
    """Recover a strain tensor from six engineering strain components.

    The off-diagonal entries are halved: ``E12 = vec[3] / 2`` because
    ``vec[3]`` stored ``2*E12``.
    """
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (6,):
        raise ValueError("engineering strain vector must have shape (6,)")
    return np.array([
        [vector[0], 0.5*vector[3], 0.5*vector[5]],
        [0.5*vector[3], vector[1], 0.5*vector[4]],
        [0.5*vector[5], 0.5*vector[4], vector[2]],
    ])


def stress_from_voigt(vector: np.ndarray) -> np.ndarray:
    """Recover a symmetric stress tensor from six stress components."""
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (6,):
        raise ValueError("stress vector must have shape (6,)")
    return np.array([
        [vector[0], vector[3], vector[5]],
        [vector[3], vector[1], vector[4]],
        [vector[5], vector[4], vector[2]],
    ])


def engineering_strain_basis(component: int) -> np.ndarray:
    """Return the tensor produced by one unit engineering strain component.

    Used to probe the material tangent: column ``component`` of
    ``dS_hat/dE_hat`` is obtained by perturbing ``e_hat`` along this basis
    vector and contracting the resulting stress increment.
    """
    if component < 0 or component >= 6:
        raise ValueError("engineering strain component must be in [0, 5]")
    vector = np.zeros(6)
    vector[component] = 1.0
    return strain_from_voigt(vector)
