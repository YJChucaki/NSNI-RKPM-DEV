"""Reference-form integration-point contributions shared by FEM and RKPM."""
import numpy as np


def reference_internal_force(B, stress, weight):
    """Work-conjugate hyperelastic internal force at one integration point."""
    return weight*(B.T @ stress)


def reference_tangent(B, tangent, gradients, stress_tensor, weight):
    """Material plus geometric tangent, valid in 2-D and 3-D."""
    dimension = gradients.shape[1]
    geometric = np.kron(gradients @ stress_tensor @ gradients.T, np.eye(dimension))
    return weight*(B.T @ tangent @ B+geometric)
