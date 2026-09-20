"""Finite-strain kinematics shared by the V1 plasticity path."""

from .kinematics import deformation_gradients, embed_plane_strain

__all__ = ["deformation_gradients", "embed_plane_strain"]
