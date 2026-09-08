"""Core data structures and tensor conventions."""

from .conditions import BoundaryCondition, DirichletCondition
from .loads import BodyForce, Load
from .model import ComputationalModel
from .tensor import (
    PLANE_STRAIN_ACTIVE,
    engineering_strain_basis,
    strain_from_voigt,
    strain_to_voigt,
    stress_from_voigt,
    stress_to_voigt,
)

__all__ = [
    "ComputationalModel",
    "BoundaryCondition",
    "BodyForce",
    "DirichletCondition",
    "Load",
    "PLANE_STRAIN_ACTIVE",
    "engineering_strain_basis",
    "strain_from_voigt",
    "strain_to_voigt",
    "stress_from_voigt",
    "stress_to_voigt",
]
