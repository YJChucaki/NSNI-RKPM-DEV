"""Total-Lagrangian hyperelastic building blocks for the RKPM solvers.

This package deliberately contains no mesh or boundary-condition code.  It
provides the constitutive and kinematic layer used by both the two- and
three-dimensional RKPM assemblers.
"""

from .kinematics import (
    b_green_3d,
    b_green_plane_strain,
    deformation_gradient,
    deformation_gradient_gradient,
    embed_plane_strain,
    green_lagrange_strain,
    green_lagrange_strain_gradient,
)
from .assembly import AssemblyResult, TotalLagrangianRKPMAssembler
from .neo_hookean import (
    ElguedjNeoHookean,
    MaterialResponse,
    NeoHookean,
    PunchNeoHookean,
)
from .newton import (
    LinearConstraints,
    LoadSteppedNewtonSolver,
    NewtonIteration,
    NewtonOptions,
    NewtonResult,
    PenaltyConstraints,
)
from .voigt import (
    PLANE_STRAIN_ACTIVE,
    engineering_strain_basis,
    strain_from_voigt,
    strain_to_voigt,
    stress_from_voigt,
    stress_to_voigt,
)

__all__ = [
    "MaterialResponse",
    "NeoHookean",
    "PunchNeoHookean",
    "ElguedjNeoHookean",
    "AssemblyResult",
    "TotalLagrangianRKPMAssembler",
    "LinearConstraints",
    "LoadSteppedNewtonSolver",
    "NewtonIteration",
    "NewtonOptions",
    "NewtonResult",
    "PenaltyConstraints",
    "PLANE_STRAIN_ACTIVE",
    "b_green_3d",
    "b_green_plane_strain",
    "deformation_gradient",
    "deformation_gradient_gradient",
    "embed_plane_strain",
    "engineering_strain_basis",
    "green_lagrange_strain",
    "green_lagrange_strain_gradient",
    "strain_from_voigt",
    "strain_to_voigt",
    "stress_from_voigt",
    "stress_to_voigt",
]
