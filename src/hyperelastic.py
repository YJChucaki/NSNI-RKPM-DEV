"""Total-Lagrangian hyperelastic building blocks for the RKPM solvers.

This package deliberately contains no mesh or boundary-condition code.  It
provides the constitutive and kinematic layer used by both the two- and
three-dimensional RKPM assemblers.
"""

from formulations.hyperelastic.kinematics import (
    b_green_3d,
    b_green_plane_strain,
    deformation_gradient,
    deformation_gradient_gradient,
    embed_plane_strain,
    green_lagrange_strain,
    green_lagrange_strain_gradient,
)
from assemble.hyperelastic import (
    AssemblyResult,
    TotalLagrangianRKPMAssembler,
)
from assemble.legacy_adapters import (
    total_lagrangian_from_legacy_2d,
    total_lagrangian_from_legacy_3d,
)
from materials.neo_hookean import (
    ElguedjNeoHookean,
    MaterialResponse,
    NeoHookean,
    PunchNeoHookean,
)
from solvers.total_lagrangian import (
    LinearConstraints,
    LoadSteppedNewtonSolver,
    NewtonIteration,
    NewtonOptions,
    NewtonResult,
    PenaltyConstraints,
)
from core.tensor import (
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
    "total_lagrangian_from_legacy_2d",
    "total_lagrangian_from_legacy_3d",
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
