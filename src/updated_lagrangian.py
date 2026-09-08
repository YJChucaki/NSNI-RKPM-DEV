"""Updated-Lagrangian RKPM hyperelastic formulation.

This package is intentionally separate from :mod:`hyperelastic`, which keeps
the original Total-Lagrangian implementation and public API unchanged.
"""

from assemble.updated_lagrangian import (
    ASSEMBLY_BACKENDS,
    SpatialAssemblyResult,
    UpdatedLagrangianRKPMAssembler,
)
from assemble.legacy_adapters import updated_lagrangian_from_centered_geometry
from materials.updated_lagrangian import (
    SpatialMaterialResponse,
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianPunchNeoHookean,
)
from solvers.updated_lagrangian import (
    ULArcLengthIteration,
    ULArcLengthOptions,
    ULArcLengthResult,
    ULNewtonIteration,
    ULNewtonOptions,
    ULNewtonResult,
    UpdatedLagrangianArcLengthSolver,
    UpdatedLagrangianNewtonSolver,
)
from solvers.constraints import (
    NonlinearConstraintHandler,
    PrescribedDofConstraints,
    ULPenaltyConstraints,
)
from solvers.linear import AlgebraicSystem, LinearSystemSolver

__all__ = [
    "ASSEMBLY_BACKENDS",
    "SpatialAssemblyResult",
    "SpatialMaterialResponse",
    "UpdatedLagrangianNeoHookean",
    "UpdatedLagrangianPunchNeoHookean",
    "UpdatedLagrangianRKPMAssembler",
    "updated_lagrangian_from_centered_geometry",
    "UpdatedLagrangianNewtonSolver",
    "ULNewtonIteration",
    "ULNewtonOptions",
    "ULNewtonResult",
    "ULArcLengthIteration",
    "ULArcLengthOptions",
    "ULArcLengthResult",
    "UpdatedLagrangianArcLengthSolver",
    "ULPenaltyConstraints",
    "PrescribedDofConstraints",
    "NonlinearConstraintHandler",
    "AlgebraicSystem",
    "LinearSystemSolver",
]
