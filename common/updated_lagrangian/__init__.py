"""Updated-Lagrangian RKPM hyperelastic formulation.

This package is intentionally separate from :mod:`hyperelastic`, which keeps
the original Total-Lagrangian implementation and public API unchanged.
"""

from .assembly import SpatialAssemblyResult, UpdatedLagrangianRKPMAssembler
from .material import (
    SpatialMaterialResponse,
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianWangNeoHookean,
)
from .newton import (
    ULNewtonIteration,
    ULNewtonOptions,
    ULNewtonResult,
    ULPenaltyConstraints,
    UpdatedLagrangianNewtonSolver,
)

__all__ = [
    "SpatialAssemblyResult",
    "SpatialMaterialResponse",
    "UpdatedLagrangianNeoHookean",
    "UpdatedLagrangianWangNeoHookean",
    "UpdatedLagrangianRKPMAssembler",
    "UpdatedLagrangianNewtonSolver",
    "ULNewtonIteration",
    "ULNewtonOptions",
    "ULNewtonResult",
    "ULPenaltyConstraints",
]
