"""Shared global matrix and force assembly algorithms.

The package depends on approximation data, material responses and kinematics,
but never on benchmark geometry or boundary-condition classes.
"""

from .elasticity import (
    ElasticAssemblyResult,
    LinearElasticRKPMAssembler,
    PressureProjectionResult,
    assemble_direct_vector_load,
    assemble_implicit_taylor_stiffness,
    assemble_pressure_projection_stiffness,
    assemble_rkpm_elasticity,
    assemble_vector_load,
    strain_displacement_matrices,
)
from .hyperelastic import AssemblyResult, TotalLagrangianRKPMAssembler
from .fbar import (
    FBarDomain,
    FBarDomainSet,
    FBarProjectionState,
    build_structured_fbar_domains,
    reconstruct_fbar_deformation_gradients,
)
from .legacy_adapters import (
    total_lagrangian_from_legacy_2d,
    total_lagrangian_from_legacy_3d,
    updated_lagrangian_from_centered_geometry,
)
from .poisson import (
    PoissonAssemblyResult,
    PoissonRKPMAssembler,
    assemble_gauss_load,
    assemble_gauss_stiffness,
    assemble_rkpm_poisson,
    assemble_second_order_taylor_load,
)
from .updated_lagrangian import (
    ASSEMBLY_BACKENDS,
    SpatialAssemblyResult,
    UpdatedLagrangianRKPMAssembler,
)
from .result import LinearSystem

__all__ = [
    "AssemblyResult",
    "ASSEMBLY_BACKENDS",
    "ElasticAssemblyResult",
    "FBarDomain",
    "FBarDomainSet",
    "FBarProjectionState",
    "LinearElasticRKPMAssembler",
    "LinearSystem",
    "PoissonAssemblyResult",
    "PoissonRKPMAssembler",
    "PressureProjectionResult",
    "SpatialAssemblyResult",
    "TotalLagrangianRKPMAssembler",
    "UpdatedLagrangianRKPMAssembler",
    "build_structured_fbar_domains",
    "reconstruct_fbar_deformation_gradients",
    "total_lagrangian_from_legacy_2d",
    "total_lagrangian_from_legacy_3d",
    "updated_lagrangian_from_centered_geometry",
    "assemble_direct_vector_load",
    "assemble_gauss_load",
    "assemble_gauss_stiffness",
    "assemble_implicit_taylor_stiffness",
    "assemble_pressure_projection_stiffness",
    "assemble_rkpm_elasticity",
    "assemble_rkpm_poisson",
    "assemble_second_order_taylor_load",
    "assemble_vector_load",
    "strain_displacement_matrices",
]
