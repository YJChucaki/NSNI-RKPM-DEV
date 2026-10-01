"""Shared global matrix and force assembly algorithms.

The package depends on approximation data, material responses and kinematics,
but never on benchmark geometry or boundary-condition classes.
"""

from .boundary_load import assemble_boundary_load
from .elasticity import (
    ElasticAssemblyResult,
    LinearElasticRKPMAssembler,
    PressureProjectionResult,
    assemble_direct_vector_load,
    assemble_implicit_taylor_stiffness,
    assemble_pressure_projection_stiffness,
    assemble_rkpm_elasticity,
    assemble_elasticity,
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
from .fem_elasticity import (
    Hex8LinearElasticFields, LinearElasticHex8Assembler,
    LinearElasticGaussAssembler, GaussElasticityChannel, LinearElasticFields,
)
from .fem_updated_lagrangian import (
    FiniteStrainGaussAssembler, FiniteStrainGaussChannel, FiniteStrainFields,
    SelectiveHex8Fields,
    UpdatedLagrangianHex8H8R1Assembler,
)
from .poisson import (
    PoissonAssemblyResult,
    PoissonRKPMAssembler,
    assemble_gauss_cells_load,
    assemble_gauss_cells_stiffness,
    assemble_gauss_load,
    assemble_gauss_stiffness,
    assemble_rkpm_poisson,
    assemble_rkpm_poisson_base,
    assemble_second_order_taylor_load,
)
from .peridynamics import (
    BAPDAssembler,
    BAPDSYMAssembler,
    BondAssociatedPDAssembler,
    CPDGLAssembler,
    LinearElasticPDAssembler,
    NSCPDAssembler,
    NSCPDDEVAssembler,
    PDAssembler,
)
from .updated_lagrangian import (
    ASSEMBLY_BACKENDS,
    AUTO_ASSEMBLY_THREADS,
    SpatialAssemblyResult,
    UpdatedLagrangianRKPMAssembler,
    available_cpu_count,
    resolve_assembly_threads,
)
from .result import LinearSystem
from .small_strain_plasticity import (
    SmallStrainAssemblyResult,
    SmallStrainPlasticityRKPMAssembler,
    assemble_small_strain_plasticity,
)
from .finite_strain_plasticity import (
    FiniteStrainAssemblyResult,
    FiniteStrainNIRKPMAssembler,
    FiniteStrainPlasticityRKPMAssembler,
)
from .finite_strain_spatial import FiniteStrainSpatialRKPMAssembler
from .finite_strain_stabilized_plasticity import (
    FiniteStrainNSRKPMAssembler,
    FiniteStrainNSRKPMDEVAssembler,
    FiniteStrainStabilizedPlasticityRKPMAssembler,
)
from .finite_strain_numba import (
    NumbaFiniteStrainNIRKPMAssembler,
    NumbaFiniteStrainNSRKPMAssembler,
    NumbaFiniteStrainNSRKPMDEVAssembler,
)
from .finite_strain_taichi import (
    TaichiFiniteStrainNIRKPMAssembler,
    TaichiFiniteStrainNSRKPMAssembler,
    TaichiFiniteStrainNSRKPMDEVAssembler,
)

__all__ = [
    "assemble_boundary_load",
    "AssemblyResult",
    "ASSEMBLY_BACKENDS",
    "AUTO_ASSEMBLY_THREADS",
    "BAPDAssembler",
    "BAPDSYMAssembler",
    "BondAssociatedPDAssembler",
    "CPDGLAssembler",
    "ElasticAssemblyResult",
    "FiniteStrainAssemblyResult",
    "FiniteStrainNIRKPMAssembler",
    "FiniteStrainPlasticityRKPMAssembler",
    "FiniteStrainSpatialRKPMAssembler",
    "FiniteStrainStabilizedPlasticityRKPMAssembler",
    "FiniteStrainNSRKPMAssembler",
    "FiniteStrainNSRKPMDEVAssembler",
    "NumbaFiniteStrainNIRKPMAssembler",
    "NumbaFiniteStrainNSRKPMAssembler",
    "NumbaFiniteStrainNSRKPMDEVAssembler",
    "TaichiFiniteStrainNIRKPMAssembler",
    "TaichiFiniteStrainNSRKPMAssembler",
    "TaichiFiniteStrainNSRKPMDEVAssembler",
    "FBarDomain",
    "FBarDomainSet",
    "FBarProjectionState",
    "LinearElasticRKPMAssembler",
    "LinearElasticHex8Assembler",
    "Hex8LinearElasticFields",
    "LinearElasticGaussAssembler",
    "GaussElasticityChannel",
    "LinearElasticFields",
    "FiniteStrainGaussAssembler", "FiniteStrainGaussChannel", "FiniteStrainFields",
    "SelectiveHex8Fields",
    "UpdatedLagrangianHex8H8R1Assembler",
    "assemble_elasticity",
    "LinearElasticPDAssembler",
    "LinearSystem",
    "PoissonAssemblyResult",
    "PoissonRKPMAssembler",
    "PressureProjectionResult",
    "NSCPDAssembler",
    "NSCPDDEVAssembler",
    "PDAssembler",
    "SmallStrainAssemblyResult",
    "SmallStrainPlasticityRKPMAssembler",
    "SpatialAssemblyResult",
    "TotalLagrangianRKPMAssembler",
    "UpdatedLagrangianRKPMAssembler",
    "assemble_small_strain_plasticity",
    "build_structured_fbar_domains",
    "reconstruct_fbar_deformation_gradients",
    "available_cpu_count",
    "resolve_assembly_threads",
    "assemble_direct_vector_load",
    "assemble_gauss_cells_load",
    "assemble_gauss_cells_stiffness",
    "assemble_gauss_load",
    "assemble_gauss_stiffness",
    "assemble_implicit_taylor_stiffness",
    "assemble_pressure_projection_stiffness",
    "assemble_rkpm_elasticity",
    "assemble_rkpm_poisson",
    "assemble_rkpm_poisson_base",
    "assemble_second_order_taylor_load",
    "assemble_vector_load",
    "strain_displacement_matrices",
]
