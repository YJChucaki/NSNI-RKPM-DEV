"""Constitutive models independent of the discretization method."""

from .j2_saturation import (
    J2PointResponse,
    J2SaturationPlasticity,
    J2State,
    MaterialIntegrationError,
    equivalent_plastic_strain,
    plastic_flag,
    von_mises_stress,
)
from .j2_linear import (
    J2LinearPlasticity,
    J2LinearResponse,
    J2LinearState,
)
from .linear_elastic import LinearElasticIsotropic
from .neo_hookean import ElguedjNeoHookean, MaterialResponse, NeoHookean, PunchNeoHookean
from .updated_lagrangian import (
    SpatialMaterialResponse,
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianPunchNeoHookean,
    VolumetricResponse,
)
from .finite_strain_contracts import (
    FiniteStrainJ2Material,
    FiniteStrainJ2State,
    FiniteStrainMaterialIntegrationError,
    FiniteStrainMaterialResponse,
    FiniteStrainNewtonConvergenceError,
    FiniteStrainObservedFields,
    InvalidDeformationError,
    InvalidMaterialStateError,
)
from .finite_strain_j2 import FiniteStrainJ2Hencky
from .finite_strain_j2_numba import (
    AVAILABLE as NUMBA_AVAILABLE,
    NumbaFiniteStrainJ2Hencky,
    warmup_numba_material,
)

__all__ = [
    "ElguedjNeoHookean",
    "FiniteStrainJ2Hencky",
    "NumbaFiniteStrainJ2Hencky",
    "NUMBA_AVAILABLE",
    "FiniteStrainJ2Material",
    "FiniteStrainJ2State",
    "FiniteStrainMaterialIntegrationError",
    "FiniteStrainMaterialResponse",
    "FiniteStrainNewtonConvergenceError",
    "FiniteStrainObservedFields",
    "J2LinearPlasticity",
    "J2LinearResponse",
    "J2LinearState",
    "J2PointResponse",
    "J2SaturationPlasticity",
    "J2State",
    "InvalidDeformationError",
    "InvalidMaterialStateError",
    "LinearElasticIsotropic",
    "MaterialIntegrationError",
    "MaterialResponse",
    "NeoHookean",
    "PunchNeoHookean",
    "SpatialMaterialResponse",
    "UpdatedLagrangianNeoHookean",
    "UpdatedLagrangianPunchNeoHookean",
    "VolumetricResponse",
    "equivalent_plastic_strain",
    "plastic_flag",
    "von_mises_stress",
    "warmup_numba_material",
]
