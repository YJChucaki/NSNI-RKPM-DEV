"""Total-Lagrangian hyperelastic kinematics and assembly."""

from .kinematics import (
    b_green_3d,
    b_green_plane_strain,
    deformation_gradient,
    deformation_gradient_gradient,
    embed_plane_strain,
    green_lagrange_strain,
    green_lagrange_strain_gradient,
)


def __getattr__(name):
    if name in {"AssemblyResult", "TotalLagrangianRKPMAssembler"}:
        from assemble.hyperelastic import (
            AssemblyResult,
            TotalLagrangianRKPMAssembler,
        )
        return {
            "AssemblyResult": AssemblyResult,
            "TotalLagrangianRKPMAssembler": TotalLagrangianRKPMAssembler,
        }[name]
    raise AttributeError(name)

__all__ = [
    "AssemblyResult",
    "TotalLagrangianRKPMAssembler",
    "b_green_3d",
    "b_green_plane_strain",
    "deformation_gradient",
    "deformation_gradient_gradient",
    "embed_plane_strain",
    "green_lagrange_strain",
    "green_lagrange_strain_gradient",
]
