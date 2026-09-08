"""Updated-Lagrangian spatial kinematics and RKPM assembly."""

from .kinematics import (
    deformation_kinematics,
    deviatoric,
    embed_plane_strain,
    spatial_shape_kinematics,
)


def __getattr__(name):
    if name in {"SpatialAssemblyResult", "UpdatedLagrangianRKPMAssembler"}:
        from assemble.updated_lagrangian import (
            SpatialAssemblyResult,
            UpdatedLagrangianRKPMAssembler,
        )
        return {
            "SpatialAssemblyResult": SpatialAssemblyResult,
            "UpdatedLagrangianRKPMAssembler": UpdatedLagrangianRKPMAssembler,
        }[name]
    raise AttributeError(name)

__all__ = [
    "SpatialAssemblyResult",
    "UpdatedLagrangianRKPMAssembler",
    "deformation_kinematics",
    "deviatoric",
    "embed_plane_strain",
    "spatial_shape_kinematics",
]
