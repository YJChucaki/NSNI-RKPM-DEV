"""Named RKPM stabilization variants built on :class:`NSRKPMDEV`.

All variants share the same grid, RKPM shape evaluation, linear assembly and
boundary treatment. Their only distinction is the stabilization policy or
the pressure-projection default, so they live together rather than in four
one-class modules.
"""

from .nsrkpmdev import NSRKPMDEV
from .stabilization import FULL, NONE, shear_scaled

__all__ = ["NIRKPM", "NSRKPM", "NSRKPMDEV_PPS", "NSRKPMstab"]


class NIRKPM(NSRKPMDEV):
    """Direct nodal-integration RKPM without Taylor stabilization."""

    def __init__(self, *args, **kwargs):
        kwargs["Stabilization_scale"] = 0.0
        super().__init__(*args, **kwargs)
        self.stabilization_policy = NONE


class NSRKPM(NSRKPMDEV):
    """RKPM with complete volumetric and deviatoric Taylor stabilization."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stabilization_policy = FULL


class NSRKPMstab(NSRKPMDEV):
    """RKPM with a shear-modulus-scaled volumetric Taylor correction."""

    def __init__(self, *args, Volumetric_stabilization_alpha=1.0, **kwargs):
        if Volumetric_stabilization_alpha < 0.0:
            raise ValueError("Volumetric_stabilization_alpha must be non-negative.")
        self.volumetric_stabilization_alpha = float(
            Volumetric_stabilization_alpha)
        super().__init__(*args, **kwargs)
        self.stabilization_policy = shear_scaled(
            self.volumetric_stabilization_alpha)


class NSRKPMDEV_PPS(NSRKPMDEV):
    """Deviatoric Taylor RKPM with linear pressure-projection stabilization."""

    def __init__(self, *args, Pressure_projection_scale=1.0, **kwargs):
        super().__init__(
            *args,
            Pressure_projection_scale=Pressure_projection_scale,
            **kwargs)
