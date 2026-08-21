"""RKPM nodal integration with shear-scaled volumetric stabilization.

The direct nodal-integration term uses the complete plane-strain material
matrix.  Its Taylor correction uses

    C_stab = C_dev + mu * m m^T,  m = [1, 1, 0]^T,

so the volumetric channel is stabilized with the shear modulus instead of
the physical bulk modulus.
"""

import numpy as np

from nsrkpmdev import NSRKPMDEV


class NSRKPMstab(NSRKPMDEV):
    """NSRKPMDEV plus a shear-modulus volumetric Taylor correction."""

    def __init__(self, *args, Volumetric_stabilization_alpha=1.0, **kwargs):
        if Volumetric_stabilization_alpha < 0.0:
            raise ValueError("Volumetric_stabilization_alpha must be non-negative.")
        self.volumetric_stabilization_alpha = float(
            Volumetric_stabilization_alpha)
        super().__init__(*args, **kwargs)

    def _stabilization_material_matrix(self):
        volumetric_direction = np.array([1.0, 1.0, 0.0])
        self.C_STAB_VOL_VOIGT = (
            self.volumetric_stabilization_alpha*self.shear_modulus
            * np.outer(volumetric_direction, volumetric_direction))
        self.C_STAB_VOIGT = self.C_DEV_VOIGT+self.C_STAB_VOL_VOIGT
        return self.C_STAB_VOIGT
