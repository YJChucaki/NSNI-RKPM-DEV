"""Three-dimensional RKPM with shear-scaled volumetric stabilization."""

from rkpm3d_common import RKPM3DBase, run_cli


class NSRKPMstab3D(RKPM3DBase):
    def __init__(self, **kwargs):
        super().__init__("NSRKPMstab", "shear-volumetric", **kwargs)


if __name__ == "__main__":
    run_cli(NSRKPMstab3D, "NSRKPMstab")
