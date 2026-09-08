"""NSRKPMstab solution of the 3-D incompressible block benchmark."""

from rkpm3d_incompressible_block import IncompressibleBlock3DBase, run_block_cli


class NSRKPMstabIncompressibleBlock3D(IncompressibleBlock3DBase):
    def __init__(self, **kwargs):
        super().__init__("NSRKPMstab", "shear-volumetric", **kwargs)


if __name__ == "__main__":
    run_block_cli(NSRKPMstabIncompressibleBlock3D, "NSRKPMstab")
