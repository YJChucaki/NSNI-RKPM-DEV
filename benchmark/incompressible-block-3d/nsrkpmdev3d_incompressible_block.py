"""NSRKPMDEV solution of the 3-D incompressible block benchmark."""

from rkpm3d_incompressible_block import IncompressibleBlock3DBase, run_block_cli


class NSRKPMDEVIncompressibleBlock3D(IncompressibleBlock3DBase):
    def __init__(self, **kwargs):
        super().__init__("NSRKPMDEV", "deviatoric", **kwargs)


if __name__ == "__main__":
    run_block_cli(NSRKPMDEVIncompressibleBlock3D, "NSRKPMDEV")

