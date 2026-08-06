"""NSRKPM solution of the three-dimensional incompressible block benchmark."""

from rkpm3d_incompressible_block import IncompressibleBlock3DBase, run_block_cli


class NSRKPMIncompressibleBlock3D(IncompressibleBlock3DBase):
    def __init__(self, **kwargs):
        super().__init__("NSRKPM", "full", **kwargs)


if __name__ == "__main__":
    run_block_cli(NSRKPMIncompressibleBlock3D, "NSRKPM")

