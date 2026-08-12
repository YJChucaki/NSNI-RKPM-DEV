"""NSRKPMDEV solution of the full three-dimensional incompressible block."""

from rkpm3d_full_block import FullIncompressibleBlock3D, run_full_block_cli


class NSRKPMDEVFullBlock3D(FullIncompressibleBlock3D):
    def __init__(self, **kwargs):
        super().__init__("NSRKPMDEV", "deviatoric", **kwargs)


if __name__ == "__main__":
    run_full_block_cli(NSRKPMDEVFullBlock3D, "NSRKPMDEV")
