"""NIRKPM solution of the three-dimensional incompressible block benchmark."""

from rkpm3d_incompressible_block import IncompressibleBlock3DBase, run_block_cli


class NIRKPMIncompressibleBlock3D(IncompressibleBlock3DBase):
    def __init__(self, **kwargs):
        super().__init__("NIRKPM", "none", **kwargs)


if __name__ == "__main__":
    run_block_cli(NIRKPMIncompressibleBlock3D, "NIRKPM")

