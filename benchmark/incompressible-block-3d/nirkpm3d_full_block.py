"""NIRKPM solution of the full three-dimensional incompressible block."""

from rkpm3d_full_block import FullIncompressibleBlock3D, run_full_block_cli


class NIRKPMFullBlock3D(FullIncompressibleBlock3D):
    def __init__(self, **kwargs):
        super().__init__("NIRKPM", "none", **kwargs)


if __name__ == "__main__":
    run_full_block_cli(NIRKPMFullBlock3D, "NIRKPM")
