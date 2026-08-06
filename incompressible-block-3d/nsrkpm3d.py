"""Three-dimensional RKPM with full-material NSNI stabilization."""

from rkpm3d_common import RKPM3DBase, run_cli


class NSRKPM3D(RKPM3DBase):
    def __init__(self, **kwargs):
        super().__init__("NSRKPM", "full", **kwargs)


if __name__ == "__main__":
    run_cli(NSRKPM3D, "NSRKPM")

