"""Three-dimensional RKPM with direct nodal integration and no stabilization."""

from rkpm3d_common import RKPM3DBase, run_cli


class NIRKPM3D(RKPM3DBase):
    def __init__(self, **kwargs):
        super().__init__("NIRKPM", "none", **kwargs)


if __name__ == "__main__":
    run_cli(NIRKPM3D, "NIRKPM")

