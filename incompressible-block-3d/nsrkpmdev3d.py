"""Three-dimensional RKPM with deviatoric-only NSNI stabilization."""

from rkpm3d_common import RKPM3DBase, run_cli


class NSRKPMDEV3D(RKPM3DBase):
    def __init__(self, **kwargs):
        super().__init__("NSRKPMDEV", "deviatoric", **kwargs)


if __name__ == "__main__":
    run_cli(NSRKPMDEV3D, "NSRKPMDEV")

