"""NSRKPMDEV with linear small-strain pressure-projection stabilization."""

from nsrkpmdev import NSRKPMDEV


class NSRKPMDEV_PPS(NSRKPMDEV):
    """Named pressure-projection variant of :class:`NSRKPMDEV`.

    ``NSRKPMDEV`` retains its deviatoric Taylor/NSNI stabilization, while this
    variant additionally enables the pressure-fluctuation penalty derived in
    ``NSRKPM_DEV_pressure_projection_stabilization.tex``.  The extra term is
    assembled only for the linearized small-deformation model.
    """

    def __init__(self, *args, Pressure_projection_scale=1.0, **kwargs):
        super().__init__(
            *args,
            Pressure_projection_scale=Pressure_projection_scale,
            **kwargs)
