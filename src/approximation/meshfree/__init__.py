"""Modern RKPM meshfree approximations and transitional legacy exports."""

from .geometry import (
    RkpmApproximationData,
    RkpmGeometry2D,
    RkpmReproductionDiagnostics,
)
from .rkpm2d import RKPM2D, RKPMOptions
from .rkpm3d import RKPM3D, RKPM3DOptions
from .nodal_cells import (
    mirrored_voronoi_particle_volumes_3d,
    mirrored_voronoi_particle_weights,
)

__all__ = [
    "NIRKPM",
    "RKPM2D",
    "RKPM3D",
    "RKPM3DOptions",
    "RKPMOptions",
    "mirrored_voronoi_particle_weights",
    "mirrored_voronoi_particle_volumes_3d",
    "RkpmApproximationData",
    "NSRKPM",
    "NSRKPMDEV",
    "NSRKPMDEV_PPS",
    "NSRKPMstab",
    "QSsolver2D",
    "RkpmGeometry2D",
    "RkpmReproductionDiagnostics",
]


def __getattr__(name):
    """Load stateful compatibility solvers without coupling core RKPM data."""
    if name == "QSsolver2D":
        import warnings
        warnings.warn(
            "approximation.meshfree.QSsolver2D is deprecated; use the typed "
            "RKPM2D/LinearAnalysis workflow",
            DeprecationWarning,
            stacklevel=2,
        )
        from approximation.legacy_2d import QSsolver2D
        return QSsolver2D
    if name == "NSRKPMDEV":
        from .nsrkpmdev import NSRKPMDEV
        return NSRKPMDEV
    if name in {"NIRKPM", "NSRKPM", "NSRKPMDEV_PPS", "NSRKPMstab"}:
        from . import variants
        return getattr(variants, name)
    if name in {
            "BAPD", "BAPDSYM", "CPD_GL", "CPDGL", "NSCPD", "NSCPDDEV",
            "PD", "plot_disp_from_data"}:
        import warnings
        warnings.warn(
            "approximation.meshfree PD compatibility exports are deprecated; "
            "use approximation.PD",
            DeprecationWarning,
            stacklevel=2,
        )
        from approximation import PD as legacy_pd
        return getattr(legacy_pd, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
