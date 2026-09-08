"""Compatibility exports for the pre-package two-dimensional API.

PD implementations now live in :mod:`approximation.PD`; shared grid and
solver infrastructure is in :mod:`approximation.legacy_2d`.  This module
preserves historic ``approximation.meshfree.legacy`` imports while new code
should import RKPM from :mod:`approximation.meshfree` and PD from
:mod:`approximation.PD`.
"""

from approximation.PD.legacy import (
    BAPD,
    BAPDSYM,
    CPD_GL,
    CPDGL,
    NSCPD,
    NSCPDDEV,
    PD,
    plot_disp_from_data,
)
from approximation.legacy_2d import QSsolver2D

import warnings

warnings.warn(
    "approximation.meshfree.legacy is deprecated; import RKPM from "
    "approximation.meshfree and PD classes from approximation.PD",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "BAPD",
    "BAPDSYM",
    "CPD_GL",
    "CPDGL",
    "NSCPD",
    "NSCPDDEV",
    "PD",
    "QSsolver2D",
    "plot_disp_from_data",
]


def __getattr__(name):
    """Load packaged RKPM variants without reintroducing a circular import."""
    if name == "NSRKPMDEV":
        from .nsrkpmdev import NSRKPMDEV
        return NSRKPMDEV
    if name in {"NIRKPM", "NSRKPM", "NSRKPMDEV_PPS", "NSRKPMstab"}:
        from . import variants
        return getattr(variants, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
