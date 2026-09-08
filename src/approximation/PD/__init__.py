"""Historical two-dimensional peridynamic approximations.

The implementations retain their established solver APIs while remaining
separate from the RKPM approximation family in :mod:`approximation.meshfree`.
"""

from .legacy import (
    BAPD,
    BAPDSYM,
    CPD_GL,
    CPDGL,
    NSCPD,
    NSCPDDEV,
    PD,
    plot_disp_from_data,
)

__all__ = [
    "BAPD",
    "BAPDSYM",
    "CPD_GL",
    "CPDGL",
    "NSCPD",
    "NSCPDDEV",
    "PD",
    "plot_disp_from_data",
]
