"""Public typed peridynamic approximation API.

All methods consume :class:`core.model.ComputationalModel` and return typed
bond/gradient data.  Global systems are built by the matching classes in
:mod:`assemble.peridynamics`.
"""

from approximation.peridynamics import (
    BAPD,
    BAPDSYM,
    CPD_GL,
    CPDGL,
    NSCPD,
    NSCPDDEV,
    PD,
    PDOptions,
    PeridynamicBondData,
    PeridynamicGradientData,
)

__all__ = [
    "BAPD",
    "BAPDSYM",
    "CPD_GL",
    "CPDGL",
    "NSCPD",
    "NSCPDDEV",
    "PD",
    "PDOptions",
    "PeridynamicBondData",
    "PeridynamicGradientData",
]
