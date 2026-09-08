"""Reusable field recovery and numerical statistics.

Plotting and file formats are intentionally kept out of this package's public
namespace.  Historical imports remain available from ``postprocessing.legacy_2d``
as thin compatibility wrappers.
"""

from .fields import (
    displacement_magnitude,
    hydrostatic_pressure,
    recover_field,
    recover_field_gradient,
)
from .metrics import (
    convergence_rate,
    displacement_error_metrics,
    l2_error,
    l2_norm,
    relative_l2_error,
    rms,
    rms_error,
)

__all__ = [
    "recover_field", "recover_field_gradient",
    "displacement_magnitude", "hydrostatic_pressure",
    "l2_norm", "rms", "l2_error", "rms_error", "relative_l2_error",
    "convergence_rate",
    "displacement_error_metrics",
]
