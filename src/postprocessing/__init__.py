"""Reusable field recovery and numerical statistics.

Plotting and file formats are intentionally kept out of this package's public
namespace.  Benchmark-specific plotting and output remain outside this
reusable package.
"""

from .fields import (
    displacement_magnitude,
    hydrostatic_pressure,
    recover_field,
    recover_field_gradient,
    von_mises_from_voigt,
)
from .metrics import (
    convergence_rate,
    field_error_metrics,
    l2_error,
    l2_norm,
    relative_l2_error,
    rms,
    rms_error,
)
from .finite_strain_plasticity import (
    equivalent_kirchhoff_stress,
    plastic_metric_determinant,
    recover_physical_displacement,
)

__all__ = [
    "recover_field", "recover_field_gradient",
    "displacement_magnitude", "hydrostatic_pressure", "von_mises_from_voigt",
    "l2_norm", "rms", "l2_error", "rms_error", "relative_l2_error",
    "convergence_rate",
    "field_error_metrics",
    "recover_physical_displacement", "plastic_metric_determinant",
    "equivalent_kirchhoff_stress",
]
