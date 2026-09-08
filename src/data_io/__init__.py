"""Machine-readable result output.

VTK export and the historical legacy-2D text format live here.  Plotting is
kept in benchmark scripts rather than in the reusable package.
"""

from .legacy_text import save_legacy_2d_results, write_legacy_2d_results

__all__ = ["write_legacy_2d_results", "save_legacy_2d_results"]
