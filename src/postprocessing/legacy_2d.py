"""Compatibility wrappers for legacy two-dimensional post-processing.

New code should use :mod:`data_io.legacy_text` for text export and keep
Matplotlib rendering in the relevant benchmark.  These wrappers preserve the
historical imports and ``QSsolver2D`` method names during the transition.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import warnings

warnings.warn(
    "postprocessing.legacy_2d is deprecated; use postprocessing fields/metrics, "
    "data_io, or benchmark-owned plotting functions",
    DeprecationWarning,
    stacklevel=2,
)


def _benchmark_plotting():
    try:
        from benchmark import legacy_2d_plotting
        return legacy_2d_plotting
    except ImportError:
        path = Path(__file__).resolve().parents[2] / "benchmark" / "legacy_2d_plotting.py"
        if not path.is_file():
            raise ImportError("legacy 2-D plotting benchmark module is unavailable")
        spec = importlib.util.spec_from_file_location("_legacy_2d_plotting", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def plot_grid(nodes, essential_bc_flag, nodes_bc, *, figsize=(9, 9), markersize=3):
    """Compatibility wrapper for the benchmark legacy grid plotter."""
    return _benchmark_plotting().plot_grid(
        nodes, essential_bc_flag, nodes_bc,
        figsize=figsize, markersize=markersize)


def plot_displacement(nodes, displacement, *, figsize_base=(7, 7), cmap="jet"):
    """Compatibility wrapper for the benchmark displacement plotter."""
    return _benchmark_plotting().plot_displacement(
        nodes, displacement, figsize_base=figsize_base, cmap=cmap)


def plot_stress(nodes, stress, *, figsize_base=(7, 7), cmap="jet"):
    """Compatibility wrapper for the benchmark stress plotter."""
    return _benchmark_plotting().plot_stress(
        nodes, stress, figsize_base=figsize_base, cmap=cmap)


def save_legacy_2d_results(problem, folder_name) -> None:
    """Compatibility wrapper for :mod:`data_io.legacy_text`."""
    from data_io.legacy_text import write_legacy_2d_results
    return write_legacy_2d_results(problem, folder_name)


__all__ = [
    "plot_grid", "plot_displacement", "plot_stress", "save_legacy_2d_results",
]
