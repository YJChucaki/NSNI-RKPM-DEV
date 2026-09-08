"""Compatibility launcher for :mod:`plot.plot_validated_reference_comparison`."""

from __future__ import annotations

import sys
from pathlib import Path

PLOT_DIR = Path(__file__).resolve().parent / "plot"
sys.path.insert(0, str(PLOT_DIR))

from plot_validated_reference_comparison import *  # noqa: F401,F403,E402
from plot_validated_reference_comparison import main  # noqa: E402


if __name__ == "__main__":
    main()
