"""Compatibility launcher for the three-method convergence plotter."""

from __future__ import annotations

import sys
from pathlib import Path

PLOT_DIR = Path(__file__).resolve().parent/"plot"
sys.path.insert(0, str(PLOT_DIR))

from plot_convergence_comparison import main  # noqa: E402


if __name__ == "__main__":
    main()
