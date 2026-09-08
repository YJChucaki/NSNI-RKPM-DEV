"""Compatibility launcher for :mod:`plot.summarize_results`."""

from __future__ import annotations

import sys
from pathlib import Path

PLOT_DIR = Path(__file__).resolve().parent / "plot"
sys.path.insert(0, str(PLOT_DIR))

from summarize_results import *  # noqa: F401,F403,E402
from summarize_results import main  # noqa: E402


if __name__ == "__main__":
    main()
