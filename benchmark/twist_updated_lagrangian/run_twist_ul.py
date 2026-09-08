"""Compatibility launcher for the src-only square-bar torsion benchmark.

The active implementation lives in ``main/run_twist.py`` and follows the
same application layout as the full punch benchmark. This wrapper preserves
the established command name without preserving its former solver stack.
"""

from __future__ import annotations

import sys
from pathlib import Path


MAIN_DIR = Path(__file__).resolve().parent / "main"
sys.path.insert(0, str(MAIN_DIR))

from run_twist import *  # noqa: F401,F403,E402
from run_twist import main  # noqa: E402


if __name__ == "__main__":
    main()
