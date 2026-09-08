"""Compatibility launcher for the src-only Cook membrane benchmark.

The implementation lives in ``main/run_cook_membrane.py``. This filename is
retained so existing command lines and imports continue to work.
"""

from __future__ import annotations

import sys
from pathlib import Path

MAIN_DIR = Path(__file__).resolve().parent/"main"
sys.path.insert(0, str(MAIN_DIR))

from run_cook_membrane import *  # noqa: F401,F403,E402
from run_cook_membrane import main  # noqa: E402


if __name__ == "__main__":
    main()
