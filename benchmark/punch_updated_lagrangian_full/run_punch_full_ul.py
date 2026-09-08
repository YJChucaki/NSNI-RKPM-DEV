"""Compatibility launcher for the src-only full punch benchmark.

The implementation lives in ``main/run_punch.py``. This filename is retained
only so archived command lines continue to reach the new solver.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.write(2, b"[punch] Launcher started; importing solver...\n")


MAIN_DIR = Path(__file__).resolve().parent / "main"
sys.path.insert(0, str(MAIN_DIR))

from run_punch import *  # noqa: F401,F403,E402
from run_punch import main  # noqa: E402


if __name__ == "__main__":
    main()
