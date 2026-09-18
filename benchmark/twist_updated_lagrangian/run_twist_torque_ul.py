"""Launcher for the src-only square-bar end-torque torsion benchmark.

The active implementation lives in ``main/run_twist_torque.py``.  It keeps the
complete updated-Lagrangian framework of ``main/run_twist.py`` and replaces the
prescribed top rotation with a follower end torque, so the top face is traction
free and the bar is driven in load control.
"""

from __future__ import annotations

import sys
from pathlib import Path


MAIN_DIR = Path(__file__).resolve().parent / "main"
sys.path.insert(0, str(MAIN_DIR))

from run_twist_torque import *  # noqa: F401,F403,E402
from run_twist_torque import main  # noqa: E402


if __name__ == "__main__":
    main()
