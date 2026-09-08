"""Launcher for the src-only square-bar numerical rotation-limit search."""

from __future__ import annotations

import sys
from pathlib import Path


MAIN_DIR = Path(__file__).resolve().parent / "main"
sys.path.insert(0, str(MAIN_DIR))

from find_twist_limits import *  # noqa: F401,F403,E402
from find_twist_limits import main  # noqa: E402


if __name__ == "__main__":
    main()
