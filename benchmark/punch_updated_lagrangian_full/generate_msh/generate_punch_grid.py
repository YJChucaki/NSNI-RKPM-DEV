"""Compatibility entry for the retained ``generate_msh`` directory."""

from __future__ import annotations

import runpy
from pathlib import Path


GENERATOR = (
    Path(__file__).resolve().parents[1]
    / "generate_mesh"
    / "generate_punch_grid.py"
)


if __name__ == "__main__":
    runpy.run_path(str(GENERATOR), run_name="__main__")
