"""Plot a saved Cook field and tip-displacement convergence curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]


def plot_case(folder: Path, output: Path) -> Path:
    with np.load(folder/"fields.npz") as data:
        points = data["integration_points"]
        displacement = data["integration_displacement"]
        pressure = data["integration_pressure"]
    current = points+displacement
    triangulation = mtri.Triangulation(current[:, 0], current[:, 1])
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    fields = ((displacement[:, 0], r"$u_x$ (mm)", "viridis"),
              (displacement[:, 1], r"$u_y$ (mm)", "viridis"),
              (pressure, r"$p=-tr(\sigma)/3$ (MPa)", "coolwarm"))
    for axis, (values, title, cmap) in zip(axes, fields):
        art = axis.tricontourf(triangulation, values, levels=31, cmap=cmap)
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(title)
        figure.colorbar(art, ax=axis)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def load_summaries(root: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in root.glob("*/summary.json")]


def plot_convergence(root: Path, output: Path) -> Path:
    rows = load_summaries(root)
    if not rows:
        raise ValueError(f"no summary.json files found below {root}")
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    for method in sorted({row["method"] for row in rows}):
        group = sorted((row for row in rows if row["method"] == method),
                       key=lambda row: row["grid_nx_ny"][0])
        axis.plot([row["grid_nx_ny"][0] for row in group],
                  [row["tip_vertical_displacement_mm"] for row in group],
                  marker="o", label=method)
    axis.axhline(6.9253, color="black", linestyle="--", label="reference")
    axis.set_xlabel("Grid level")
    axis.set_ylabel(r"$u_y(C)$ (mm)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=CASE_ROOT/"result")
    parser.add_argument("--case", type=Path)
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT/"plot")
    args = parser.parse_args()
    if args.case is not None:
        print(plot_case(args.case, args.output_dir/f"{args.case.name}.png"))
    print(plot_convergence(
        args.result_root, args.output_dir/"tip_displacement_convergence.png"))


if __name__ == "__main__":
    main()
