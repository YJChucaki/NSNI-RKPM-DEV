"""Plot three-method Cook membrane convergence from saved result data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_ROOT = CASE_ROOT/"result"
DEFAULT_OUTPUT = CASE_ROOT/"plot"/"cook_three_method_convergence.png"
REFERENCE = 6.9253
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
COLORS = {
    "NIRKPM": "#2775b6",
    "NSRKPM": "#d97706",
    "NSRKPMDEV": "#16803c",
}
MARKERS = {"NIRKPM": "o", "NSRKPM": "s", "NSRKPMDEV": "^"}


def read_rows(path: Path) -> list[dict[str, float | str]]:
    """Read and validate the convergence fields used by the figure."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {
        "method", "resolution", "tip_vertical_displacement_mm",
        "tip_relative_error_percent",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"invalid Cook convergence data: {path}")
    parsed = []
    for row in rows:
        parsed.append({
            "method": row["method"],
            "resolution": float(row["resolution"]),
            "tip": float(row["tip_vertical_displacement_mm"]),
            "error": float(row["tip_relative_error_percent"]),
        })
    return parsed


def read_result_rows(root: Path) -> list[dict[str, float | str]]:
    """Read direct-boundary convergence data produced by the new runner."""
    rows = []
    for path in root.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("boundary_enforcement") != "direct":
            continue
        error = summary.get("tip_relative_error_percent")
        if error is None:
            continue
        rows.append({
            "method": summary["method"],
            "resolution": float(summary["grid_nx_ny"][0]),
            "tip": float(summary["tip_vertical_displacement_mm"]),
            "error": float(error),
        })
    if not rows:
        raise ValueError(f"no direct-boundary summary.json files found below {root}")
    return rows


def plot_comparison(rows: list[dict[str, float | str]], output: Path) -> Path:
    """Create displacement and relative-error convergence panels."""
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
    })
    figure, axes = plt.subplots(
        1, 2, figsize=(11.8, 4.8), constrained_layout=True)
    for method in METHODS:
        group = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: row["resolution"])
        if not group:
            continue
        resolution = np.array([row["resolution"] for row in group])
        tip = np.array([row["tip"] for row in group])
        error = np.array([row["error"] for row in group])
        style = dict(
            color=COLORS[method], marker=MARKERS[method],
            markeredgecolor="white", markeredgewidth=0.7, label=method)
        axes[0].plot(resolution, tip, **style)
        axes[1].plot(resolution, error, **style)
        axes[1].annotate(
            f"{error[-1]:.2f}%", (resolution[-1], error[-1]),
            xytext=(-6, 6), textcoords="offset points", ha="right",
            color=COLORS[method], fontsize=9)

    axes[0].axhline(
        REFERENCE, color="#2f2f2f", linewidth=1.5, linestyle=(0, (5, 3)),
        label=f"Reference: {REFERENCE:.4f} mm")
    axes[0].set_title("Tip displacement")
    axes[0].set_xlabel(r"Grid level $n_x=n_y$")
    axes[0].set_ylabel(r"$u_y(C)$ (mm)")
    axes[1].set_title("Relative error")
    axes[1].set_xlabel(r"Grid level $n_x=n_y$")
    axes[1].set_ylabel("Relative error (%)")
    axes[1].set_yscale("log")
    resolutions = sorted({int(row["resolution"]) for row in rows})
    for axis in axes:
        axis.set_xticks(resolutions)
        axis.grid(True, which="major", color="#d4d4d4", linewidth=0.75)
        axis.grid(True, which="minor", color="#ededed", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="best")
    axes[1].legend(frameon=False, loc="best")
    figure.suptitle(
        "Updated-Lagrangian Cook membrane convergence\n"
        "Direct boundary constraints, traction = 6.25 N/mm",
        fontsize=14)
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--result-root", type=Path, default=DEFAULT_RESULT_ROOT,
        help="New-run result directory containing per-case summary.json files.")
    source.add_argument(
        "--data", type=Path,
        help="Compatibility CSV input with historical convergence data.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = read_rows(args.data) if args.data is not None else read_result_rows(
        args.result_root)
    print(plot_comparison(rows, args.output))


if __name__ == "__main__":
    main()
