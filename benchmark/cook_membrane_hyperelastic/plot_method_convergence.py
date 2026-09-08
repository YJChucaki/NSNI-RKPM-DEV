"""Compare Cook membrane convergence for NIRKPM, NSRKPM and NSRKPMDEV."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
STYLES = {
    "NIRKPM": ("black", "o"),
    "NSRKPM": ("tab:blue", "s"),
    "NSRKPMDEV": ("tab:red", "^"),
}
REFERENCE = 6.9253


def load_rows(root: Path, method: str) -> list[dict]:
    rows = []
    pattern = re.compile(rf"^{method}-Cook-(\d+)x(\d+)-traction6\.25$")
    for folder in root.glob(f"{method}-Cook-*-traction6.25"):
        if not pattern.match(folder.name):
            continue
        summary = folder/"run_summary.txt"
        if not summary.exists():
            continue
        row = {}
        for line in summary.read_text(encoding="utf-8").splitlines():
            if " = " in line:
                key, value = line.split(" = ", 1)
                row[key] = value
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"no completed {method} traction6.25 cases in {root}")
    rows.sort(key=lambda row: int(row["nx"]))
    return rows


def plot_comparison(root: Path) -> tuple[Path, Path]:
    data = {method: load_rows(root, method) for method in METHODS}
    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    for method in METHODS:
        rows = data[method]
        levels = np.array([int(row["nx"]) for row in rows])
        tip = np.array([float(row["tip_vertical_displacement_mm"]) for row in rows])
        error = np.array([float(row["tip_relative_error_percent"]) for row in rows])
        color, marker = STYLES[method]
        axes[0].plot(levels, tip, color=color, marker=marker, label=method)
        axes[1].semilogy(levels, error, color=color, marker=marker, label=method)
    axes[0].axhline(
        REFERENCE, color="0.45", linestyle="--",
        label=f"reference {REFERENCE:g} mm")
    axes[0].set_xlabel("level resolution $n_x=n_y$")
    axes[0].set_ylabel("$u_y(C)$ [mm]")
    axes[1].set_xlabel("level resolution $n_x=n_y$")
    axes[1].set_ylabel("relative error in $u_y(C)$ [%]")
    for axis in axes:
        axis.set_xticks(sorted({int(row["nx"]) for rows in data.values() for row in rows}))
        axis.grid(True, alpha=0.25)
        axis.legend()
    enforcement = data[METHODS[0]][0].get("boundary_enforcement", "boundary constraints")
    figure.suptitle(f"Cook membrane convergence — {enforcement}")
    image = root/"Cook-method-convergence-comparison.png"
    figure.savefig(image, dpi=240)
    plt.close(figure)

    table = root/"Cook-method-convergence-comparison.csv"
    fields = [
        "method", "nx", "ny", "displacement_dofs",
        "tip_vertical_displacement_mm", "tip_relative_error_percent",
        "reconstructed_clamp_error_mm", "minimum_jacobian",
    ]
    with table.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method in METHODS:
            for row in data[method]:
                writer.writerow({field: row[field] for field in fields})
    return image, table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path(__file__).resolve().parent/"results"/"direct")
    arguments = parser.parse_args()
    image, table = plot_comparison(arguments.root)
    print(f"Comparison plot: {image}")
    print(f"Comparison table: {table}")


if __name__ == "__main__":
    main()
