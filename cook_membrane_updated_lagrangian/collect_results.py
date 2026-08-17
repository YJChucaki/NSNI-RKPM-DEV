"""Collect completed updated-Lagrangian Cook runs into convergence outputs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent/"results_updated_lagrangian"
REFERENCE = 6.9253


def read_summary(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(" = ", 1)
        result[key] = value
    return result


def main() -> None:
    summaries = [
        read_summary(path) for path in sorted(
            ROOT.glob("NSRKPMDEV-UL-Cook-*x*-traction6.25/run_summary.txt"),
            key=lambda item: int(item.parent.name.split("-")[3].split("x")[0]))
    ]
    if not summaries:
        raise RuntimeError("no completed NSRKPMDEV UL Cook runs were found")
    path = ROOT/"NSRKPMDEV-UL-Cook-convergence.csv"
    fieldnames = list(dict.fromkeys(
        key for summary in summaries for key in summary))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    resolution = np.array([float(item["nx"]) for item in summaries])
    tip = np.array([
        float(item["tip_vertical_displacement_mm"]) for item in summaries])
    error = 100.0*np.abs(tip-REFERENCE)/REFERENCE
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    axes[0].plot(resolution, tip, "o-", label="NSRKPMDEV UL")
    axes[0].axhline(REFERENCE, color="black", linestyle="--",
                    label=f"reference {REFERENCE:g} mm")
    axes[0].set_xlabel("resolution $n_x=n_y$")
    axes[0].set_ylabel("$u_y(C)$ [mm]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].loglog(resolution, error, "o-")
    axes[1].set_xlabel("resolution $n_x=n_y$")
    axes[1].set_ylabel("tip displacement error [%]")
    axes[1].grid(True, which="both", alpha=0.3)
    figure.suptitle("Updated-Lagrangian Cook membrane convergence")
    figure.savefig(ROOT/"NSRKPMDEV-UL-Cook-convergence.png", dpi=220)
    plt.close(figure)
    print(path)


if __name__ == "__main__":
    main()
