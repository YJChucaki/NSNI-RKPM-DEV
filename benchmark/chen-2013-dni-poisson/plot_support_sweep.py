"""Summarize uniform-grid nodal-load convergence over support sizes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
CASES = ((1.5, "1p5"), (1.75, "1p75"), (2.0, "2p0"), (2.5, "2p5"))
METHODS = ("NIRKPM", "NITI-SO", "NSRKPM", "NSRKPMDEV")
STYLES = {
    "NIRKPM": dict(color="black", marker="o", linestyle="-"),
    "NITI-SO": dict(color="tab:red", marker="D", linestyle="-"),
    "NSRKPM": dict(color="tab:orange", marker="s", linestyle="-"),
    "NSRKPMDEV": dict(color="tab:blue", marker="x", linestyle="--"),
}
OUTPUT_DIR = SCRIPT_DIR / "results_four_methods_exponential_uniform_nodal_support_sweep"
PLOT_DIR = SCRIPT_DIR / "png_four_methods_exponential_uniform_nodal_support_sweep"


def load_rows() -> list[dict]:
    rows = []
    for support, tag in CASES:
        result_dir = (
            SCRIPT_DIR
            / f"results_four_methods_exponential_uniform_nodal_support_{tag}")
        with (result_dir / "run_parameters.json").open(encoding="utf-8") as stream:
            parameters = json.load(stream)
        with (result_dir / "convergence.csv").open(encoding="utf-8") as stream:
            convergence = list(csv.DictReader(stream))
        for method in METHODS:
            selected = [row for row in convergence if row["method"] == method]
            finest = max(selected, key=lambda row: int(row["nx"]))
            rows.append({
                "support_factor": support,
                "method": method,
                "L2_fitted_rate": parameters["fitted_rates"][method]["L2"],
                "H1_fitted_rate": parameters["fitted_rates"][method]["H1"],
                "finest_grid": int(finest["nx"]),
                "finest_L2_relative_error": float(finest["L2_relative_error"]),
                "finest_H1_relative_error": float(finest["H1_relative_error"]),
            })
    return rows


def write_summary(rows: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "support_sweep_summary.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), sharex=True)
    panels = (
        (axes[0, 0], "L2_fitted_rate", "Fitted L2 rate", False),
        (axes[0, 1], "H1_fitted_rate", "Fitted H1 rate", False),
        (axes[1, 0], "finest_L2_relative_error", "41x41 relative L2 error", True),
        (axes[1, 1], "finest_H1_relative_error", "41x41 relative H1 error", True),
    )
    for axis, field, ylabel, logarithmic in panels:
        for method in METHODS:
            selected = [row for row in rows if row["method"] == method]
            x = [row["support_factor"] for row in selected]
            y = [row[field] for row in selected]
            label = method
            if method == "NSRKPMDEV":
                label += " = NSRKPM"
            axis.plot(x, y, linewidth=2.0, markersize=7.0,
                      label=label, **STYLES[method])
        if logarithmic:
            axis.set_yscale("log")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", linestyle="--", alpha=0.4)
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].set_xlabel("Support factor a/h")
    axes[1, 1].set_xlabel("Support factor a/h")
    figure.suptitle(
        "Uniform grid, nodal load: support-size sensitivity of four methods")
    figure.tight_layout()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        PLOT_DIR / "support_sweep_comparison.png", dpi=220,
        bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    rows = load_rows()
    write_summary(rows)
    plot(rows)
    print((OUTPUT_DIR / "support_sweep_summary.csv").resolve())
    print((PLOT_DIR / "support_sweep_comparison.png").resolve())


if __name__ == "__main__":
    main()
