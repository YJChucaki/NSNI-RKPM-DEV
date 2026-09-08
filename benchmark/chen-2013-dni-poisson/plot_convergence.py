"""Plot relative L2/H1 convergence for the scalar RKPM methods."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
METHODS = ("NIRKPM", "NITI-SO", "NSRKPM")
STYLES = {
    "NIRKPM": dict(color="black", marker="o", linestyle="-"),
    "NITI-SO": dict(color="tab:red", marker="D", linestyle="-"),
    "NSRKPM": dict(color="tab:orange", marker="s", linestyle="-"),
}


def load_results(path: Path) -> dict[str, dict[str, np.ndarray]]:
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No convergence records in {path}")
    data: dict[str, dict[str, np.ndarray]] = {}
    fields = ("h", "L2_relative_error", "H1_relative_error",
              "L2_adjacent_rate", "H1_adjacent_rate")
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        if not selected:
            continue
        data[method] = {
            field: np.array([float(row[field]) for row in selected])
            for field in fields
        }
    return data


def plot_panel(axis, data: dict[str, dict[str, np.ndarray]], error_field: str,
               rate_field: str, ylabel: str, reference_power: float) -> None:
    reference_h = None
    reference_error = None
    for method in METHODS:
        if method not in data:
            continue
        h = data[method]["h"]
        error = data[method][error_field]
        fitted = float(np.polyfit(np.log(h), np.log(error), 1)[0])
        style = STYLES[method]
        label = rf"{method} (fit $p={fitted:.3f}$)"
        axis.loglog(h, error, linewidth=2.0, markersize=7,
                    markerfacecolor="white", markeredgewidth=1.5,
                    label=label, **style)
        if reference_h is None:
            order = np.argsort(h)
            reference_h = h[order]
            reference_error = error[order]

        rates = data[method][rate_field]
        vertical_offset = 8 if method == "NIRKPM" else -16
        for index in range(1, h.size):
            x = np.sqrt(h[index-1]*h[index])
            y = np.sqrt(error[index-1]*error[index])
            axis.annotate(rf"$p={rates[index]:.2f}$", (x, y),
                          xytext=(3, vertical_offset),
                          textcoords="offset points", fontsize=8,
                          color=style["color"])

    if reference_h is not None and reference_error is not None:
        reference = reference_error[0]*(reference_h/reference_h[0])**reference_power
        axis.loglog(reference_h, reference, ":", color="0.4", linewidth=1.6,
                    label=rf"Reference $O(h^{{{reference_power:g}}})$")
    axis.set_xlabel(r"Node spacing $h$")
    axis.set_ylabel(ylabel)
    axis.grid(True, which="both", linestyle="--", alpha=0.4)
    axis.legend(fontsize=8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=(SCRIPT_DIR / "results_four_methods_chen2013_nonuniform"
                 / "convergence.csv"))
    parser.add_argument(
        "--output", type=Path,
        default=(SCRIPT_DIR / "png_four_methods_chen2013_nonuniform"
                 / "relative_error_convergence.png"))
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    data = load_results(args.input)
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    plot_panel(
        axes[0], data, "L2_relative_error", "L2_adjacent_rate",
        r"Relative $L_2$ error", 2.0)
    plot_panel(
        axes[1], data, "H1_relative_error", "H1_adjacent_rate",
        r"Relative gradient $H^1$ seminorm error", 1.0)
    title = args.title
    if title is None:
        parameters_path = args.input.parent / "run_parameters.json"
        if parameters_path.exists():
            with parameters_path.open(encoding="utf-8") as stream:
                parameters = json.load(stream)
            mesh_label = parameters.get("mesh_type", "unknown")
            solution_label = parameters.get("exact_solution", "manufactured solution")
            title = f"{solution_label}: {mesh_label} nodes"
        else:
            title = "Scalar Poisson convergence comparison"
    figure.suptitle(title)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
