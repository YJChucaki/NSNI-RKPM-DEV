"""Plot stiffness-operator error and stabilization magnitude diagnostics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
STYLES = {
    "NIRKPM": dict(color="black", marker="o", linestyle="-"),
    "NSRKPM": dict(color="tab:orange", marker="s", linestyle="-"),
    "NSRKPMDEV": dict(color="tab:blue", marker="x", linestyle="--"),
}


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No operator-accuracy records in {path}")
    return rows


def plot_operator_error(rows: list[dict[str, str]], output: Path) -> None:
    h = np.array([float(row["h"]) for row in rows])
    figure, axis = plt.subplots(figsize=(7.4, 5.5))
    for method in METHODS:
        error = np.array([
            float(row[f"{method}_full_error"]) for row in rows])
        fitted = float(np.polyfit(np.log(h), np.log(error), 1)[0])
        label = rf"{method} (fit $p={fitted:.3f}$)"
        if method == "NSRKPMDEV":
            label += " = NSRKPM for scalar Poisson"
        axis.loglog(
            h, error, linewidth=2.1, markersize=7,
            markerfacecolor="white", markeredgewidth=1.4,
            label=label, **STYLES[method])
    axis.set_xlabel(r"Node spacing $h$")
    axis.set_ylabel(r"Relative operator deviation $\|K-K^{ref}\|_F/\|K^{ref}\|_F$")
    axis.set_title("Relative stiffness-operator error vs node spacing")
    axis.grid(True, which="both", linestyle="--", alpha=0.4)
    axis.legend(fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=230, bbox_inches="tight")
    plt.close(figure)


def plot_stabilization(rows: list[dict[str, str]], output: Path) -> None:
    h = np.array([float(row["h"]) for row in rows])
    stab_ref = np.array([
        float(row["NSRKPM_stab_over_ref"]) for row in rows])
    stab_base = np.array([
        float(row["NSRKPM_stab_over_base"]) for row in rows])
    fitted_ref = float(np.polyfit(np.log(h), np.log(stab_ref), 1)[0])
    fitted_base = float(np.polyfit(np.log(h), np.log(stab_base), 1)[0])
    figure, axis = plt.subplots(figsize=(7.4, 5.5))
    axis.loglog(
        h, stab_ref, "o-", color="black", linewidth=2.1, markersize=7,
        markerfacecolor="white",
        label=rf"$\|K^{{stab}}\|_F/\|K^{{ref}}\|_F$ (fit $p={fitted_ref:.3f}$)")
    axis.loglog(
        h, stab_base, "s--", color="tab:orange", linewidth=2.1,
        markersize=7, markerfacecolor="white",
        label=rf"$\|K^{{stab}}\|_F/\|K^{{NI}}\|_F$ (fit $p={fitted_base:.3f}$)")
    axis.set_xlabel(r"Node spacing $h$")
    axis.set_ylabel("Relative stabilization magnitude")
    axis.set_title("NSRKPM stabilization magnitude vs node spacing")
    axis.grid(True, which="both", linestyle="--", alpha=0.4)
    axis.legend(fontsize=9)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=230, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=(SCRIPT_DIR / "results_stiffness_operator_accuracy_square"
                 / "operator_accuracy.csv"))
    parser.add_argument(
        "--output-dir", type=Path,
        default=SCRIPT_DIR / "png_stiffness_operator_accuracy_square")
    args = parser.parse_args()
    rows = load_rows(args.input)
    operator_output = args.output_dir / "relative_stiffness_operator_error.png"
    stabilization_output = args.output_dir / "stabilization_magnitude.png"
    plot_operator_error(rows, operator_output)
    plot_stabilization(rows, stabilization_output)
    print(f"Saved: {operator_output.resolve()}")
    print(f"Saved: {stabilization_output.resolve()}")


if __name__ == "__main__":
    main()
