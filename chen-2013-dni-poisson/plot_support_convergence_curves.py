"""Compare convergence curves for four support factors, method by method."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
CASES = ((1.5, "1p5"), (1.75, "1p75"), (2.0, "2p0"), (2.5, "2p5"))
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV", "NITI-SO")
COLORS = {
    1.5: "tab:blue",
    1.75: "tab:orange",
    2.0: "tab:green",
    2.5: "tab:red",
}
OUTPUT_DIR = SCRIPT_DIR / "png_four_methods_exponential_uniform_nodal_support_sweep"


def load_data() -> dict[float, dict[str, list[dict[str, str]]]]:
    data = {}
    for support, tag in CASES:
        path = (
            SCRIPT_DIR
            / f"results_four_methods_exponential_uniform_nodal_support_{tag}"
            / "convergence.csv")
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        data[support] = {
            method: [row for row in rows if row["method"] == method]
            for method in METHODS
        }
    return data


def plot_norm(data, error_field: str, norm_label: str, filename: str) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), sharex=True)
    for axis, method in zip(axes.ravel(), METHODS):
        for support, _ in CASES:
            rows = data[support][method]
            h = np.array([float(row["h"]) for row in rows])
            error = np.array([float(row[error_field]) for row in rows])
            fitted = float(np.polyfit(np.log(h), np.log(error), 1)[0])
            axis.loglog(
                h, error, color=COLORS[support], marker="o", linewidth=2.0,
                markersize=6.5, markerfacecolor="white", markeredgewidth=1.4,
                label=rf"$a/h={support:g}$, $p={fitted:.3f}$")
        axis.invert_xaxis()
        axis.set_title(method + (" = NSRKPM" if method == "NSRKPMDEV" else ""))
        axis.set_xlabel(r"Node spacing $h$")
        axis.set_ylabel(rf"Relative {norm_label} error")
        axis.grid(True, which="both", linestyle="--", alpha=0.4)
        axis.legend(fontsize=8)
    figure.suptitle(
        rf"Uniform grid, nodal load: support comparison of relative {norm_label} convergence")
    figure.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_DIR / filename, dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    data = load_data()
    plot_norm(data, "L2_relative_error", r"$L_2$", "support_convergence_L2.png")
    plot_norm(data, "H1_relative_error", r"gradient $H^1$ seminorm",
              "support_convergence_H1.png")
    print((OUTPUT_DIR / "support_convergence_L2.png").resolve())
    print((OUTPUT_DIR / "support_convergence_H1.png").resolve())


if __name__ == "__main__":
    main()
