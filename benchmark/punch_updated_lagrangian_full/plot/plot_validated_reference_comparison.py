"""Compare accepted src-only punch states with Figure-28 visual references."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_level_convergence import LEVELS, METHODS, PRESSURES, REFERENCE, load_summaries


def main() -> None:
    case_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=case_root / "result")
    parser.add_argument("--output-dir", type=Path, default=case_root / "plot")
    args = parser.parse_args()
    rows = [
        row for row in load_summaries(args.result_root)
        if int(row["full_level"]) in LEVELS
        and row["method"] in METHODS
        and float(row["pressure_mpa"]) in PRESSURES
    ]
    if not rows:
        raise SystemExit(f"no accepted src-only states below {args.result_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True)
    errors = []
    for axis, pressure in zip(axes.ravel(), PRESSURES):
        for method in METHODS:
            selected = sorted(
                (row for row in rows
                 if row["method"] == method
                 and float(row["pressure_mpa"]) == pressure),
                key=lambda item: int(item["full_level"]),
            )
            if not selected:
                continue
            levels = [int(row["full_level"]) for row in selected]
            values = [float(row["compression_percent"]) for row in selected]
            axis.plot(levels, values, marker="o", linewidth=1.6, label=method)
            errors.extend((method, pressure, level, value - REFERENCE[pressure])
                          for level, value in zip(levels, values))
        axis.axhline(REFERENCE[pressure], color="0.2", linestyle="--", linewidth=1.1)
        axis.set_title(f"p = {pressure:g} MPa")
        axis.set_xticks(LEVELS)
        axis.set_xlabel("full level")
        axis.set_ylabel("compression [%]")
        axis.grid(True, alpha=0.28)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(handles, labels)
    figure.suptitle("Accepted punch states vs. Figure-28 visual references")
    figure.tight_layout()
    figure.savefig(args.output_dir / "validated_reference_comparison.png", dpi=220)
    plt.close(figure)
    (args.output_dir / "validated_reference_errors.csv").write_text(
        "method,pressure_mpa,level,signed_error_percent\n" +
        "\n".join(f"{m},{p:g},{level},{error:.9g}" for m, p, level, error in errors) +
        "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
