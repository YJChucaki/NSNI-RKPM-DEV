"""Plot compression convergence of the three RKPM methods toward the
Figure-28 reference values, for each applied pressure and mesh level.

Data are read directly from every ``*/summary.json`` below the result root,
so re-running after a backfill run picks up the new cases automatically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ["NIRKPM", "NSRKPM", "NSRKPMDEV"]
PRESSURES = [80.0, 160.0, 240.0, 320.0]
LEVELS = [4, 8, 12, 16]
COLORS = {"NIRKPM": "#1f77b4", "NSRKPM": "#d62728", "NSRKPMDEV": "#2ca02c"}
MARKERS = {"NIRKPM": "o", "NSRKPM": "s", "NSRKPMDEV": "^"}
REFERENCE_COMPRESSION = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}


def load_cases(result_root: Path):
    cases = []
    for summary_path in sorted(result_root.glob("*/summary.json")):
        d = json.loads(summary_path.read_text(encoding="utf-8"))
        cases.append({
            "method": d["method"],
            "level": int(d["full_level"]),
            "pressure": float(d["pressure_mpa"]),
            "compression": float(d["compression_percent"]),
            "reference": float(d["figure_28_visual_reference_percent"]),
        })
    return cases


def build_matrix(cases):
    """Return compression[method][pressure] = {level: value}."""
    matrix = {m: {p: {} for p in PRESSURES} for m in METHODS}
    for c in cases:
        if c["method"] in matrix and c["pressure"] in matrix[c["method"]]:
            matrix[c["method"]][c["pressure"]][c["level"]] = c["compression"]
    return matrix


def write_table(cases, output: Path):
    rows = sorted(
        cases,
        key=lambda c: (c["pressure"], c["method"], c["level"]))
    lines = ["method,level,pressure_mpa,compression_percent,reference_percent,error_percent"]
    for c in rows:
        error = c["compression"] - c["reference"]
        lines.append(
            f"{c['method']},{c['level']},{c['pressure']:.1f},"
            f"{c['compression']:.6f},{c['reference']:.1f},{error:.6f}")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output}")


def plot(matrix, output: Path, missing: dict):
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), sharex=True, sharey=False)
    figure.suptitle(
        "Half-symmetry Wang 3-D punch: compression vs. mesh level "
        "(updated Lagrangian, penalty BC)",
        fontsize=14)

    for ax, pressure in zip(axes.ravel(), PRESSURES):
        reference = REFERENCE_COMPRESSION[pressure]
        for method in METHODS:
            values = matrix[method][pressure]
            levels = sorted(levels for levels in values if levels in LEVELS)
            if not levels:
                continue
            comp = [values[level] for level in levels]
            ax.plot(levels, comp, color=COLORS[method], marker=MARKERS[method],
                    markersize=7, linewidth=1.8, label=method)
            for level, value in zip(levels, comp):
                ax.annotate(f"{value:.1f}", (level, value),
                            textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=8,
                            color=COLORS[method])

        ax.axhline(reference, color="black", linestyle="--", linewidth=1.4,
                   label="_nolegend_")
        ax.set_title(
            f"p = {pressure:.0f} MPa (reference {reference:.0f}%)",
            fontsize=12)
        ax.set_xlabel("mesh level")
        ax.set_ylabel("compression [%]")
        ax.grid(True, alpha=0.3)
        ax.set_xticks(LEVELS)
        ax.set_xticklabels([str(level) for level in LEVELS])
        ax.margins(x=0.15)

    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=11,
                  frameon=True)
    figure.tight_layout(rect=(0, 0.05, 1, 0.97))
    figure.savefig(output, dpi=230)
    plt.close(figure)
    print(f"wrote {output}")

    for pressure in PRESSURES:
        for method, level in missing.get(pressure, []):
            print(f"  [missing] p={pressure:.0f} {method} level={level}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-root", type=Path,
        default=Path(__file__).resolve().parent / "results_half_ul_recomputed_20260817")
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).resolve().parent / "results_half_ul_recomputed_20260817")
    arguments = parser.parse_args()

    cases = load_cases(arguments.result_root)
    if not cases:
        raise SystemExit(f"no summary.json found below {arguments.result_root}")
    matrix = build_matrix(cases)

    missing = {p: [] for p in PRESSURES}
    for pressure in PRESSURES:
        for method in METHODS:
            for level in LEVELS:
                if level not in matrix[method][pressure]:
                    missing[pressure].append((method, level))
    total_missing = sum(len(v) for v in missing.values())
    print(
        f"loaded {len(cases)} cases; "
        f"missing level-4/8/12/16 points: {total_missing}")

    arguments.output_root.mkdir(parents=True, exist_ok=True)
    write_table(cases, arguments.output_root / "convergence_table.csv")
    plot(matrix, arguments.output_root / "convergence_level_comparison.png", missing)


if __name__ == "__main__":
    main()
