"""Plot full-model compression against mesh level from ``summary.json`` files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
# METHODS = ("NSRKPM", "NSRKPMDEV")
PRESSURES = (80.0, 160.0, 240.0, 320.0)
LEVELS = (8, 16, 32)
REFERENCE = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}
COLORS = {"NIRKPM": "#1f77b4", "NSRKPM": "#d62728", "NSRKPMDEV": "#2ca02c"}
MARKERS = {"NIRKPM": "o", "NSRKPM": "s", "NSRKPMDEV": "^"}


def load_summaries(root: Path) -> list[dict]:
    rows = []
    for path in sorted(root.glob("*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        # Results written before the framework field was introduced are also
        # produced by this benchmark.  Reject only explicitly different data.
        if data.get("framework", "src-only") != "src-only":
            continue
        if data.get("state_validation_passed") is False:
            continue
        rows.append(data)
    return rows


def write_table(rows: list[dict], path: Path) -> None:
    lines = [
        "method,level,pressure_mpa,compression_percent,reference_percent,error_percent"
    ]
    for row in sorted(rows, key=lambda item: (
            float(item["pressure_mpa"]), item["method"], int(item["full_level"]))):
        pressure = float(row["pressure_mpa"])
        reference = REFERENCE.get(pressure, float("nan"))
        error = float(row["compression_percent"]) - reference
        lines.append(
            f"{row['method']},{int(row['full_level'])},{pressure:g},"
            f"{float(row['compression_percent']):.9g},{reference:g},{error:.9g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot(rows: list[dict], image: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), sharex=True)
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
            axis.plot(
                [int(row["full_level"]) for row in selected],
                [float(row["compression_percent"]) for row in selected],
                color=COLORS[method], marker=MARKERS[method], linewidth=1.8,
                label=method,
            )
        axis.axhline(REFERENCE[pressure], color="0.2", linestyle="--", linewidth=1.1)
        axis.set_title(f"p = {pressure:g} MPa; reference = {REFERENCE[pressure]:g}%")
        axis.set_xticks(LEVELS)
        axis.set_xlabel("full level")
        axis.set_ylabel("top-center compression [%]")
        axis.grid(True, alpha=0.28)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(handles, labels)
    figure.suptitle("Full 3-D punch: Updated-Lagrangian compression convergence")
    figure.tight_layout()
    image.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(image, dpi=220)
    plt.close(figure)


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
        raise SystemExit(f"no src-only summary.json files below {args.result_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(rows, args.output_dir / "convergence.csv")
    plot(rows, args.output_dir / "level_convergence.png")


if __name__ == "__main__":
    main()
