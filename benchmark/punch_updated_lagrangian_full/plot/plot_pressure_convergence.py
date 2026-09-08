"""Plot pressure-compression convergence from the current arc-length run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CASE_ROOT = Path(__file__).resolve().parents[1]
MESH_NAMES = {"punch_tet4_uniform_9", "punch_tet4_uniform_17",
              "punch_tet4_uniform_33"}
COLORS = {"NSRKPM": "#d62728", "NSRKPMDEV": "#2ca02c"}
MARKERS = {"NSRKPM": "o", "NSRKPMDEV": "^"}


def load_current_summaries(root: Path) -> list[dict]:
    rows = []
    for path in root.glob("*/summary.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        mesh = Path(row.get("mesh", "")).stem
        if (row.get("iteration_method") == "arc_length"
                and row.get("method") in COLORS
                and mesh in MESH_NAMES):
            rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("method", "mesh", "full_level", "pressure_mpa",
              "compression_percent", "minimum_integration_jacobian")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (
                item["method"], int(item["full_level"]),
                float(item["pressure_mpa"]))):
            writer.writerow({
                "method": row["method"],
                "mesh": Path(row["mesh"]).name,
                "full_level": row["full_level"],
                "pressure_mpa": row["pressure_mpa"],
                "compression_percent": row["compression_percent"],
                "minimum_integration_jacobian": row[
                    "minimum_integration_jacobian"],
            })


def plot(rows: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 6.0), constrained_layout=True)
    for method in COLORS:
        selected = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda item: (int(item["full_level"]),
                              float(item["pressure_mpa"])),
        )
        if not selected:
            continue
        groups = {}
        for row in selected:
            groups.setdefault(int(row["full_level"]), []).append(row)
        for level, group in groups.items():
            group.sort(key=lambda item: float(item["pressure_mpa"]))
            axis.plot(
                [float(item["pressure_mpa"]) for item in group],
                [float(item["compression_percent"]) for item in group],
                color=COLORS[method], marker=MARKERS[method], linewidth=1.8,
                label=f"{method}, level={level}",
            )
    axis.set_xlabel("Applied pressure (MPa)")
    axis.set_ylabel("Top-center compression (%)")
    axis.set_title("Punch pressure-compression convergence (arc-length)")
    axis.grid(True, linestyle="--", alpha=0.35)
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=CASE_ROOT / "result")
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT / "plot")
    args = parser.parse_args()
    rows = load_current_summaries(args.result_root)
    if not rows:
        raise SystemExit("no current arc-length summaries found")
    write_csv(rows, args.output_dir / "pressure_convergence.csv")
    plot(rows, args.output_dir / "pressure_convergence.png")
    print(args.output_dir / "pressure_convergence.png")


if __name__ == "__main__":
    main()
