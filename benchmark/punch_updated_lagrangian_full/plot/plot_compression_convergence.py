"""Plot mesh compression-rate convergence from current arc-length results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CASE_ROOT = Path(__file__).resolve().parents[1]
PRESSURES = (80.0, 160.0, 240.0, 320.0)
METHODS = ("NSRKPM", "NSRKPMDEV")
MESH_NAMES = {"punch_tet4_uniform_9", "punch_tet4_uniform_17",
              "punch_tet4_uniform_33"}
COLORS = {"NSRKPM": "#d62728", "NSRKPMDEV": "#2ca02c"}
MARKERS = {"NSRKPM": "o", "NSRKPMDEV": "^"}


def load_rows(root: Path) -> list[dict]:
    rows = []
    for path in root.glob("*/summary.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        mesh = Path(row.get("mesh", "")).stem
        if (row.get("iteration_method") == "arc_length"
                and row.get("method") in METHODS
                and mesh in MESH_NAMES):
            row["mesh_name"] = mesh
            rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("method", "mesh", "full_level", "pressure_mpa",
              "compression_percent")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (
                float(item["pressure_mpa"]), item["method"],
                int(item["full_level"]))):
            writer.writerow({
                "method": row["method"],
                "mesh": row["mesh_name"],
                "full_level": row["full_level"],
                "pressure_mpa": row["pressure_mpa"],
                "compression_percent": row["compression_percent"],
            })


def plot(rows: list[dict], path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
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
                [int(row["full_level"])+1 for row in selected],
                [float(row["compression_percent"]) for row in selected],
                color=COLORS[method], marker=MARKERS[method], linewidth=1.8,
                label=method,
            )
        axis.set_title(f"p = {pressure:g} MPa")
        axis.set_xlabel("Grid nodes per in-plane edge")
        axis.set_ylabel("Top-center compression (%)")
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.suptitle("Punch compression-rate mesh convergence (arc-length)")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=CASE_ROOT / "result")
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT / "plot")
    args = parser.parse_args()
    rows = load_rows(args.result_root)
    if not rows:
        raise SystemExit("no current arc-length summaries found")
    write_csv(rows, args.output_dir / "compression_convergence.csv")
    plot(rows, args.output_dir / "compression_convergence.png")
    print(args.output_dir / "compression_convergence.png")


if __name__ == "__main__":
    main()
