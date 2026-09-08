"""Plot current punch load-step VTU results in the reference-figure style."""

from __future__ import annotations

import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
PRESSURES = (80.0, 160.0, 240.0, 320.0)
GRID_NODES = (9, 17, 33)
REFERENCES = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}
PRESSURE_COLORS = {
    80.0: "#000000",
    160.0: "#3f56b5",
    240.0: "#e52b16",
    320.0: "#2f7d20",
}
LINESTYLES = {"NIRKPM": "-.", "NSRKPM": "--", "NSRKPMDEV": "-"}
MARKERS = {"NIRKPM": "s", "NSRKPM": "o", "NSRKPMDEV": "d"}


def compression_from_vtu(path: Path) -> float:
    displacement = None
    points = None
    for _, element in ET.iterparse(path, events=("end",)):
        if element.tag.endswith("DataArray"):
            if element.get("Name") == "displacement":
                displacement = [float(value) for value in (element.text or "").split()]
            elif element.get("Name") == "Points":
                points = [float(value) for value in (element.text or "").split()]
        if displacement is not None and points is not None:
            break
    if displacement is None or points is None or len(displacement) != len(points):
        raise ValueError(f"cannot read displacement and points from {path}")
    target = (0.0, 0.0, 0.5)
    number_of_points = len(points) // 3
    top_center = min(
        range(number_of_points),
        key=lambda index: sum(
            (points[3 * index + component] - target[component]) ** 2
            for component in range(3)),
    )
    return -100.0 * displacement[3 * top_center + 2]


def read_rows(root: Path) -> list[dict]:
    rows = []
    case_pattern = re.compile(r"^(NIRKPM|NSRKPM|NSRKPMDEV)-.*-(9|17|33)x\d+x\d+-p320MPa-")
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        match = case_pattern.match(folder.name)
        if not match:
            continue
        method, grid_text = match.groups()
        grid = int(grid_text)
        for pressure in PRESSURES:
            files = list((folder / "load_steps").glob(
                f"step_*_p{pressure:012.6f}MPa.vtu"))
            if not files:
                continue
            compression = compression_from_vtu(files[0])
            reference = REFERENCES[pressure]
            rows.append({
                "method": method,
                "grid": grid,
                "pressure_mpa": pressure,
                "compression_percent": compression,
                "reference_percent": reference,
                "absolute_error_pp": abs(compression - reference),
            })
    return rows


def write_data(rows: list[dict], path: Path) -> None:
    fields = ["method", "grid", "pressure_mpa", "compression_percent",
              "reference_percent", "absolute_error_pp"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["pressure_mpa"], item["method"], item["grid"])):
            writer.writerow({field: row[field] for field in fields})


def plot(rows: list[dict], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10.2, 6.4))
    for pressure in PRESSURES:
        color = PRESSURE_COLORS[pressure]
        for method in METHODS:
            selected = sorted(
                (row for row in rows
                 if row["method"] == method and row["pressure_mpa"] == pressure),
                key=lambda item: item["grid"],
            )
            if not selected:
                continue
            axis.plot(
                [row["grid"] for row in selected],
                [row["compression_percent"] for row in selected],
                color=color,
                linestyle=LINESTYLES[method],
                marker=MARKERS[method],
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.4,
                markersize=7.5,
                linewidth=1.8,
                label="_nolegend_",
            )
        axis.axhline(REFERENCES[pressure], color="0.15", linestyle=(0, (4, 4)),
                     linewidth=1.2, label="_nolegend_")
    axis.set_xticks(GRID_NODES)
    axis.set_xlabel("Full-model nodes per 2 mm side")
    axis.set_ylabel("Compression level [%]")
    axis.set_ylim(0, 72)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    method_handles = [
        Line2D([0], [0], color="black", linestyle=LINESTYLES[method],
               marker=MARKERS[method], markerfacecolor="white", markeredgecolor="black",
               markeredgewidth=1.2, linewidth=1.8, markersize=7, label=method)
        for method in METHODS
    ]
    pressure_handles = [
        Line2D([0], [0], color=PRESSURE_COLORS[pressure], linewidth=1.8,
               label=f"P = {pressure:g} MPa")
        for pressure in PRESSURES
    ]
    axis.legend(handles=method_handles + pressure_handles, loc="center left",
                bbox_to_anchor=(1.02, 0.5), frameon=False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, bbox_inches="tight")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    case_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=case_root / "result")
    parser.add_argument("--output-dir", type=Path, default=case_root / "plot")
    args = parser.parse_args()
    rows = read_rows(args.result_root)
    expected = len(METHODS) * len(GRID_NODES) * len(PRESSURES)
    if not rows:
        raise SystemExit(f"no current result summaries found in {args.result_root}")
    if len(rows) < expected:
        present = {(row["method"], row["grid"], row["pressure_mpa"]) for row in rows}
        missing = [
            (method, grid, pressure)
            for method in METHODS for grid in GRID_NODES for pressure in PRESSURES
            if (method, grid, pressure) not in present
        ]
        print(f"note: {len(missing)} current result points are absent; corresponding curves are left open")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_data(rows, args.output_dir / "three_methods_reference_convergence.csv")
    plot(rows, args.output_dir / "three_methods_reference_convergence.png")
    print(f"wrote {args.output_dir / 'three_methods_reference_convergence.png'}")


if __name__ == "__main__":
    main()
