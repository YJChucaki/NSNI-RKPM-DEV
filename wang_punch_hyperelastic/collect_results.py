"""Collect completed Wang punch cases into comparison tables and figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
REFERENCE = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}


def load_rows(root: Path):
    rows = []
    for path in root.rglob("summary.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["result_folder"] = str(path.parent.relative_to(root))
        rows.append(row)
    return sorted(rows, key=lambda item: (
        item["pressure_mpa"], item["method"], item["nodes_per_side"]))


def write_csv(rows, path):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_method_comparison(rows, path):
    pressures = sorted(set(float(row["pressure_mpa"]) for row in rows))
    figure, axis = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        # For load-response plots, retain the finest completed grid per load.
        points = []
        for pressure in pressures:
            at_load = [row for row in selected if row["pressure_mpa"] == pressure]
            if at_load:
                points.append(max(at_load, key=lambda row: row["nodes_per_side"]))
        if points:
            axis.plot([row["pressure_mpa"] for row in points],
                      [row["compression_percent"] for row in points],
                      "o-", label=method)
    reference_pressure = [item for item in pressures if item in REFERENCE]
    if reference_pressure:
        axis.plot(reference_pressure, [REFERENCE[item] for item in reference_pressure],
                  "k--", label="Figure 28 visual reference")
    axis.set_xlabel("pressure [MPa]")
    axis.set_ylabel("top-center compression [%]")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_mesh_convergence(rows, path):
    pressures = sorted(set(float(row["pressure_mpa"]) for row in rows))
    figure, axes = plt.subplots(
        1, len(pressures), figsize=(5.2*len(pressures), 4.5),
        squeeze=False, constrained_layout=True)
    for axis, pressure in zip(axes[0], pressures):
        for method in METHODS:
            selected = sorted(
                (row for row in rows if row["method"] == method
                 and row["pressure_mpa"] == pressure),
                key=lambda row: row["nodes_per_side"])
            if selected:
                axis.plot([row["nodes_per_side"] for row in selected],
                          [row["compression_percent"] for row in selected],
                          "o-", label=method)
        if pressure in REFERENCE:
            axis.axhline(REFERENCE[pressure], color="black", linestyle="--",
                         label="Figure 28 visual reference")
        axis.set_title(f"p = {pressure:g} MPa")
        axis.set_xlabel(
            "mesh level" if all(row.get("model_fraction") == "quarter"
                                for row in rows) else "nodes per side")
        axis.set_ylabel("compression [%]")
        axis.grid(True, alpha=0.3)
        axis.legend()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def plot_reference_style_convergence(rows, path):
    """Single-panel plot scaled to the currently completed result set."""
    colors = {80.0: "black", 160.0: "#4b55b6", 240.0: "#df2b18",
              320.0: "#3d7f22"}
    styles = {
        "NIRKPM": (":", "^"),
        "NSRKPM": ("--", "o"),
        "NSRKPMDEV": ("-", "D"),
    }
    figure, axis = plt.subplots(figsize=(11.2, 6.1))
    figure.subplots_adjust(left=0.09, right=0.72, bottom=0.13, top=0.96)
    completed_pressures = sorted(set(float(row["pressure_mpa"]) for row in rows))
    completed_methods = [method for method in METHODS
                         if any(row["method"] == method for row in rows)]
    for pressure in completed_pressures:
        for method in METHODS:
            selected = sorted(
                (row for row in rows if row["method"] == method
                 and float(row["pressure_mpa"]) == pressure),
                key=lambda row: row["nodes_per_side"])
            if not selected:
                continue
            line, marker = styles[method]
            axis.plot(
                [row["nodes_per_side"] for row in selected],
                [row["compression_percent"] for row in selected],
                linestyle=line, marker=marker, color=colors[pressure],
                markerfacecolor="white", markeredgecolor=colors[pressure],
                markeredgewidth=1.4, linewidth=2.0, markersize=7.5)
    maximum_result = max(float(row["compression_percent"]) for row in rows)
    visible_references = {
        pressure: value for pressure, value in REFERENCE.items()
        if value <= 1.2*maximum_result}
    for value in visible_references.values():
        axis.axhline(value, color="0.25", linestyle=(0, (4, 4)),
                     linewidth=1.2, zorder=0)
    completed_nodes = sorted(set(int(row["nodes_per_side"]) for row in rows))
    span = max(completed_nodes)-min(completed_nodes)
    padding = max(1.0, 0.08*span)
    axis.set_xlim(min(completed_nodes)-padding, max(completed_nodes)+padding)
    maximum_visible = max([maximum_result]+list(visible_references.values()))
    axis.set_ylim(0.0, 1.08*maximum_visible)
    axis.set_xticks(completed_nodes)
    axis.set_xlabel(
        "Mesh level" if all(row.get("model_fraction") == "quarter"
                            for row in rows) else "Nodes per side")
    axis.set_ylabel("Compression level [%]")
    axis.grid(False)
    pressure_handles = [Line2D(
        [0], [0], color=colors[p], linewidth=2.0,
        label=f"P = {p:g} MPa") for p in completed_pressures]
    method_handles = [Line2D(
        [0], [0], color="0.2", linestyle=styles[m][0], marker=styles[m][1],
        markerfacecolor="white", markersize=7, linewidth=2.0, label=m)
        for m in completed_methods]
    reference_handles = [Line2D(
        [0], [0], color="0.25", linestyle=(0, (4, 4)),
        label=f"{pressure:g} MPa reference ({value:g}%)")
        for pressure, value in visible_references.items()]
    first_legend = axis.legend(
        handles=pressure_handles, title="Pressure", loc="upper left",
        bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, frameon=False)
    axis.add_artist(first_legend)
    axis.legend(handles=method_handles+reference_handles, title="Formulation",
                loc="upper left", bbox_to_anchor=(1.01, 0.55),
                borderaxespad=0.0, frameon=False)
    figure.savefig(path, dpi=240)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


def write_markdown(rows, path):
    lines = ["# Wang 3-D punch benchmark — completed results", "",
             "Only successfully completed cases are included.", "",
             "| Method | Grid | Pressure (MPa) | Compression (%) | Min J | "
             "BC error (mm) | Time (s) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        error = max(row["maximum_bottom_uz_error_mm"],
                    row["maximum_top_tangential_error_mm"])
        in_plane_nodes = (
            row["mesh_level"]+1
            if row.get("model_fraction") == "quarter"
            else row["nodes_per_side"])
        grid = (f"{in_plane_nodes}x{in_plane_nodes}x"
                f"{row['nodes_through_thickness']}")
        lines.append(
            f"| {row['method']} | {grid} | {row['pressure_mpa']:g} | "
            f"{row['compression_percent']:.8g} | {row['minimum_jacobian']:.8g} | "
            f"{error:.3e} | {row['elapsed_seconds']:.1f} |")
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=HERE/"results"/"formal")
    args = parser.parse_args()
    rows = load_rows(args.root)
    if not rows:
        raise SystemExit(f"no completed summary.json files under {args.root}")
    write_csv(rows, args.root/"completed_results.csv")
    write_csv(rows, args.root/"convergence_comparison.csv")
    write_markdown(rows, args.root/"COMPLETED_RESULTS.md")
    plot_method_comparison(rows, args.root/"load_response_comparison.png")
    plot_mesh_convergence(rows, args.root/"mesh_convergence_comparison.png")
    plot_mesh_convergence(rows, args.root/"convergence_comparison.png")
    plot_reference_style_convergence(
        rows, args.root/"reference_style_convergence_comparison.png")
    print(f"Collected {len(rows)} completed cases under {args.root}")


if __name__ == "__main__":
    main()
