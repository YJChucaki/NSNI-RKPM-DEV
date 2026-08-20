"""Create compact tables and comparison figures from saved punch cases."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
REFERENCE = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}
PRESSURE_COLORS = {
    80.0: "black",
    160.0: "#4556b3",
    240.0: "#dc2f18",
    320.0: "#3d7f20",
}
METHOD_STYLES = {
    "NIRKPM": ("-.", "s"),
    "NSRKPM": ("--", "o"),
    "NSRKPMDEV": ("-", "d"),
}


def read_history(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]


def load_cases(root, levels):
    cases = []
    for path in sorted(root.glob("*/summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["full_level"] not in levels:
            continue
        history = read_history(path.parent/"newton_history.csv")
        row["result_folder"] = str(path.parent)
        row["final_relative_residual"] = history[-1]["relative_residual"]
        row["maximum_newton_iteration"] = int(max(
            int(item["iteration"]) for item in history))
        row["history"] = history
        cases.append(row)
    return sorted(
        cases,
        key=lambda item: (
            item["full_level"], item["pressure_mpa"],
            METHODS.index(item["method"])))


def write_case_summary(root, cases):
    fields = [
        "method", "full_level", "grid_nx_ny_nz", "nodes", "dofs",
        "pressure_mpa", "top_center_uz_mm", "compression_percent",
        "figure_28_visual_reference_percent", "minimum_integration_jacobian",
        "maximum_integration_jacobian", "minimum_integration_pressure_mpa",
        "maximum_integration_pressure_mpa", "final_relative_residual",
        "maximum_newton_iteration", "accepted_load_steps",
        "rejected_load_steps", "maximum_bottom_uz_error_mm",
        "maximum_top_tangent_error_mm", "maximum_symmetry_ux_error_mm",
        "elapsed_seconds", "result_folder",
    ]
    with (root/"recomputed_case_summary.csv").open(
            "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            writer.writerow({field: case[field] for field in fields})


def plot_load_compression(root, cases):
    figure, axis = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    level_four = [case for case in cases if case["full_level"] == 4]
    for method in METHODS:
        selected = [case for case in level_four if case["method"] == method]
        axis.plot(
            [case["pressure_mpa"] for case in selected],
            [case["compression_percent"] for case in selected],
            "o-", linewidth=1.8, markersize=5.5, label=f"{method}, level 4")
    pressures = sorted(REFERENCE)
    axis.plot(
        pressures, [REFERENCE[pressure] for pressure in pressures],
        "k--s", linewidth=1.4, markersize=4.5,
        label="_nolegend_")
    axis.set_xlabel("applied pressure [MPa]")
    axis.set_ylabel("top-center compression [%]")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.savefig(root/"load_compression_comparison.png", dpi=240)
    plt.close(figure)


def plot_nodes_comparison_reference_style(root, cases):
    """Match the supplied nodes-per-side comparison-plot convention."""
    figure, axis = plt.subplots(figsize=(10.2, 6.4), constrained_layout=True)
    for pressure in sorted(REFERENCE):
        color = PRESSURE_COLORS[pressure]
        for method in METHODS:
            selected = sorted(
                (case for case in cases
                 if case["method"] == method
                 and case["pressure_mpa"] == pressure),
                key=lambda case: case["full_level"])
            if not selected:
                continue
            line_style, marker = METHOD_STYLES[method]
            axis.plot(
                [case["full_level"]+1 for case in selected],
                [case["compression_percent"] for case in selected],
                linestyle=line_style, marker=marker, color=color,
                linewidth=1.7, markersize=7.0, markerfacecolor="white",
                markeredgewidth=1.4, label="_nolegend_")
        axis.axhline(
            REFERENCE[pressure], color="black", linestyle=(0, (4, 4)),
            linewidth=1.25, alpha=0.85,
            label="_nolegend_")

    available_nodes = sorted({case["full_level"]+1 for case in cases})
    axis.set_xticks(available_nodes)
    axis.set_xlim(min(available_nodes)-0.7, max(available_nodes)+0.7)
    axis.set_ylim(bottom=0.0)
    axis.set_xlabel("Full-model nodes per 2 mm side")
    axis.set_ylabel("Compression level [%]")
    axis.grid(False)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    method_handles = [
        Line2D(
            [0], [0], color="black", linestyle=METHOD_STYLES[method][0],
            marker=METHOD_STYLES[method][1], markerfacecolor="white",
            markeredgewidth=1.3, linewidth=1.7, markersize=7.0, label=method)
        for method in METHODS
    ]
    pressure_handles = [
        Line2D(
            [0], [0], color=PRESSURE_COLORS[pressure], linewidth=1.8,
            label=f"P = {pressure:g} MPa")
        for pressure in sorted(REFERENCE)
    ]
    axis.legend(
        handles=method_handles+pressure_handles,
        loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False,
        fontsize=9.5, handlelength=3.1, handletextpad=0.6)
    figure.savefig(root/"compression_nodes_reference_style.png", dpi=260)
    figure.savefig(root/"compression_nodes_reference_style.pdf")
    plt.close(figure)


def plot_newton_convergence(root, cases):
    selected = [case for case in cases if case["pressure_mpa"] == 80.0]
    figure, axis = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    for case in selected:
        history = case["history"]
        label = f'{case["method"]}, level {case["full_level"]}'
        axis.semilogy(
            range(len(history)),
            [max(item["relative_residual"], 1.0e-16) for item in history],
            marker="o", markersize=2.5, linewidth=1.1, label=label)
    axis.axhline(1.0e-8, color="black", linestyle="--", linewidth=1.0,
                 label="relative tolerance")
    axis.set_xlabel("recorded Newton iteration")
    axis.set_ylabel("relative residual")
    axis.grid(True, which="both", alpha=0.28)
    axis.legend()
    figure.savefig(root/"newton_convergence_p80.png", dpi=240)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    parser.add_argument(
        "--levels", default="4,8,12,16",
        help="comma-separated full-model interval counts to include")
    arguments = parser.parse_args()
    levels = {
        int(value.strip()) for value in arguments.levels.split(",")
        if value.strip()}
    cases = load_cases(arguments.result_root, levels)
    if not cases:
        raise FileNotFoundError(f"no summary files found below {arguments.result_root}")
    write_case_summary(arguments.result_root, cases)
    plot_load_compression(arguments.result_root, cases)
    plot_nodes_comparison_reference_style(arguments.result_root, cases)
    plot_newton_convergence(arguments.result_root, cases)
    print(f"Summarized {len(cases)} cases below {arguments.result_root}")


if __name__ == "__main__":
    main()
