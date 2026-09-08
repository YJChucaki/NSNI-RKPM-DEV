"""Plot convergence comparisons from sin-cos case summaries."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.ticker import FuncFormatter

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
ERRORS = (
    ("l2", "Relative L2 error"),
    ("rms", "Nodal RMS error"),
    ("h1", "Relative H1 seminorm error"),
)
STYLES = {
    "NIRKPM": {"color": "black", "description": "no stabilization"},
    "NSRKPM": {"color": "blue", "description": "full stabilization"},
    "NSRKPMDEV": {"color": "red", "description": "deviatoric-only"},
}


def scientific_tick(value: float, _position: float) -> str:
    """Format selected log ticks as a coefficient times a power of ten."""
    n = int(np.floor(np.log10(value)))
    c = value/10.0**n
    if np.isclose(c, 1.0):
        return rf"$10^{{{n}}}$"
    return rf"${c:g}\times10^{{{n}}}$"


def load_summaries(result_root: Path) -> dict[str, list[dict]]:
    """Load and sort case summaries from coarse to fine mesh."""
    grouped = {method: [] for method in METHODS}
    for summary_path in result_root.glob("*/summary.json"):
        with summary_path.open(encoding="utf-8") as stream:
            summary = json.load(stream)
        method = summary.get("method")
        if method in grouped:
            grouped[method].append(summary)
    missing = [method for method, rows in grouped.items() if not rows]
    if missing:
        raise ValueError(f"missing summaries for: {', '.join(missing)}")
    for rows in grouped.values():
        rows.sort(key=lambda row: row["characteristic_spacing"], reverse=True)
    return grouped


def fitted_order(rows: list[dict], error_name: str) -> float:
    h = np.asarray([row["characteristic_spacing"] for row in rows])
    e = np.asarray([row["errors"][error_name] for row in rows])
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


def local_orders(rows: list[dict], error_name: str) -> list[float]:
    h = np.asarray([row["characteristic_spacing"] for row in rows])
    e = np.asarray([row["errors"][error_name] for row in rows])
    p = np.full(h.size, np.nan)
    p[1:] = np.log(e[1:]/e[:-1])/np.log(h[1:]/h[:-1])
    return p.tolist()


def write_convergence_table(
        grouped: dict[str, list[dict]], output_path: Path) -> None:
    """Write errors, residuals, and adjacent-mesh convergence orders."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "method", "number_of_nodes", "h", "l2", "l2_order",
            "rms", "rms_order", "h1", "h1_order",
            "boundary_enforcement", "penalty_parameter",
            "relative_residual", "converged",
        ))
        for method in METHODS:
            rows = grouped[method]
            p = {
                name: local_orders(rows, name) for name, _ in ERRORS
            }
            for index, row in enumerate(rows):
                writer.writerow((
                    method,
                    row["number_of_nodes"],
                    row["characteristic_spacing"],
                    row["errors"]["l2"],
                    p["l2"][index],
                    row["errors"]["rms"],
                    p["rms"][index],
                    row["errors"]["h1"],
                    p["h1"][index],
                    row.get("boundary_enforcement", "unknown"),
                    row.get("penalty_parameter"),
                    row["relative_residual"],
                    row.get("converged", "unknown"),
                ))


def plot_convergence(
        grouped: dict[str, list[dict]], output_path: Path) -> None:
    """Create a reference-style displacement L2 convergence plot."""
    fig, ax = plt.subplots(figsize=(13.3, 9.7))
    all_errors = []
    for method in METHODS:
        rows = grouped[method]
        h = np.asarray([
            row["characteristic_spacing"] for row in rows
        ])
        e_L2 = np.asarray([row["errors"]["l2"] for row in rows])
        all_errors.extend(e_L2)
        p = fitted_order(rows, "l2")
        style = STYLES[method]
        ax.loglog(
            h,
            e_L2,
            color=style["color"],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=style["color"],
            markeredgewidth=2.2,
            linewidth=2.8,
            markersize=10,
            label=(f"{method} ({style['description']}) "
                   rf"(fit $p={p:.3f}$)"),
        )
        refinement_levels = range(len(rows))
        annotation_offset = ((7, -4) if method == "NIRKPM" else (7, 7))
        vertical_alignment = "top" if method == "NIRKPM" else "bottom"
        for h_I, e_I, level in zip(h, e_L2, refinement_levels):
            ax.annotate(
                rf"$r={level}$",
                (h_I, e_I),
                xytext=annotation_offset,
                textcoords="offset points",
                color=style["color"],
                fontsize=11,
                verticalalignment=vertical_alignment,
            )

    h_min = min(
        row["characteristic_spacing"]
        for rows in grouped.values() for row in rows)
    h_max = max(
        row["characteristic_spacing"]
        for rows in grouped.values() for row in rows)
    h_ref = np.geomspace(h_min, h_max, 100)
    e_ref = 0.2*min(all_errors)
    ax.loglog(
        h_ref,
        e_ref*(h_ref/h_min),
        color="#70798C",
        linestyle="--",
        linewidth=2.0,
        label=r"Reference $O(h)$",
    )
    ax.loglog(
        h_ref,
        e_ref*(h_ref/h_min)**2,
        color="#B45309",
        linestyle=":",
        linewidth=2.4,
        label=r"Reference $O(h^2)$",
    )

    ax.set_xlabel(r"Particle spacing $h$", fontsize=15)
    ax.set_ylabel(r"Displacement $L_2$ error", fontsize=15)
    ax.set_xticks((3.0e-2, 4.0e-2, 6.0e-2, 1.0e-1, 2.0e-1))
    ax.xaxis.set_major_formatter(FuncFormatter(scientific_tick))
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=12, framealpha=0.92)

    poisson_ratios = {
        float(row["poisson_ratio"])
        for rows in grouped.values()
        for row in rows
    }
    mesh_names = [
        Path(row["mesh"]).name
        for rows in grouped.values()
        for row in rows
    ]
    if all("_nonuniform_" in name for name in mesh_names):
        mesh_description = ", nonuniform mesh"
    elif all("_uniform_" in name for name in mesh_names):
        mesh_description = ", uniform mesh"
    else:
        mesh_description = ""
    poisson_description = (rf", $\nu={poisson_ratios.pop():g}$"
                           if len(poisson_ratios) == 1 else "")
    boundary_methods = {
        row.get("boundary_enforcement")
        for rows in grouped.values()
        for row in rows
    }
    boundary_description = (
        f", {boundary_methods.pop()} BC"
        if len(boundary_methods) == 1 else ""
    )
    ax.set_title(
        "RKPM convergence: NIRKPM vs NSRKPM vs NSRKPMDEV"
        + mesh_description + boundary_description + poisson_description,
        fontsize=17,
        pad=12,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot sin-cos convergence from saved case summaries.")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = argument_parser().parse_args()
    result_root = args.result_root.expanduser().resolve()
    output = (args.output.expanduser().resolve()
              if args.output is not None
              else result_root / "convergence_comparison.png")
    grouped = load_summaries(result_root)
    write_convergence_table(grouped, result_root / "convergence.csv")
    plot_convergence(grouped, output)
    for method in METHODS:
        p = ", ".join(
            f"{name.upper()}={fitted_order(grouped[method], name):.4f}"
            for name, _ in ERRORS)
        print(f"{method:<10} fitted orders: {p}")
    print(f"table: {result_root / 'convergence.csv'}")
    print(f"figure: {output}")


if __name__ == "__main__":
    main()
