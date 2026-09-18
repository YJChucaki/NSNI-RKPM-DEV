"""Plot wall time, speedup, efficiency, and assembly/solver comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

from common import DEFAULT_DATA_ROOT


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def plot_family(
        rows: list[dict], kind: str, output_dir: Path,
        output_prefix: str | None = None, title: str | None = None) -> None:
    if not rows:
        return
    if kind == "assembly":
        rows = [
            row for row in rows
            if row["need_tangent"].strip().lower() == "true"
        ]
    label_field = "need_tangent" if kind == "assembly" else "mode"
    groups = {}
    for row in rows:
        mode_label = (
            "Residual + Tangent" if kind == "assembly"
            else row[label_field]
        )
        solver_label = f"{row['solver']} " if kind == "solver" else ""
        label = (
            f"{row.get('mesh', row.get('matrix'))}: "
            f"{solver_label}{mode_label}")
        groups.setdefault(label, []).append(row)
    metrics = (
        ("median_s", "Wall time (s)", "wall_time"),
        ("speedup", "Speedup", "speedup"),
        ("efficiency", "Parallel efficiency", "efficiency"),
    )
    for field, ylabel, suffix in metrics:
        figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
        maximum_threads = 1
        for label, group in groups.items():
            group.sort(key=lambda row: int(row["threads"]))
            x = [int(row["threads"]) for row in group]
            y = [float(row[field]) for row in group]
            maximum_threads = max(maximum_threads, max(x))
            axis.plot(x, y, marker="o", label=label)
        if field == "speedup":
            axis.plot([1, maximum_threads], [1, maximum_threads], "k--", label="ideal")
        if (kind == "solver" and field == "median_s"
                and len({row["solver"] for row in rows}) > 1):
            # Taichi and PARDISO differ by more than one order of magnitude on
            # the punch matrix; log scale keeps both comparison curves visible.
            axis.set_yscale("log")
        axis.set_xscale("log", base=2)
        axis.set_xlabel("CPU threads")
        axis.set_ylabel(ylabel)
        axis.set_title(title or f"{kind.capitalize()} CPU strong scaling")
        axis.grid(True, linestyle="--", alpha=0.35)
        axis.legend(frameon=False)
        prefix = kind if output_prefix is None else output_prefix
        figure.savefig(output_dir / f"{prefix}_{suffix}.png", dpi=220)
        plt.close(figure)


def plot_comparison(assembly: list[dict], solver: list[dict], output_dir: Path) -> None:
    tangent = {
        int(row["threads"]): float(row["median_s"])
        for row in assembly if row["need_tangent"].lower() == "true"
    }
    solver_groups = {}
    for row in solver:
        if row["mode"] == "full":
            solver_groups.setdefault(row["solver"], {})[
                int(row["threads"])] = float(row["median_s"])
    common_by_solver = {
        name: sorted(tangent.keys() & values.keys())
        for name, values in solver_groups.items()
    }
    if not any(common_by_solver.values()):
        return
    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    assembly_threads = sorted(tangent)
    axis.plot(
        assembly_threads, [tangent[n] for n in assembly_threads],
        marker="o", label="Assembly R+K")
    for solver_name, common in common_by_solver.items():
        if common:
            axis.plot(
                common, [solver_groups[solver_name][n] for n in common],
                marker="s", label=f"{solver_name} full")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xlabel("CPU threads")
    axis.set_ylabel("Median wall time (s)")
    axis.set_title("Assembly vs linear solver")
    axis.grid(True, linestyle="--", alpha=0.35)
    axis.legend(frameon=False)
    figure.savefig(output_dir / "assembly_vs_solver.png", dpi=220)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    data_dir = args.data_dir.expanduser().resolve()
    output_dir = (args.output_dir or data_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    assembly = read_rows(data_dir / "assembly_summary.csv")
    solver = read_rows(data_dir / "solver_summary.csv")
    if not assembly and not solver:
        parser.error(f"no summary CSV files found in {data_dir}")
    plot_family(assembly, "assembly", output_dir)
    plot_family(solver, "solver", output_dir)
    taichi = [row for row in solver if row["solver"] == "Taichi SparseSolver"]
    plot_family(
        taichi, "solver", output_dir,
        output_prefix="taichi_solver",
        title="Taichi SparseSolver CPU strong scaling")
    plot_comparison(assembly, solver, output_dir)
    print(f"[plot] figures written to {output_dir}")


if __name__ == "__main__":
    main()
