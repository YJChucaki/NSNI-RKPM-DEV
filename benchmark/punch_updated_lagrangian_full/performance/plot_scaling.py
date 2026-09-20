"""Plot wall time, speedup, efficiency, and assembly/solver comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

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


def plot_taichi_pardiso(assembly: list[dict], solver: list[dict], output_dir: Path) -> None:
    """Compare measured R+K assembly and full PARDISO strong scaling."""
    groups = [
        ("Taichi 装配（残差＋切线刚度）", "#007F86", [
            row for row in assembly if row["need_tangent"].lower() == "true"]),
        ("PARDISO 完整求解", "#D66A24", [
            row for row in solver
            if row["solver"] == "MKL PARDISO" and row["mode"] == "full"]),
    ]
    if any(not rows for _, _, rows in groups):
        return
    # A single curve must correspond to one fixed workload.
    for _, _, rows in groups:
        identities = {
            (r.get("mesh"), r.get("method"), r.get("state"), r.get("matrix"))
            for r in rows
        }
        if len(identities) != 1 or len({r["threads"] for r in rows}) != len(rows):
            raise ValueError("Taichi/PARDISO comparison requires one workload per series")
    with plt.rc_context({"font.family": "Noto Sans CJK JP", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        titles = ["(a) 单次操作耗时", "(b) 相对单线程加速比",
                  "(c) 并行效率", "(d) 相邻线程配置的耗时降幅"]
        ylabels = ["中位耗时 / s（对数坐标）", "加速比  S(p) = T(1) / T(p)",
                   "效率  E(p) = S(p) / p", "耗时降幅（负值表示变慢）"]
        ticks = sorted({int(r["threads"]) for _, _, rows in groups for r in rows})
        for label, color, rows in groups:
            rows = sorted(rows, key=lambda r: int(r["threads"]))
            x = [int(r["threads"]) for r in rows]
            t = [float(r["median_s"]) for r in rows]
            baseline = t[x.index(1)]
            speedup = [baseline / value for value in t]
            axes[0, 0].plot(x, t, "o-", color=color, label=label, linewidth=2)
            axes[0, 0].fill_between(
                x, [float(r["min_s"]) for r in rows],
                [float(r["max_s"]) for r in rows], color=color, alpha=0.13)
            best = min(range(len(t)), key=t.__getitem__)
            axes[0, 0].annotate(
                f"最低中位耗时：{x[best]} 线程，{t[best]:.3f} s",
                (x[best], t[best]), xytext=(-8, 18), textcoords="offset points",
                ha="right", color=color, fontsize=10,
                arrowprops={"arrowstyle": "-", "color": color})
            axes[0, 1].plot(x, speedup, "o-", color=color, linewidth=2)
            axes[1, 0].plot(x, [s / p for s, p in zip(speedup, x)],
                            "o-", color=color, linewidth=2)
            axes[1, 1].plot(x[1:], [1 - b / a for a, b in zip(t, t[1:])],
                            "o-", color=color, linewidth=2)
        axes[0, 0].set_yscale("log")
        axes[0, 1].plot(ticks, ticks, "--", color="#999999", label="理想线性加速")
        axes[0, 1].legend(frameon=False, fontsize=9)
        axes[1, 0].axhline(1, color="#999999", linestyle="--")
        axes[1, 0].set_ylim(0, 1.07)
        axes[1, 1].axhline(0, color="#999999", linestyle="--")
        for axis in axes[1]:
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        for axis, title, ylabel in zip(axes.flat, titles, ylabels):
            axis.set_title(title, loc="left", fontweight="bold")
            axis.set_xscale("log", base=2)
            axis.set_xticks(ticks, [str(p) for p in ticks])
            axis.set_xlabel("配置的 CPU 线程数 p")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.2, linestyle="--")
        fig.suptitle("Taichi 装配与 PARDISO 求解：CPU 强扩展效率", fontsize=19, y=0.985)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False)
        fig.text(0.5, 0.025,
                 "固定工作量；曲线采用中位数，阴影为实测最小–最大值（非置信区间）。\n"
                 "PARDISO full 包含均衡化、分析、分解、求解及残差检查；各阶段独立计时。",
                 ha="center", fontsize=10, color="#555555")
        fig.tight_layout(rect=(0, 0.075, 1, 0.9), h_pad=2, w_pad=2)
        for extension in ("png", "svg"):
            fig.savefig(output_dir / f"taichi_pardiso_cpu_analysis.{extension}", dpi=220)
        plt.close(fig)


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
    plot_taichi_pardiso(assembly, solver, output_dir)
    print(f"[plot] figures written to {output_dir}")


if __name__ == "__main__":
    main()
