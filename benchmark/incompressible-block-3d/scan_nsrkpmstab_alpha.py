"""Scan the NSRKPMstab volumetric Taylor coefficient on the 3-D block."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from nsrkpmstab3d_incompressible_block import NSRKPMstabIncompressibleBlock3D
from rkpm3d_incompressible_block import REFERENCE_COMPRESSION_A


DEFAULT_ALPHAS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def pressure_jump_indicator(nodes, pressure, spacing):
    """Dimensionless RMS pressure jump over nearest grid edges."""
    pairs = np.asarray(list(cKDTree(nodes).query_pairs(1.01*spacing)), dtype=int)
    jumps = pressure[pairs[:, 0]]-pressure[pairs[:, 1]]
    pressure_rms = np.sqrt(np.mean(pressure*pressure))
    return float(np.sqrt(np.mean(jumps*jumps))/max(pressure_rms, 1.0e-30))


def solve_alpha(alpha, level):
    solver = NSRKPMstabIncompressibleBlock3D(
        refinement=level, volumetric_stabilization_alpha=alpha)
    solver.setup_problem()
    solver.solve()
    pressure = solver.pressure
    compression = solver.compression_at_a
    return {
        "alpha": alpha,
        "level": level,
        "cells_per_direction": int(round(solver.length/solver.spacing)),
        "compression_at_a": compression,
        "relative_reference_error": abs(compression-REFERENCE_COMPRESSION_A)
                                    /REFERENCE_COMPRESSION_A,
        "pressure_min": float(pressure.min()),
        "pressure_max": float(pressure.max()),
        "pressure_rms": float(np.sqrt(np.mean(pressure*pressure))),
        "pressure_jump_indicator": pressure_jump_indicator(
            solver.nodes, pressure, solver.spacing),
        "relative_solver_residual": solver.relative_residual_norm,
    }


def write_report(path, rows):
    lines = [
        "# NSRKPMstab 三维 block：体积稳定参数 alpha 扫描", "",
        "体积泰勒稳定矩阵为 `C_stab_vol = alpha * mu * m m^T`。", "",
        "| alpha | A点压缩 | 参考误差 | p_min | p_max | p_RMS | 压力跳跃 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f'| {row["alpha"]:g} | {row["compression_at_a"]:.8f} | '
            f'{row["relative_reference_error"]:.3%} | '
            f'{row["pressure_min"]:.4f} | {row["pressure_max"]:.4f} | '
            f'{row["pressure_rms"]:.4f} | '
            f'{row["pressure_jump_indicator"]:.6f} |')
    best_jump = min(rows, key=lambda row: row["pressure_jump_indicator"])
    best_error = min(rows, key=lambda row: row["relative_reference_error"])
    lines.extend([
        "", "## 自动摘要", "",
        f'- 压力跳跃最小：alpha={best_jump["alpha"]:g}，'
        f'Jp={best_jump["pressure_jump_indicator"]:.6f}；',
        f'- A点误差最小：alpha={best_error["alpha"]:g}，'
        f'误差={best_error["relative_reference_error"]:.3%}。', "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_results(path, rows):
    alpha = np.array([row["alpha"] for row in rows])
    plot_alpha = np.where(alpha == 0.0, 0.03, alpha)
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.0),
                                constrained_layout=True)
    axes[0, 0].semilogx(plot_alpha,
        100*np.array([row["relative_reference_error"] for row in rows]), "o-")
    axes[0, 0].set_ylabel("Point-A reference error (%)")
    axes[0, 1].semilogx(plot_alpha,
        [row["pressure_jump_indicator"] for row in rows], "o-")
    axes[0, 1].set_ylabel(r"Pressure jump indicator $J_p$")
    axes[1, 0].semilogx(plot_alpha,
        [row["pressure_rms"] for row in rows], "o-")
    axes[1, 0].set_ylabel("Pressure RMS")
    axes[1, 1].semilogx(plot_alpha,
        [row["pressure_min"] for row in rows], "o-", label="minimum")
    axes[1, 1].semilogx(plot_alpha,
        [row["pressure_max"] for row in rows], "s-", label="maximum")
    axes[1, 1].set_ylabel("Pressure extrema")
    axes[1, 1].legend(frameon=False)
    labels = ["0" if value == 0 else f"{value:g}" for value in alpha]
    for axis in axes.flat:
        axis.set_xlabel(r"$\alpha$ in $C^{vol}_{stab}=\alpha\mu mm^T$")
        axis.set_xticks(plot_alpha, labels=labels)
        axis.grid(True, which="both", alpha=0.3)
    figure.suptitle("NSRKPMstab alpha sensitivity: 3-D incompressible block")
    figure.savefig(path, dpi=260)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results3d")/"incompressible-block"/"alpha-scan")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = [solve_alpha(alpha, args.level) for alpha in args.alphas]
    with (args.output_dir/"alpha_scan.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(args.output_dir/"RESULTS.md", rows)
    plot_results(args.output_dir/"alpha_sensitivity.png", rows)
    for row in rows:
        print("alpha=%-5g  A-error=%7.3f%%  pRMS=%10.4f  Jp=%.6f" % (
            row["alpha"], 100*row["relative_reference_error"],
            row["pressure_rms"], row["pressure_jump_indicator"]))
    print("Results:", args.output_dir)


if __name__ == "__main__":
    main()
