"""Intrinsic integration accuracy on uniform and nonuniform nodal grids.

The benchmark deliberately integrates one fixed smooth function on every
grid.  It therefore measures the quadrature formulas themselves, rather than
the Frobenius distance between h-dependent RKPM stiffness matrices.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from chen_2013_dni_poisson import (
    DEFAULT_PERTURBATION_BETA,
    DEFAULT_RANDOM_SEED,
    GRID_SIZES,
    clipped_voronoi_nodal_cells,
    midpoint_nodal_cells,
    nested_perturbed_grid,
)


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "results_fixed_integrand_accuracy_chen2013_gradient"
PLOT_DIR = SCRIPT_DIR / "png_fixed_integrand_accuracy_chen2013_gradient"
METHODS = ("NIRKPM", "NITI-SO", "NSRKPM")
STYLES = {
    "NIRKPM": dict(color="black", marker="o", linestyle="-"),
    "NITI-SO": dict(color="tab:red", marker="D", linestyle="-"),
    "NSRKPM": dict(color="tab:blue", marker="s", linestyle="--"),
}

# Chen--Hillman--Ruter (2013) manufactured solution.  The fixed integrand is
# its gradient energy f = grad(B).grad(B), which is the scalar Poisson
# stiffness form for one smooth field.  The special trigonometric matching on
# the present uniform nodal grids is intentionally retained.
SCALE = 1.0/(2.0*np.pi**2)
MACHINE_RELATIVE_TOLERANCE = 100.0*np.finfo(float).eps


def exact_integral() -> float:
    """Return integral grad(B).grad(B) for the Chen 2013 solution."""
    return float(2.0*SCALE**2*np.pi**2)


def grid_and_moments(
        grid_size: int, mesh_type: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    nominal_h = 2.0/(grid_size-1)
    if mesh_type == "uniform":
        coordinates = np.linspace(-1.0, 1.0, grid_size)
        x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
        nodes = np.column_stack((x.ravel(), y.ravel()))
        areas, first, second = midpoint_nodal_cells(nodes, nominal_h)
        characteristic_h = nominal_h
    elif mesh_type == "nonuniform":
        grid = nested_perturbed_grid(
            grid_size, DEFAULT_PERTURBATION_BETA, DEFAULT_RANDOM_SEED)
        nodes = np.column_stack((grid[0].ravel(), grid[1].ravel()))
        areas, first, second = clipped_voronoi_nodal_cells(
            nodes, nominal_h, grid_size)
        edge_x = np.linalg.norm(np.diff(grid, axis=1), axis=0).ravel()
        edge_y = np.linalg.norm(np.diff(grid, axis=2), axis=0).ravel()
        characteristic_h = float(max(np.max(edge_x), np.max(edge_y)))
    else:
        raise ValueError(f"unsupported mesh type: {mesh_type}")
    return nodes, areas, first, second, characteristic_h


def approximations(
        nodes: np.ndarray, areas: np.ndarray, first: np.ndarray,
        second: np.ndarray
) -> dict[str, float]:
    """Integrate grad(B).grad(B) with NI and Taylor-corrected formulas."""
    x = nodes[:, 0]
    y = nodes[:, 1]
    sin_x = np.sin(np.pi*x)
    sin_y = np.sin(np.pi*y)
    cos_x = np.cos(np.pi*x)
    cos_y = np.cos(np.pi*y)
    b = SCALE*sin_x*sin_y
    gradient = SCALE*np.pi*np.column_stack((cos_x*sin_y, sin_x*cos_y))
    hessian = np.empty((nodes.shape[0], 2, 2))
    hessian[:, 0, 0] = -np.pi**2*b
    hessian[:, 0, 1] = SCALE*np.pi**2*cos_x*cos_y
    hessian[:, 1, 0] = hessian[:, 0, 1]
    hessian[:, 1, 1] = -np.pi**2*b

    # third[i, component, a, b] = d^2(gradient_component)/dx_a dx_b
    third = np.empty((nodes.shape[0], 2, 2, 2))
    third[:, 0, 0, 0] = -np.pi**2*gradient[:, 0]
    third[:, 0, 0, 1] = -np.pi**2*gradient[:, 1]
    third[:, 0, 1, 0] = third[:, 0, 0, 1]
    third[:, 0, 1, 1] = -np.pi**2*gradient[:, 0]
    third[:, 1, 0, 0] = -np.pi**2*gradient[:, 1]
    third[:, 1, 0, 1] = -np.pi**2*gradient[:, 0]
    third[:, 1, 1, 0] = third[:, 1, 0, 1]
    third[:, 1, 1, 1] = -np.pi**2*gradient[:, 1]

    base = float(np.sum(areas*np.einsum("iv,iv->i", gradient, gradient)))
    first_order = float(np.sum(
        areas*2.0*np.einsum(
            "ia,iv,iva->i", first, gradient, hessian)))
    derivative_derivative = float(np.sum(
        areas*np.einsum("iab,iva,ivb->i", second, hessian, hessian)))
    zeroth_second = float(np.sum(
        areas*np.einsum("iab,iv,ivab->i", second, gradient, third)))

    ns = base+first_order+derivative_derivative
    return {
        "NIRKPM": base,
        "NITI-SO": ns+zeroth_second,
        "NSRKPM": ns,
    }


def adjacent_rates(errors: np.ndarray, spacings: np.ndarray) -> np.ndarray:
    rates = np.full(errors.shape, np.nan)
    valid = (
        (errors[:-1] > MACHINE_RELATIVE_TOLERANCE)
        & (errors[1:] > MACHINE_RELATIVE_TOLERANCE))
    rates[1:][valid] = (
        np.log(errors[:-1][valid]/errors[1:][valid])
        / np.log(spacings[:-1][valid]/spacings[1:][valid]))
    return rates


def analyze(mesh_type: str) -> tuple[list[dict], dict[str, float]]:
    reference = exact_integral()
    rows: list[dict] = []
    for grid_size in GRID_SIZES:
        nodes, areas, first, second, h = grid_and_moments(
            grid_size, mesh_type)
        values = approximations(nodes, areas, first, second)
        row: dict[str, float | int | str] = {
            "mesh_type": mesh_type,
            "grid_size": grid_size,
            "N": grid_size**2,
            "h": h,
            "exact_integral": reference,
            "nodal_area_sum": float(np.sum(areas)),
        }
        for method, value in values.items():
            row[f"{method}_approximation"] = value
            row[f"{method}_absolute_error"] = abs(value-reference)
            row[f"{method}_relative_error"] = abs(value-reference)/abs(reference)
        rows.append(row)

    spacings = np.array([float(row["h"]) for row in rows])
    fitted: dict[str, float] = {}
    for method in METHODS:
        errors = np.array([
            float(row[f"{method}_relative_error"]) for row in rows])
        rates = adjacent_rates(errors, spacings)
        for row, rate in zip(rows, rates):
            row[f"{method}_adjacent_rate"] = rate
        valid = errors > MACHINE_RELATIVE_TOLERANCE
        fitted[method] = (
            float(np.polyfit(
                np.log(spacings[valid]), np.log(errors[valid]), 1)[0])
            if np.count_nonzero(valid) >= 2 else float("nan"))
    return rows, fitted


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(
        mesh_type: str, rows: list[dict], fitted: dict[str, float]
) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 6.2))
    h = np.array([float(row["h"]) for row in rows])
    for method in METHODS:
        errors = np.array([
            float(row[f"{method}_relative_error"]) for row in rows])
        style = STYLES[method].copy()
        display_errors = np.maximum(errors, np.finfo(float).eps)
        rate_label = (
            f"fit p={fitted[method]:.3f}"
            if np.isfinite(fitted[method]) else "machine precision")
        axis.loglog(
            h, display_errors, linewidth=2.0, markersize=7.0, **style,
            label=f"{method}  ({rate_label})")
    axis.invert_xaxis()
    axis.grid(True, which="both", linestyle=":", alpha=0.55)
    axis.set_xlabel("Characteristic nodal spacing h")
    axis.set_ylabel("Relative integration error")
    title_mesh = "Uniform grid" if mesh_type == "uniform" else "Nonuniform grid"
    axis.set_title(
        f"{title_mesh}: Chen 2013 gradient-energy integration convergence")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(PLOT_DIR/f"{mesh_type}_convergence.png", dpi=220)
    plt.close(figure)


def display(value: float) -> str:
    return f"{value:.6e}"


def write_summary(
        results: dict[str, list[dict]], fitted: dict[str, dict[str, float]]
) -> None:
    lines = [
        "# 固定光滑被积函数积分精度总结",
        "",
        (r"测试 Chen 2013 固定函数 "
         r"$B(x,y)=\sin(\pi x)\sin(\pi y)/(2\pi^2)$，被积函数为 "
         r"$f=\nabla B\cdot\nabla B$，区域为 $[-1,1]^2$。"
         r"所有网格积分同一个函数。"),
        "",
        f"解析积分：`{exact_integral():.16e}`。",
        "",
        ("NITI-SO 使用完整二阶 Taylor 公式；NSRKPM 使用 NIBT/NSNI "
         "导数乘积项。"),
        "",
    ]
    for mesh_type, title in (("uniform", "均布网格"),
                             ("nonuniform", "非均布网格")):
        lines.extend([
            f"## {title}",
            "",
            "| 网格 | h | NIRKPM | NITI-SO | NSRKPM |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in results[mesh_type]:
            lines.append(
                f"| {row['grid_size']}x{row['grid_size']} "
                f"| {float(row['h']):.6f} "
                + " ".join(
                    f"| {display(float(row[f'{method}_relative_error']))}"
                    for method in METHODS)
                + " |")
        lines.extend([
            "",
            "| 方法 | 四级拟合收敛率 |",
            "|---|---:|",
        ])
        for method in METHODS:
            rate = fitted[mesh_type][method]
            rate_text = f"{rate:.6f}" if np.isfinite(rate) else "机器精度"
            lines.append(f"| {method} | {rate_text} |")
        lines.extend([
            "",
            f"![{title}收敛曲线](../png_fixed_integrand_accuracy_chen2013_gradient/"
            f"{mesh_type}_convergence.png)",
            "",
        ])
    lines.extend([
        "## 结论",
        "",
        ("- 均布网格上，NIRKPM 与 NITI-SO 因三角频率和节点规则的特殊匹配，"
         "均达到机器精度，不应赋予拟合阶次。"),
        "- 均布网格上的 NSRKPM 为二阶。",
        ("- 非均布网格打破特殊匹配后，NIRKPM 与 NSRKPM 接近二阶，"
         "NITI-SO 接近四阶。"),
        ("- NSRKPM 的 Taylor 项主要承担节点积分稳定化作用；缺少完整的 "
         "`grad(B) dot grad(B)_,ab` 二阶交叉项，因此一般不会得到 "
         "NITI-SO 的四阶精度。"),
        "",
    ])
    (OUTPUT_DIR/"SUMMARY_ZH.md").write_text(
        "\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {}
    fitted: dict[str, dict[str, float]] = {}
    for mesh_type in ("uniform", "nonuniform"):
        rows, rates = analyze(mesh_type)
        results[mesh_type] = rows
        fitted[mesh_type] = rates
        write_csv(OUTPUT_DIR/f"{mesh_type}_accuracy.csv", rows)
        plot_convergence(mesh_type, rows, rates)
    rate_rows = [
        {"mesh_type": mesh_type, **fitted[mesh_type]}
        for mesh_type in ("uniform", "nonuniform")]
    write_csv(OUTPUT_DIR/"fitted_rates.csv", rate_rows)
    write_summary(results, fitted)

    print(f"Exact integral: {exact_integral():.16e}")
    for mesh_type in ("uniform", "nonuniform"):
        print(f"\n{mesh_type} fitted convergence rates")
        for method in METHODS:
            rate = fitted[mesh_type][method]
            rate_text = f"p={rate:.6f}" if np.isfinite(rate) else "machine precision"
            print(f"  {method:<11s} {rate_text}")
    print(f"\nResults: {OUTPUT_DIR.resolve()}")
    print(f"Plots:   {PLOT_DIR.resolve()}")


if __name__ == "__main__":
    main()
