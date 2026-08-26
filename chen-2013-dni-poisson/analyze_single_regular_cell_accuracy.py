"""Compare four nodal-integration formulas on one regular square cell.

The analytical function is intentionally identical to the fixed-integrand
uniform/nonuniform benchmark:

    B(x, y) = exp(0.37*x + 0.23*y),  f(x, y) = B(x, y)^2.

For every h, the sole integration domain is [-h/2,h/2]^2.  Absolute local
errors and relative errors are both reported because their orders differ by
the two-dimensional cell-area factor h^2.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "results_single_regular_cell_accuracy"
PLOT_DIR = SCRIPT_DIR / "png_single_regular_cell_accuracy"
H_VALUES = np.array((0.8, 0.4, 0.2, 0.1, 0.05, 0.025), dtype=float)
METHODS = ("NIRKPM", "NITI-SO", "NSRKPM", "NSRKPMDEV")
ALPHA = 0.37
BETA = 0.23
STYLES = {
    "NIRKPM": dict(color="black", marker="o", linestyle="-"),
    "NITI-SO": dict(color="tab:red", marker="D", linestyle="-"),
    "NSRKPM": dict(color="tab:blue", marker="s", linestyle="--"),
    "NSRKPMDEV": dict(
        color="tab:green", marker="^", linestyle=":", markerfacecolor="none"),
}


def analytical_integral(h: float) -> float:
    """Exact integral of exp(2*alpha*x+2*beta*y) on the square."""
    return float((np.sinh(ALPHA*h)/ALPHA)*(np.sinh(BETA*h)/BETA))


def approximations(h: float) -> dict[str, float]:
    """Evaluate all formulas from values and derivatives at the cell center."""
    # At (0,0), B=1, grad(B)=(alpha,beta), and
    # Hess(B)=[[alpha^2,alpha*beta],[alpha*beta,beta^2]].
    area = h*h
    normalized_second_moment = h*h/12.0
    base = area
    derivative_derivative = (
        area*normalized_second_moment*(ALPHA**2+BETA**2))
    zeroth_second = derivative_derivative
    ns = base+derivative_derivative
    return {
        "NIRKPM": base,
        "NITI-SO": ns+zeroth_second,
        "NSRKPM": ns,
        "NSRKPMDEV": ns,
    }


def adjacent_rates(errors: np.ndarray) -> np.ndarray:
    rates = np.full(errors.shape, np.nan)
    rates[1:] = np.log(errors[:-1]/errors[1:])/np.log(2.0)
    return rates


def analyze() -> tuple[list[dict], dict[str, dict[str, float]]]:
    rows: list[dict] = []
    for h in H_VALUES:
        reference = analytical_integral(float(h))
        values = approximations(float(h))
        row: dict[str, float] = {
            "h": float(h),
            "cell_area": float(h*h),
            "exact_integral": reference,
        }
        for method, value in values.items():
            absolute_error = abs(value-reference)
            row[f"{method}_approximation"] = value
            row[f"{method}_absolute_error"] = absolute_error
            row[f"{method}_relative_error"] = absolute_error/abs(reference)
        rows.append(row)

    fitted: dict[str, dict[str, float]] = {}
    for method in METHODS:
        absolute = np.array([
            float(row[f"{method}_absolute_error"]) for row in rows])
        relative = np.array([
            float(row[f"{method}_relative_error"]) for row in rows])
        absolute_rates = adjacent_rates(absolute)
        relative_rates = adjacent_rates(relative)
        for row, p_abs, p_rel in zip(rows, absolute_rates, relative_rates):
            row[f"{method}_absolute_adjacent_rate"] = p_abs
            row[f"{method}_relative_adjacent_rate"] = p_rel
        fitted[method] = {
            "absolute_error_rate": float(
                np.polyfit(np.log(H_VALUES), np.log(absolute), 1)[0]),
            "relative_error_rate": float(
                np.polyfit(np.log(H_VALUES), np.log(relative), 1)[0]),
        }
    return rows, fitted


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_errors(
        rows: list[dict], fitted: dict[str, dict[str, float]],
        error_kind: str) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 6.2))
    for method in METHODS:
        error = np.array([
            float(row[f"{method}_{error_kind}_error"]) for row in rows])
        p = fitted[method][f"{error_kind}_error_rate"]
        axis.loglog(
            H_VALUES, error, linewidth=2.0, markersize=7.0,
            **STYLES[method], label=f"{method}  (fit p={p:.3f})")
    axis.invert_xaxis()
    axis.grid(True, which="both", linestyle=":", alpha=0.55)
    axis.set_xlabel("Square-cell side length h")
    axis.set_ylabel(f"{error_kind.capitalize()} integration error")
    axis.set_title(
        f"Single regular integration cell: {error_kind} error convergence")
    axis.legend(loc="best")
    axis.text(
        0.02, 0.02, "NSRKPMDEV = NSRKPM for scalar integration",
        transform=axis.transAxes, fontsize=9, color="dimgray")
    figure.tight_layout()
    figure.savefig(PLOT_DIR/f"{error_kind}_error_convergence.png", dpi=220)
    plt.close(figure)


def write_summary(
        rows: list[dict], fitted: dict[str, dict[str, float]]) -> None:
    lines = [
        "# 单个规则积分域内四种方法的积分精度",
        "",
        (r"解析函数保持为 $B(x,y)=\exp(0.37x+0.23y)$，被积函数 "
         r"$f=B^2$。单个积分域为 $[-h/2,h/2]^2$。"),
        "",
        "## 绝对误差",
        "",
        "| h | NIRKPM | NITI-SO | NSRKPM | NSRKPMDEV |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {float(row['h']):.6f} "
            + " ".join(
                f"| {float(row[f'{method}_absolute_error']):.8e}"
                for method in METHODS)
            + " |")
    lines.extend([
        "",
        "## 拟合收敛率",
        "",
        "| 方法 | 单域绝对误差阶次 | 相对误差阶次 |",
        "|---|---:|---:|",
    ])
    for method in METHODS:
        lines.append(
            f"| {method} | {fitted[method]['absolute_error_rate']:.6f} "
            f"| {fitted[method]['relative_error_rate']:.6f} |")
    lines.extend([
        "",
        ("单域面积为 $h^2$，因此绝对误差阶次比相对误差阶次高 2。"
         "NITI-SO 的单域绝对误差为六阶、相对误差为四阶；其余方法"
         "分别约为四阶和二阶。"),
        "",
        "![绝对误差收敛](../png_single_regular_cell_accuracy/absolute_error_convergence.png)",
        "",
        "![相对误差收敛](../png_single_regular_cell_accuracy/relative_error_convergence.png)",
        "",
    ])
    (OUTPUT_DIR/"SUMMARY_ZH.md").write_text(
        "\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    rows, fitted = analyze()
    write_csv(OUTPUT_DIR/"single_regular_cell_accuracy.csv", rows)
    rate_rows = [
        {"method": method, **fitted[method]} for method in METHODS]
    write_csv(OUTPUT_DIR/"fitted_rates.csv", rate_rows)
    plot_errors(rows, fitted, "absolute")
    plot_errors(rows, fitted, "relative")
    write_summary(rows, fitted)

    print("Single regular square integration cell")
    for method in METHODS:
        print(
            f"  {method:<11s} absolute p="
            f"{fitted[method]['absolute_error_rate']:.6f}, relative p="
            f"{fitted[method]['relative_error_rate']:.6f}")
    print(f"Results: {OUTPUT_DIR.resolve()}")
    print(f"Plots:   {PLOT_DIR.resolve()}")


if __name__ == "__main__":
    main()
