"""Intrinsic polynomial integration-accuracy test for three NI formulas.

This test deliberately excludes RKPM/finite-element shape functions, PDEs,
boundary conditions, matrix assembly, implicit gradients, and numerical
differentiation.  Exact polynomial values and derivatives are used directly.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_H_VALUES = (0.8, 0.4, 0.2, 0.1, 0.05, 0.025, 0.0125)
METHODS = ("NIRKPM", "NSRKPM(NIBT)", "NITI-SO")
ROUND_OFF_THRESHOLD = 1.0e-14
EXPECTED_ORDERS = {
    "A": {"NIRKPM": 4.0, "NSRKPM(NIBT)": None, "NITI-SO": None},
    "B": {"NIRKPM": 4.0, "NSRKPM(NIBT)": 4.0, "NITI-SO": 6.0},
    "C": {"NIRKPM": 6.0, "NSRKPM(NIBT)": 4.0, "NITI-SO": 6.0},
    "D": {"NIRKPM": 4.0, "NSRKPM(NIBT)": 4.0, "NITI-SO": 6.0},
}
STYLES = {
    "NIRKPM": dict(color="black", marker="o", linestyle="-"),
    "NSRKPM(NIBT)": dict(color="tab:orange", marker="s", linestyle="--"),
    "NITI-SO": dict(color="tab:red", marker="D", linestyle="-"),
}


@dataclass(frozen=True)
class PolynomialCase:
    key: str
    name: str
    b0: float
    a: float
    c: float
    qx: float
    r: float
    qy: float

    def value(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (
            self.b0+self.a*x+self.c*y+0.5*self.qx*x*x
            + self.r*x*y+0.5*self.qy*y*y)


CASES = (
    PolynomialCase("A", "linear", 1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    PolynomialCase("B", "reinforcing", 1.0, 1.0, 1.0, 1.0, 0.0, 1.0),
    PolynomialCase("C", "cancellation", 1.0, 1.0, 1.0, -1.0, 0.0, -1.0),
    PolynomialCase("D", "pure-curvature", 1.0, 0.0, 0.0, 1.0, 0.0, 1.0),
)


def analytical_reference(case: PolynomialCase, h: float) -> float:
    """Return the exact integral of the quadratic polynomial squared."""
    h2 = h*h
    h4 = h2*h2
    h6 = h4*h2
    return (
        case.b0**2*h2
        + h4/12.0*(
            case.a**2+case.c**2+case.b0*(case.qx+case.qy))
        + h6*(
            case.qx**2/320.0+case.qx*case.qy/288.0
            + case.qy**2/320.0+case.r**2/144.0))


def gauss_reference(
        case: PolynomialCase, h: float, order: int = 5) -> float:
    """Independently integrate B^2 by tensor-product Gauss quadrature."""
    abscissae, weights = leggauss(order)
    points = 0.5*h*abscissae
    scaled_weights = 0.5*h*weights
    x, y = np.meshgrid(points, points, indexing="ij")
    wx, wy = np.meshgrid(scaled_weights, scaled_weights, indexing="ij")
    return float(np.sum(wx*wy*case.value(x, y)**2))


def integration_components(
        case: PolynomialCase, h: float) -> dict[str, float]:
    """Evaluate the three formulas and their second-order components."""
    base = h**2*case.b0**2
    derivative_derivative = h**4/12.0*(case.a**2+case.c**2)
    zeroth_second = h**4/12.0*case.b0*(case.qx+case.qy)
    return {
        "NIRKPM": base,
        "NSRKPM(NIBT)": base+derivative_derivative,
        "NITI-SO": base+derivative_derivative+zeroth_second,
        "I_DD": derivative_derivative,
        "I_02": zeroth_second,
        "I_DD_plus_I_02": derivative_derivative+zeroth_second,
    }


def adjacent_rates(errors: np.ndarray, threshold: float) -> np.ndarray:
    rates = np.full(errors.shape, np.nan)
    for index in range(1, errors.size):
        if errors[index-1] >= threshold and errors[index] >= threshold:
            rates[index] = np.log(errors[index-1]/errors[index])/np.log(2.0)
    return rates


def analyze(
        h_values: tuple[float, ...], threshold: float
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    summary: dict[str, dict] = {}
    for case in CASES:
        case_rows: list[dict] = []
        for h in h_values:
            reference = analytical_reference(case, h)
            gauss = gauss_reference(case, h)
            components = integration_components(case, h)
            denominator = abs(reference)
            row: dict[str, float | str] = {
                "case": case.key,
                "case_name": case.name,
                "h": h,
                "I_reference": reference,
                "I_gauss": gauss,
                "gauss_absolute_difference": abs(gauss-reference),
                "I_DD": components["I_DD"],
                "I_02": components["I_02"],
                "I_DD_plus_I_02": components["I_DD_plus_I_02"],
            }
            cancellation_denominator = (
                abs(components["I_DD"])+abs(components["I_02"]))
            row["cancellation_indicator"] = (
                abs(components["I_DD_plus_I_02"])
                / cancellation_denominator
                if cancellation_denominator > 0.0 else np.nan)
            for method in METHODS:
                value = components[method]
                error = abs(value-reference)
                row[f"{method}_integral"] = value
                row[f"{method}_absolute_error"] = error
                row[f"{method}_relative_error"] = error/denominator
                row[f"{method}_adjacent_rate"] = np.nan
            case_rows.append(row)

        for method in METHODS:
            errors = np.array([
                float(row[f"{method}_absolute_error"]) for row in case_rows])
            rates = adjacent_rates(errors, threshold)
            for row, rate in zip(case_rows, rates):
                row[f"{method}_adjacent_rate"] = rate

        method_summary: dict[str, dict] = {}
        for method in METHODS:
            errors = np.array([
                float(row[f"{method}_absolute_error"]) for row in case_rows])
            rates = np.array([
                float(row[f"{method}_adjacent_rate"]) for row in case_rows])
            finite_rates = rates[np.isfinite(rates)]
            expected = EXPECTED_ORDERS[case.key][method]
            finest_rate = (
                float(finite_rates[-1]) if finite_rates.size else None)
            method_summary[method] = {
                "expected_order": expected,
                "finest_available_adjacent_rate": finest_rate,
                "finest_absolute_error": float(errors[-1]),
                "machine_precision": bool(np.all(errors < threshold)),
                "order_verified": (
                    bool(abs(finest_rate-expected) < 2.0e-2)
                    if expected is not None and finest_rate is not None
                    else expected is None and bool(np.all(errors < threshold))),
            }
        summary[case.key] = {
            "name": case.name,
            "polynomial": asdict(case),
            "methods": method_summary,
            "cancellation_indicator": (
                float(case_rows[0]["cancellation_indicator"])
                if np.isfinite(case_rows[0]["cancellation_indicator"])
                else None),
            "max_gauss_absolute_difference": max(
                float(row["gauss_absolute_difference"]) for row in case_rows),
        }
        rows.extend(case_rows)
    return rows, summary


def display_number(value: float, threshold: float) -> str:
    if value < threshold:
        return "machine precision"
    return f"{value:.8e}"


def display_rate(value: float) -> str:
    return "-" if not np.isfinite(value) else f"{value:.6f}"


def print_tables(rows: list[dict], threshold: float) -> None:
    for case in CASES:
        selected = [row for row in rows if row["case"] == case.key]
        print(f"\nCase {case.key}: {case.name}")
        print(
            " h       I_ref          E_NIRKPM       p_NI       "
            "E_NSRKPM       p_NS       E_NITI-SO      p_SO")
        for row in selected:
            print(
                f" {row['h']:<7g} {row['I_reference']:.8e} "
                f"{display_number(row['NIRKPM_absolute_error'], threshold):>17s} "
                f"{display_rate(row['NIRKPM_adjacent_rate']):>10s} "
                f"{display_number(row['NSRKPM(NIBT)_absolute_error'], threshold):>17s} "
                f"{display_rate(row['NSRKPM(NIBT)_adjacent_rate']):>10s} "
                f"{display_number(row['NITI-SO_absolute_error'], threshold):>17s} "
                f"{display_rate(row['NITI-SO_adjacent_rate']):>10s}")
        print("  second-order components")
        print("   h       I_DD            I_02            sum             chi")
        for row in selected:
            chi = row["cancellation_indicator"]
            chi_text = "-" if not np.isfinite(chi) else f"{chi:.6f}"
            print(
                f"   {row['h']:<7g} {row['I_DD']:.8e} "
                f"{row['I_02']:.8e} {row['I_DD_plus_I_02']:.8e} "
                f"{chi_text:>8s}")
        if case.key in ("B", "C"):
            print(
                "  cancellation indicator chi="
                f"{selected[0]['cancellation_indicator']:.8e}")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_error_case(
        case: PolynomialCase, rows: list[dict], output: Path,
        threshold: float, y_limits: tuple[float, float]) -> None:
    h = np.array([float(row["h"]) for row in rows])
    figure, axis = plt.subplots(figsize=(7.3, 5.4))
    for method in METHODS:
        error = np.array([
            float(row[f"{method}_absolute_error"]) for row in rows])
        visible = np.where(error >= threshold, error, np.nan)
        label = (
            method if np.any(np.isfinite(visible))
            else f"{method}: machine precision")
        axis.loglog(
            h, visible, linewidth=2.0, markersize=7,
            markerfacecolor="white", markeredgewidth=1.4,
            label=label, **STYLES[method])
    axis.set_ylim(*y_limits)
    axis.set_xlabel(r"Integration-domain size $h$")
    axis.set_ylabel(r"Absolute integration error $E_h$")
    axis.set_title(f"Case {case.key}: {case.name}")
    axis.grid(True, which="both", linestyle="--", alpha=0.4)
    axis.legend(fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_all_errors(
        rows: list[dict], output: Path, threshold: float,
        y_limits: tuple[float, float]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(13.2, 10.0), sharex=True,
                               sharey=True)
    for axis, case in zip(axes.ravel(), CASES):
        selected = [row for row in rows if row["case"] == case.key]
        h = np.array([float(row["h"]) for row in selected])
        for method in METHODS:
            error = np.array([
                float(row[f"{method}_absolute_error"]) for row in selected])
            visible = np.where(error >= threshold, error, np.nan)
            axis.loglog(
                h, visible, linewidth=1.9, markersize=6,
                markerfacecolor="white", markeredgewidth=1.3,
                label=method, **STYLES[method])
        axis.set_title(f"Case {case.key}: {case.name}")
        axis.grid(True, which="both", linestyle="--", alpha=0.4)
        axis.set_ylim(*y_limits)
    axes[1, 0].set_xlabel(r"Integration-domain size $h$")
    axes[1, 1].set_xlabel(r"Integration-domain size $h$")
    axes[0, 0].set_ylabel(r"Absolute integration error $E_h$")
    axes[1, 0].set_ylabel(r"Absolute integration error $E_h$")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    figure.suptitle("Intrinsic polynomial integration accuracy", y=0.995)
    figure.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
        ncol=3, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_cancellation(
        case: PolynomialCase, rows: list[dict], output: Path,
        threshold: float) -> None:
    h = np.array([float(row["h"]) for row in rows])
    dd = np.abs([float(row["I_DD"]) for row in rows])
    z2 = np.abs([float(row["I_02"]) for row in rows])
    total = np.abs([float(row["I_DD_plus_I_02"]) for row in rows])
    total_visible = np.maximum(total, threshold)
    figure, axis = plt.subplots(figsize=(7.3, 5.4))
    axis.loglog(h, dd, "o-", color="tab:orange", markerfacecolor="white",
                linewidth=2.0, label=r"$|I^{DD}|$")
    axis.loglog(h, z2, "s-", color="tab:blue", markerfacecolor="white",
                linewidth=2.0, label=r"$|I^{02}|$")
    total_label = r"$|I^{DD}+I^{02}|$"
    if np.all(total < threshold):
        total_label += rf" (zero; displayed at $10^{{{int(np.log10(threshold))}}}$)"
    axis.loglog(h, total_visible, "D--", color="tab:red",
                markerfacecolor="white", linewidth=2.0, label=total_label)
    axis.set_xlabel(r"Integration-domain size $h$")
    axis.set_ylabel("Absolute contribution")
    axis.set_title(f"Case {case.key}: second-order cancellation")
    axis.grid(True, which="both", linestyle="--", alpha=0.4)
    axis.legend(fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_bc_errors(
        rows: list[dict], output: Path, threshold: float) -> None:
    """Plot only Cases B/C, with an independent legend in each panel."""
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), sharex=True,
                               sharey=True)
    for axis, case_key in zip(axes, ("B", "C")):
        case = next(item for item in CASES if item.key == case_key)
        selected = [row for row in rows if row["case"] == case_key]
        h = np.array([float(row["h"]) for row in selected])
        for method in METHODS:
            error = np.array([
                float(row[f"{method}_absolute_error"]) for row in selected])
            visible = np.where(error >= threshold, error, np.nan)
            axis.loglog(
                h, visible, linewidth=2.0, markersize=7,
                markerfacecolor="white", markeredgewidth=1.4,
                label=method, **STYLES[method])
        axis.set_title(f"Case {case.key}: {case.name}")
        axis.set_xlabel(r"Integration-domain size $h$")
        axis.set_ylim(threshold, 1.0)
        axis.grid(True, which="both", linestyle="--", alpha=0.4)
        axis.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel(r"Absolute integration error $E_h$")
    figure.suptitle("Cases B and C: polynomial integration accuracy")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def plot_bc_contributions(
        rows: list[dict], output: Path, threshold: float) -> None:
    """Plot the B/C second-order terms with a legend in each panel."""
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), sharex=True,
                               sharey=True)
    for axis, case_key in zip(axes, ("B", "C")):
        case = next(item for item in CASES if item.key == case_key)
        selected = [row for row in rows if row["case"] == case_key]
        h = np.array([float(row["h"]) for row in selected])
        dd = np.abs([float(row["I_DD"]) for row in selected])
        z2 = np.abs([float(row["I_02"]) for row in selected])
        total = np.abs([
            float(row["I_DD_plus_I_02"]) for row in selected])
        total_visible = np.maximum(total, threshold)
        axis.loglog(
            h, dd, "o-", color="tab:orange", markerfacecolor="white",
            linewidth=2.0, label=r"$|I^{DD}|$")
        axis.loglog(
            h, z2, "s-", color="tab:blue", markerfacecolor="white",
            linewidth=2.0, label=r"$|I^{02}|$")
        total_label = r"$|I^{DD}+I^{02}|$"
        if np.all(total < threshold):
            total_label += " (zero; shown at threshold)"
        axis.loglog(
            h, total_visible, "D--", color="tab:red",
            markerfacecolor="white", linewidth=2.0, label=total_label)
        chi = float(selected[0]["cancellation_indicator"])
        axis.set_title(
            f"Case {case.key}: {case.name} " + rf"($\chi={chi:g}$)")
        axis.set_xlabel(r"Integration-domain size $h$")
        axis.grid(True, which="both", linestyle="--", alpha=0.4)
        axis.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Absolute second-order contribution")
    figure.suptitle("Cases B and C: second-order contribution comparison")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def write_bc_report(
        path: Path, rows: list[dict], cases_summary: dict) -> None:
    """Write a compact Chinese report containing only Cases B and C."""
    lines = [
        "# 算例 B、C 多项式积分精度结果",
        "",
        "本报告只整理 `NIRKPM`、`NSRKPM(NIBT)`、`NITI-SO` 在算例 B、C "
        "中的结果。误差均为相对解析积分的绝对误差。",
        "",
        "| 算例 | 方法 | 最细网格误差（h=0.0125） | 最细相邻阶次 | 理论阶次 |",
        "|---|---|---:|---:|---:|",
    ]
    for case_key in ("B", "C"):
        finest = [row for row in rows if row["case"] == case_key][-1]
        for method in METHODS:
            method_summary = cases_summary[case_key]["methods"][method]
            lines.append(
                f"| {case_key} | {method} | "
                f"{finest[f'{method}_absolute_error']:.8e} | "
                f"{method_summary['finest_available_adjacent_rate']:.6f} | "
                f"{method_summary['expected_order']:.0f} |")
    lines.extend([
        "",
        "## 二阶项关系",
        "",
        "- 算例 B：`I_DD = I_02 > 0`，两项相互增强，"
        "消减指标 `χ = 1`。NITI-SO 达到六阶。",
        "- 算例 C：`I_DD = -I_02`，两项完全抵消，"
        "消减指标 `χ = 0`。NIRKPM 与 NITI-SO 为六阶，"
        "仅保留 `I_DD` 的 NSRKPM(NIBT) 为四阶。",
        "",
        "解析参考积分与 5×5 Gauss 积分的最大绝对差异为 "
        f"`{max(cases_summary[key]['max_gauss_absolute_difference'] for key in ('B', 'C')):.3e}`。",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_bc_focus(
        rows: list[dict], cases_summary: dict, output_dir: Path,
        threshold: float) -> None:
    selected = [row for row in rows if row["case"] in ("B", "C")]
    write_csv(output_dir/"integration_accuracy_BC.csv", selected)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir/"summary_BC.json").open(
            "w", encoding="utf-8") as stream:
        json.dump(
            {key: cases_summary[key] for key in ("B", "C")},
            stream, indent=2)
    write_bc_report(output_dir/"RESULTS_BC_ZH.md", rows, cases_summary)
    plot_bc_errors(
        selected, output_dir/"plots/cases_BC_absolute_error.png", threshold)
    plot_bc_contributions(
        selected, output_dir/"plots/cases_BC_second_order_contributions.png",
        threshold)


def generate_plots(
        rows: list[dict], output_dir: Path, threshold: float) -> None:
    plot_dir = output_dir / "plots"
    y_limits = (threshold, 1.0)
    for case in CASES:
        selected = [row for row in rows if row["case"] == case.key]
        plot_error_case(
            case, selected, plot_dir/f"case_{case.key}_absolute_error.png",
            threshold, y_limits)
        if case.key in ("B", "C"):
            plot_cancellation(
                case, selected,
                plot_dir/f"case_{case.key}_second_order_contributions.png",
                threshold)
    plot_all_errors(
        rows, plot_dir/"all_cases_absolute_error.png", threshold, y_limits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h-values", nargs="+", type=float,
                        default=list(DEFAULT_H_VALUES))
    parser.add_argument("--roundoff-threshold", type=float,
                        default=ROUND_OFF_THRESHOLD)
    parser.add_argument("--output-dir", type=Path,
                        default=SCRIPT_DIR/"results")
    args = parser.parse_args()
    h_values = tuple(sorted(set(args.h_values), reverse=True))
    if not h_values or any(h <= 0.0 for h in h_values):
        raise ValueError("all h values must be positive")
    if args.roundoff_threshold <= 0.0:
        raise ValueError("roundoff threshold must be positive")

    rows, cases_summary = analyze(h_values, args.roundoff_threshold)
    print_tables(rows, args.roundoff_threshold)
    write_csv(args.output_dir/"integration_accuracy.csv", rows)
    summary = {
        "objective": "intrinsic polynomial integration accuracy",
        "methods": METHODS,
        "h_values": h_values,
        "roundoff_threshold": args.roundoff_threshold,
        "gauss_order": 5,
        "excluded_sources": [
            "RKPM shape functions", "finite-element shape functions",
            "PDE solvers", "boundary conditions", "matrix assembly",
            "implicit gradients", "numerical differentiation"],
        "cases": cases_summary,
        "all_expected_orders_verified": all(
            method["order_verified"]
            for case in cases_summary.values()
            for method in case["methods"].values()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/"summary.json").open(
            "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    generate_plots(rows, args.output_dir, args.roundoff_threshold)
    write_bc_focus(
        rows, cases_summary, args.output_dir/"cases_BC",
        args.roundoff_threshold)

    print("\nAsymptotic-order verification")
    for case_key, case_summary in cases_summary.items():
        for method, result in case_summary["methods"].items():
            measured = result["finest_available_adjacent_rate"]
            measured_text = (
                "machine precision" if measured is None else f"{measured:.6f}")
            print(
                f"  Case {case_key} {method:<14s}: measured={measured_text}, "
                f"expected={result['expected_order']}, "
                f"verified={result['order_verified']}")
    print(f"\nSaved results to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
