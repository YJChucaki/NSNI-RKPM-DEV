"""Verify the stiffness/load/solution error relationship in the TeX note.

The TeX problem on ``[0, 1]^2`` with ``u=exp(5 X+3 Y)`` is evaluated through
the affine coordinates ``x=2X-1`` and ``y=2Y-1`` already used by this
directory.  Apart from an irrelevant constant factor, the manufactured
solution is therefore ``exp(2.5 x+1.5 y)`` on ``[-1, 1]^2``.  In two space
dimensions the mapped weak form has the same stiffness and load vectors.

For each grid, one RK approximation is used to assemble all three nodal
stiffness matrices, a high-order Gauss reference stiffness, a nodal load and a
high-order Gauss load.  Non-interpolatory Dirichlet data are imposed by the
same Lagrange-multiplier constraint for every system.

Writing the constrained reference system as ``A x=b`` and a nodal system as
``(A+dA)(x+e)=b+db`` gives

    e_first = A^{-1}(db-dA x),
    e_exact = (A+dA)^{-1}(db-dA x).

The first expression is the TeX first-order perturbation formula; the second
is an exact finite-perturbation identity and is included as an implementation
check.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, csr_matrix
from scipy.sparse.linalg import spsolve

from analyze_stiffness_operator_accuracy import assemble_gauss_reference
import chen_2013_dni_poisson as benchmark


SCRIPT_DIR = Path(__file__).resolve().parent
METHODS = ("NIRKPM", "NSRKPM", "NITI-SO")
TEX_WAVE_VECTOR_ON_MAPPED_DOMAIN = np.array([2.5, 1.5])
DEFAULT_GRID_SIZES = (6, 11, 21)


@contextmanager
def tex_manufactured_solution():
    """Temporarily install the mapped exponential used by the TeX check."""
    names = (
        "exact_solution", "exact_gradient", "source",
        "source_gradient", "source_hessian")
    original = {name: getattr(benchmark, name) for name in names}
    wave = TEX_WAVE_VECTOR_ON_MAPPED_DOMAIN
    wave_norm_squared = float(wave @ wave)

    def exact_solution(points: np.ndarray) -> np.ndarray:
        return np.exp(points @ wave)

    def exact_gradient(points: np.ndarray) -> np.ndarray:
        return exact_solution(points)[:, None]*wave

    def source(points: np.ndarray) -> np.ndarray:
        return -wave_norm_squared*exact_solution(points)

    def source_gradient(points: np.ndarray) -> np.ndarray:
        return -wave_norm_squared*exact_gradient(points)

    def source_hessian(points: np.ndarray) -> np.ndarray:
        return (-wave_norm_squared*exact_solution(points)[:, None, None]
                * np.outer(wave, wave)[None, :, :])

    benchmark.exact_solution = exact_solution
    benchmark.exact_gradient = exact_gradient
    benchmark.source = source
    benchmark.source_gradient = source_gradient
    benchmark.source_hessian = source_hessian
    try:
        yield
    finally:
        for name, function in original.items():
            setattr(benchmark, name, function)


def relative_norm(value: np.ndarray, reference: np.ndarray) -> float:
    denominator = np.linalg.norm(reference)
    if denominator == 0.0:
        raise ZeroDivisionError("reference norm is zero")
    return float(np.linalg.norm(value)/denominator)


def cosine_correlation(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left)*np.linalg.norm(right)
    if denominator == 0.0:
        return float("nan")
    return float(np.dot(left, right)/denominator)


def method_operators(problem: benchmark.ScalarDNIRKPM) -> dict[str, np.ndarray]:
    base = problem.base_stiffness.toarray()
    first = problem.first_order_taylor_stiffness.toarray()
    complete_second = problem.complete_second_order_taylor_stiffness.toarray()
    stabilization = problem.stabilization_stiffness.toarray()
    return {
        "NIRKPM": base,
        "NSRKPM": base+stabilization,
        "NITI-SO": base+first+complete_second,
    }


def constrained_matrix(stiffness: np.ndarray, constraint: csr_matrix):
    return bmat([
        [csr_matrix(stiffness), constraint.T],
        [constraint, None],
    ], format="csr")


def solve_constrained(
        stiffness: np.ndarray, force: np.ndarray, constraint: csr_matrix,
        boundary_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, csr_matrix]:
    matrix = constrained_matrix(stiffness, constraint)
    rhs = np.concatenate((force, boundary_values))
    solution = spsolve(matrix, rhs)
    return solution, rhs, matrix


def l2_error(
        problem: benchmark.ScalarDNIRKPM, coefficients: np.ndarray,
        gauss_order: int) -> float:
    problem.coefficients = coefficients.copy()
    return float(problem.error_norms(gauss_order).l2_relative)


def analyze_grid(
        grid_size: int, support_factor: float, reference_order: int,
        error_order: int,
        verification_order: int | None = None) -> tuple[list[dict], dict]:
    started = time.time()
    problem = benchmark.ScalarDNIRKPM(
        grid_size, support_factor=support_factor,
        kernel="paper-tensor-product", method="NSRKPM",
        mesh_type="uniform", load_integration="nodal")
    problem.setup()

    operators = method_operators(problem)
    reference_stiffness = assemble_gauss_reference(problem, reference_order)
    reference_force = problem._assemble_gauss_load(reference_order)
    reference_verification = {}
    if verification_order is not None:
        verified_stiffness = assemble_gauss_reference(
            problem, verification_order)
        verified_force = problem._assemble_gauss_load(verification_order)
        reference_verification = {
            "reference_order": reference_order,
            "verification_order": verification_order,
            "stiffness_relative_difference": relative_norm(
                reference_stiffness-verified_stiffness,
                verified_stiffness),
            "load_relative_difference": relative_norm(
                reference_force-verified_force, verified_force),
        }
    nodal_force = problem.nodal_force.copy()
    constraint = problem._boundary_constraint().tocsr()
    boundary_values = problem._boundary_values()
    reference_solution, reference_rhs, reference_matrix = solve_constrained(
        reference_stiffness, reference_force, constraint, boundary_values)
    node_count = problem.nodes.shape[0]
    reference_coefficients = reference_solution[:node_count]
    reference_l2 = l2_error(problem, reference_coefficients, error_order)

    rows: list[dict] = []
    for method in METHODS:
        stiffness = operators[method]
        delta_stiffness = stiffness-reference_stiffness
        stiffness_action = delta_stiffness @ reference_coefficients
        stiffness_error = relative_norm(delta_stiffness, reference_stiffness)
        stiffness_action_error = relative_norm(
            stiffness_action, reference_stiffness @ reference_coefficients)

        for load_case, force in (("nodal", nodal_force),
                                 ("gauss", reference_force)):
            delta_force = force-reference_force
            combined = delta_force-stiffness_action
            perturbed_solution, perturbed_rhs, perturbed_matrix = (
                solve_constrained(
                    stiffness, force, constraint, boundary_values))
            actual_error = perturbed_solution-reference_solution
            perturbation_rhs = np.concatenate((
                combined, np.zeros(constraint.shape[0])))
            first_order_error = spsolve(reference_matrix, perturbation_rhs)
            exact_identity_error = spsolve(
                perturbed_matrix, perturbation_rhs)
            actual_coeff_error = actual_error[:node_count]
            first_coeff_error = first_order_error[:node_count]
            exact_coeff_error = exact_identity_error[:node_count]
            actual_error_norm = np.linalg.norm(actual_coeff_error)
            first_discrepancy = np.linalg.norm(
                first_coeff_error-actual_coeff_error)
            exact_discrepancy = np.linalg.norm(
                exact_coeff_error-actual_coeff_error)
            numerical_coefficients = perturbed_solution[:node_count]
            rows.append({
                "grid_size": grid_size,
                "N": node_count,
                "h_mapped": problem.h,
                "method": method,
                "load_integration": load_case,
                "E_K_frobenius": stiffness_error,
                "delta_K_u_relative": stiffness_action_error,
                "delta_f_relative": relative_norm(
                    delta_force, reference_force),
                "rho_delta_f_delta_K_u": cosine_correlation(
                    delta_force, stiffness_action),
                "combined_residual_relative": relative_norm(
                    combined, reference_force),
                "cancellation_ratio": float(
                    np.linalg.norm(combined)/max(
                        np.linalg.norm(delta_force)+np.linalg.norm(
                            stiffness_action), np.finfo(float).eps)),
                "coefficient_error_relative_to_gauss_discrete": relative_norm(
                    actual_coeff_error, reference_coefficients),
                "first_order_prediction_relative_discrepancy": float(
                    first_discrepancy/max(
                        actual_error_norm, np.finfo(float).eps)),
                "first_order_prediction_norm_ratio": float(
                    np.linalg.norm(first_coeff_error)/max(
                        actual_error_norm, np.finfo(float).eps)),
                "first_order_prediction_cosine": cosine_correlation(
                    first_coeff_error, actual_coeff_error),
                "exact_identity_relative_discrepancy": float(
                    exact_discrepancy/max(
                        actual_error_norm, np.finfo(float).eps)),
                "E_u_L2_relative_to_analytical": l2_error(
                    problem, numerical_coefficients, error_order),
                "reference_E_u_L2_relative_to_analytical": reference_l2,
                "linear_system_relative_residual": float(
                    np.linalg.norm(
                        perturbed_matrix @ perturbed_solution-perturbed_rhs)
                    / max(np.linalg.norm(perturbed_rhs), 1.0)),
            })

    diagnostics = {
        "grid_size": grid_size,
        "N": node_count,
        "h_mapped": problem.h,
        "reference_E_u_L2_relative_to_analytical": reference_l2,
        "reference_system_relative_residual": float(
            np.linalg.norm(
                reference_matrix @ reference_solution-reference_rhs)
            / max(np.linalg.norm(reference_rhs), 1.0)),
        "elapsed_seconds": time.time()-started,
        "reference_quadrature_verification": reference_verification,
    }
    return rows, diagnostics


def ordering(values: dict[str, float]) -> list[str]:
    return sorted(values, key=values.get)


def summarize(rows: list[dict], diagnostics: list[dict]) -> dict:
    by_grid: dict[str, dict] = {}
    for grid_size in sorted({int(row["grid_size"]) for row in rows}):
        selected = [row for row in rows if int(row["grid_size"]) == grid_size]
        stiffness = {
            row["method"]: float(row["E_K_frobenius"])
            for row in selected if row["load_integration"] == "gauss"
        }
        solution_orderings = {}
        for load_case in ("nodal", "gauss"):
            solution = {
                row["method"]: float(row["E_u_L2_relative_to_analytical"])
                for row in selected if row["load_integration"] == load_case
            }
            solution_orderings[load_case] = ordering(solution)
        by_grid[str(grid_size)] = {
            "stiffness_error_order_best_to_worst": ordering(stiffness),
            "solution_error_order_nodal_best_to_worst": (
                solution_orderings["nodal"]),
            "solution_error_order_gauss_best_to_worst": (
                solution_orderings["gauss"]),
        }

    finest_grid = max(int(row["grid_size"]) for row in rows)
    finest = [row for row in rows if int(row["grid_size"]) == finest_grid]
    nodal = {row["method"]: row for row in finest
             if row["load_integration"] == "nodal"}
    gauss = {row["method"]: row for row in finest
             if row["load_integration"] == "gauss"}
    expected_stiffness_order = ["NITI-SO", "NSRKPM", "NIRKPM"]
    expected_gauss_solution_order = ["NITI-SO", "NSRKPM", "NIRKPM"]
    actual_stiffness_order = by_grid[str(finest_grid)][
        "stiffness_error_order_best_to_worst"]
    actual_gauss_order = by_grid[str(finest_grid)][
        "solution_error_order_gauss_best_to_worst"]
    return {
        "coordinate_mapping": {
            "TeX_domain": "[0,1] x [0,1]",
            "computational_domain": "[-1,1] x [-1,1]",
            "mapping": "x=2X-1, y=2Y-1",
            "TeX_wave_vector": [5.0, 3.0],
            "mapped_wave_vector": TEX_WAVE_VECTOR_ON_MAPPED_DOMAIN.tolist(),
        },
        "per_grid_orderings": by_grid,
        "finest_grid": finest_grid,
        "expected_stiffness_order_best_to_worst": expected_stiffness_order,
        "actual_stiffness_order_best_to_worst": actual_stiffness_order,
        "stiffness_order_verified": actual_stiffness_order == expected_stiffness_order,
        "expected_gauss_solution_order_best_to_worst": (
            expected_gauss_solution_order),
        "actual_gauss_solution_order_best_to_worst": actual_gauss_order,
        "gauss_solution_order_verified": (
            actual_gauss_order == expected_gauss_solution_order),
        "nodal_solution_order_best_to_worst": by_grid[str(finest_grid)][
            "solution_error_order_nodal_best_to_worst"],
        "load_stiffness_coupling_changes_solution_order": (
            by_grid[str(finest_grid)]["solution_error_order_nodal_best_to_worst"]
            != actual_gauss_order),
        "max_exact_identity_relative_discrepancy": max(
            float(row["exact_identity_relative_discrepancy"]) for row in rows),
        "max_linear_system_relative_residual": max(
            float(row["linear_system_relative_residual"]) for row in rows),
        "finest_grid_max_first_order_relative_discrepancy": max(
            float(row["first_order_prediction_relative_discrepancy"])
            for row in finest),
        "finest_grid_nodal_metrics": {
            method: {
                "E_K": float(nodal[method]["E_K_frobenius"]),
                "E_u": float(nodal[method]["E_u_L2_relative_to_analytical"]),
                "rho": float(nodal[method]["rho_delta_f_delta_K_u"]),
                "cancellation_ratio": float(nodal[method]["cancellation_ratio"]),
            } for method in METHODS
        },
        "finest_grid_gauss_metrics": {
            method: {
                "E_K": float(gauss[method]["E_K_frobenius"]),
                "E_u": float(gauss[method]["E_u_L2_relative_to_analytical"]),
            } for method in METHODS
        },
        "grid_diagnostics": diagnostics,
    }


def write_outputs(output_dir: Path, rows: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "global_error_relationship.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=True)

    finest = summary["finest_grid"]
    lines = [
        "# TeX 整体误差关系数值验证",
        "",
        ("TeX 的 `[0,1]^2`、`u=exp(5X+3Y)` 通过仿射映射在程序已有的 "
         "`[-1,1]^2` 上计算；相应指数向量为 `(2.5,1.5)`。三种方法共用 "
         "RK 近似、边界约束和 Gauss 参考系统。"),
        "",
        f"## 最细网格 {finest}x{finest}",
        "",
        "| 方法 | E_K | 节点载荷 E_u | rho | 抵消比 | Gauss 载荷 E_u |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        nodal = summary["finest_grid_nodal_metrics"][method]
        gauss = summary["finest_grid_gauss_metrics"][method]
        lines.append(
            f"| {method} | {nodal['E_K']:.6e} | {nodal['E_u']:.6e} | "
            f"{nodal['rho']:.6f} | {nodal['cancellation_ratio']:.6e} | "
            f"{gauss['E_u']:.6e} |")
    finest_diagnostics = next(
        item for item in summary["grid_diagnostics"]
        if int(item["grid_size"]) == int(finest))
    quadrature_check = finest_diagnostics[
        "reference_quadrature_verification"]
    lines.extend([
        "",
        "## 自动判定",
        "",
        ("- 刚度误差从小到大：`" + " < ".join(
            summary["actual_stiffness_order_best_to_worst"]) + "`。"),
        ("- 节点载荷解误差从小到大：`" + " < ".join(
            summary["nodal_solution_order_best_to_worst"]) + "`。"),
        ("- Gauss 载荷解误差从小到大：`" + " < ".join(
            summary["actual_gauss_solution_order_best_to_worst"]) + "`。"),
        ("- 节点载荷与 Gauss 载荷是否改变解误差排序：`" + str(
            summary["load_stiffness_coupling_changes_solution_order"]) + "`。"),
        ("- 有限扰动精确恒等式最大相对偏差：`" +
         f"{summary['max_exact_identity_relative_discrepancy']:.3e}`。"),
        ("- 最细网格一阶近似相对偏差最大值：`" +
         f"{summary['finest_grid_max_first_order_relative_discrepancy']:.3e}`。"),
    ])
    if quadrature_check:
        lines.extend([
            (f"- 参考积分 {quadrature_check['reference_order']}"
             f" 阶与 {quadrature_check['verification_order']} 阶的刚度/载荷相对差："
             f"`{quadrature_check['stiffness_relative_difference']:.3e}` / "
             f"`{quadrature_check['load_relative_difference']:.3e}`。"),
        ])
    lines.extend([
        "",
        ("注意：`E_K` 是 TeX 定义的原始区域矩阵 Frobenius 相对误差；"
         "`E_u` 是相对解析解的 L2 误差；抵消比为 "
         "`||delta_f-delta_K*u_G||/(||delta_f||+||delta_K*u_G||)`，越小表示"
         "抵消越强。"),
        "",
        "## 对 TeX 结论的解释",
        "",
        ("离散系统的有限扰动精确关系应写成 "
         "`e=(K+delta_K)^(-1)(delta_f-delta_K*u)`；用 `K^(-1)` 是其一阶"
         "近似。本实验的矩阵 Frobenius 扰动并不小，因此一阶式能解释误差耦合"
         "机制，但不能保证精确预测误差幅值。"),
        "",
        ("消除载荷误差后，解误差由 `K^(-1) delta_K u` 控制，而不是仅由"
         "未加权的 `||delta_K||_F` 控制。因此 Gauss 载荷下 NITI-SO 的解最"
         "准确，与其 `E_K` 并非最小并不矛盾；TeX 中从 Frobenius `E_K` 直接"
         "推出 `E_u` 同序的表述需要加上稳定性和解相关算子作用的条件。"),
        "",
    ])
    (output_dir / "SUMMARY_ZH.md").write_text(
        "\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify the TeX stiffness/load/solution error relationship")
    parser.add_argument("--grid-sizes", type=int, nargs="+",
                        default=list(DEFAULT_GRID_SIZES))
    parser.add_argument("--support-factor", type=float,
                        default=benchmark.SUPPORT_FACTOR)
    parser.add_argument("--reference-order", type=int, default=8)
    parser.add_argument(
        "--verify-reference-order", type=int, default=10,
        help="second stiffness/load quadrature on the finest grid; 0 disables")
    parser.add_argument("--error-order", type=int, default=8)
    parser.add_argument(
        "--output-dir", type=Path,
        default=SCRIPT_DIR / "results_global_error_relationship")
    args = parser.parse_args()
    if min(args.grid_sizes) < 3:
        raise ValueError("grid sizes must be at least 3")
    if args.support_factor <= 0.0:
        raise ValueError("support factor must be positive")
    if args.reference_order < 1 or args.error_order < 1:
        raise ValueError("quadrature orders must be positive")
    if args.verify_reference_order < 0:
        raise ValueError("verification quadrature order cannot be negative")

    rows: list[dict] = []
    diagnostics: list[dict] = []
    grid_sizes = sorted(set(args.grid_sizes))
    with tex_manufactured_solution():
        for grid_size in grid_sizes:
            verification_order = (
                args.verify_reference_order
                if (grid_size == grid_sizes[-1]
                    and args.verify_reference_order > 0)
                else None)
            grid_rows, grid_diagnostics = analyze_grid(
                grid_size, args.support_factor, args.reference_order,
                args.error_order, verification_order)
            rows.extend(grid_rows)
            diagnostics.append(grid_diagnostics)
            print(
                f"[{grid_size}x{grid_size}] reference L2="
                f"{grid_diagnostics['reference_E_u_L2_relative_to_analytical']:.6e}, "
                f"elapsed={grid_diagnostics['elapsed_seconds']:.1f}s",
                flush=True)
    summary = summarize(rows, diagnostics)
    write_outputs(args.output_dir, rows, summary)
    print("\nFinest-grid orderings (best -> worst)")
    print("  stiffness:", " < ".join(
        summary["actual_stiffness_order_best_to_worst"]))
    print("  nodal load:", " < ".join(
        summary["nodal_solution_order_best_to_worst"]))
    print("  Gauss load:", " < ".join(
        summary["actual_gauss_solution_order_best_to_worst"]))
    print("  exact identity max discrepancy: "
          f"{summary['max_exact_identity_relative_discrepancy']:.3e}")
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
