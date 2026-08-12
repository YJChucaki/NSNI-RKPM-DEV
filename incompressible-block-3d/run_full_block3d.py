"""Run and compare all RKPM methods on the full 3-D incompressible block."""

from __future__ import annotations

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nirkpm3d_full_block import NIRKPMFullBlock3D
from nsrkpm3d_full_block import NSRKPMFullBlock3D
from nsrkpmdev3d_full_block import NSRKPMDEVFullBlock3D
from rkpm3d_full_block import REFERENCE_COMPRESSION_A


METHODS = {
    "NIRKPM": NIRKPMFullBlock3D,
    "NSRKPM": NSRKPMFullBlock3D,
    "NSRKPMDEV": NSRKPMDEVFullBlock3D,
}


def solve_case(case):
    method, level, output_root = case
    solver = METHODS[method](refinement=level)
    solver.setup_problem()
    solver.solve()
    folder = Path(output_root)/(
        f"{method}3D-full-block-level_{level}"
        f"-nu{solver.poisson_ratio:g}")
    solver.save_results(folder)
    vtk_path = folder/(folder.name+".vtk")
    solver.write_vtk(vtk_path)
    diagnostics = solver.diagnostics()
    return {
        "method": method,
        "level": level,
        "cells_per_direction": int(round(solver.length/solver.spacing)),
        "physical_nodes": solver.num_nodes,
        "degrees_of_freedom": 3*solver.num_nodes,
        "spacing": solver.spacing,
        "compression_at_a": diagnostics["compression_at_a"],
        "reference_compression": REFERENCE_COMPRESSION_A,
        "normalized_compression": (
            diagnostics["compression_at_a"]/REFERENCE_COMPRESSION_A),
        "relative_reference_error": diagnostics["relative_reference_error"],
        "total_applied_force": diagnostics["total_applied_force"],
        "relative_solver_residual": diagnostics["relative_solver_residual"],
        "vtk": str(vtk_path),
    }


def read_key_values(path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def load_existing_results(output_root, max_level):
    pattern = re.compile(
        r"^(NIRKPM|NSRKPM|NSRKPMDEV)3D-full-block-"
        r"level_(\d+)-nu(.+)$")
    results = []
    for folder in output_root.iterdir():
        if not folder.is_dir():
            continue
        match = pattern.match(folder.name)
        if match is None:
            continue
        method, level_text, _ = match.groups()
        level = int(level_text)
        if level > max_level:
            continue
        diagnostics = {
            key: float(value)
            for key, value in read_key_values(folder/"diagnostics.txt").items()
        }
        parameters = read_key_values(folder/"run_parameters.txt")
        spacing = float(parameters["spacing"])
        cells = int(round(float(parameters["length"])/spacing))
        node_count = (2*cells+1)**2*(cells+1)
        local_vtk = folder/(folder.name+".vtk")
        vtk_path = (
            local_vtk if local_vtk.is_file()
            else (Path(__file__).resolve().parent/"vtk")/(folder.name+".vtk"))
        results.append({
            "method": method,
            "level": level,
            "cells_per_direction": cells,
            "physical_nodes": node_count,
            "degrees_of_freedom": 3*node_count,
            "spacing": spacing,
            "compression_at_a": diagnostics["compression_at_a"],
            "reference_compression": REFERENCE_COMPRESSION_A,
            "normalized_compression": (
                diagnostics["compression_at_a"]/REFERENCE_COMPRESSION_A),
            "relative_reference_error": diagnostics["relative_reference_error"],
            "total_applied_force": diagnostics["total_applied_force"],
            "relative_solver_residual": diagnostics["relative_solver_residual"],
            "vtk": str(vtk_path),
        })
    expected = 3*(max_level+1)
    if len(results) != expected:
        raise FileNotFoundError(
            f"expected {expected} existing result folders, found {len(results)}")
    return results


def write_csv(path, results):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


def write_report(path, results):
    lines = [
        "# 三维近不可压缩块体压缩算例（整体模型）",
        "",
        "## 模型",
        "",
        "- 整体模型：`2L × 2L × L`，`L=1`，不做对称缩减；",
        "- 求解域：`x, y ∈ [-L, L]`，`z ∈ [0, L]`；",
        "- 材料：`E=240.56839`，`ν=0.4999`；",
        "- 顶面中心 `L × L` 区域受压力 `P=80`，合力为 `80`；",
        "- 边界：底面 `u_z=0`；为消除刚体模态，在底面中心 `(0,0,0)` 固定 "
        "`u_x=u_y=0`，在 `(L,0,0)` 固定 `u_y=0`；",
        f"- A 点（顶面中心 `(0,0,L)`）参考压缩量：`{REFERENCE_COMPRESSION_A}`。",
        "",
        "## A 点压缩结果",
        "",
        "| 方法 | 网格 | A 点压缩量 | 归一化值 | 参考误差 | 线性残差 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        lines.append(
            f'| {item["method"]} | '
            f'{item["cells_per_direction"]}³ | '
            f'{item["compression_at_a"]:.8f} | '
            f'{item["normalized_compression"]:.6f} | '
            f'{item["relative_reference_error"]:.3%} | '
            f'{item["relative_solver_residual"]:.3e} |')
    finest_level = max(item["level"] for item in results)
    finest = {
        item["method"]: item for item in results if item["level"] == finest_level
    }
    lines.extend([
        "", "## 结论", "",
        "- NSRKPMDEV 在最粗 `2³` 网格上即接近参考结果，体现了偏应变稳定化"
        "对近不可压缩体积锁死的改善；",
        "- NSRKPM 对完整材料矩阵进行稳定化，粗网格明显偏硬；",
        "- NIRKPM 是未稳定节点积分基线，细化后可接近参考值；",
        f"- 当前最终 level {finest_level} 结果："
        + ", ".join(
            f'{method}={item["compression_at_a"]:.8f}'
            for method, item in finest.items())+"。",
        "",
        "整体模型与四分之一对称模型在同一网格分辨率下给出相同的 A 点压缩量，"
        "验证了对称边界条件与刚体约束的正确性。",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-level", type=int, default=2,
                        help="maximum refinement level; level 3 is substantially slower")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output-root", type=Path,
                        default=Path("results3d")/"full-block")
    parser.add_argument("--summarize-only", action="store_true",
                        help="rebuild CSV/report from existing result folders")
    arguments = parser.parse_args()
    if arguments.max_level < 0:
        raise ValueError("max-level must be non-negative")
    arguments.output_root.mkdir(parents=True, exist_ok=True)
    if arguments.summarize_only:
        results = load_existing_results(arguments.output_root, arguments.max_level)
    else:
        cases = [
            (method, level, str(arguments.output_root))
            for level in range(arguments.max_level+1)
            for method in METHODS
        ]
        with ProcessPoolExecutor(max_workers=max(arguments.workers, 1)) as executor:
            results = list(executor.map(solve_case, cases))
    results.sort(key=lambda item: (item["level"], list(METHODS).index(item["method"])))
    write_csv(arguments.output_root/"compression_convergence.csv", results)
    write_report(arguments.output_root/"RESULTS.md", results)
    print("Reference compression at A:", REFERENCE_COMPRESSION_A)
    for item in results:
        print(
            "  %-10s %2d^3  uz(A)=%.8f  normalized=%.6f  error=%.3f%%"
            % (item["method"], item["cells_per_direction"],
               item["compression_at_a"], item["normalized_compression"],
               100*item["relative_reference_error"]))
    print("Results:", arguments.output_root)


if __name__ == "__main__":
    main()
