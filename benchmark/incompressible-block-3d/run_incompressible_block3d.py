"""Run and compare all RKPM methods on the 3-D incompressible block."""

from __future__ import annotations

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from nirkpm3d_incompressible_block import NIRKPMIncompressibleBlock3D
from nsrkpm3d_incompressible_block import NSRKPMIncompressibleBlock3D
from nsrkpmdev3d_incompressible_block import NSRKPMDEVIncompressibleBlock3D
from nsrkpmstab3d_incompressible_block import NSRKPMstabIncompressibleBlock3D
from rkpm3d_incompressible_block import REFERENCE_COMPRESSION_A


METHODS = {
    "NIRKPM": NIRKPMIncompressibleBlock3D,
    "NSRKPM": NSRKPMIncompressibleBlock3D,
    "NSRKPMDEV": NSRKPMDEVIncompressibleBlock3D,
    "NSRKPMstab": NSRKPMstabIncompressibleBlock3D,
}


def solve_case(case):
    method, level, output_root, mesh_type = case
    perturbation = 0.0 if mesh_type == "uniform" else 0.25
    solver = METHODS[method](refinement=level,
                             grid_perturbation_scale=perturbation)
    solver.setup_problem()
    solver.solve()
    folder = Path(output_root)/(
        f"{method}3D-incompressible-block-level_{level}"
        f"-nu{solver.poisson_ratio:g}"
        + ("-nonuniform" if mesh_type == "nonuniform" else ""))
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
        r"^(NIRKPM|NSRKPM|NSRKPMDEV|NSRKPMstab)3D-incompressible-block-"
        r"level_(\d+)-nu(.+?)(-nonuniform)?$")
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
        node_count = (cells+1)**3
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
    expected = len(METHODS)*(max_level+1)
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
        "# 三维近不可压缩块体压缩算例", "",
        "## 模型", "",
        "- 完整模型：`2L × 2L × L`，`L=1`；",
        "- 四分之一模型：`0≤x,y,z≤L`；",
        "- 材料：`E=240.56839`，`ν=0.4999`；",
        "- 顶面中心 `L × L` 区域受压力 `P=80`；",
        "- 四分之一模型受载面积为 `L²/4`，总压力合力为 `20`；",
        "- 边界：底面 `u_z=0`，对称面 `x=0` 上 `u_x=0`，"
        "`y=0` 上 `u_y=0`；",
        f"- 点 A 参考压缩量：`{REFERENCE_COMPRESSION_A}`。", "",
        "## A 点压缩结果", "",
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
        "- NSRKPMDEV 在最粗 `2³` 网格上已经接近参考结果，体现了偏应变稳定化"
        "对近不可压缩体积锁死的改善；",
        "- NSRKPM 对完整材料矩阵进行稳定化，粗网格明显偏硬；",
        "- NSRKPMstab 用剪切模量稳定体积泰勒项，在避免完整体积模量过硬的"
        "同时保留体积通道稳定化；",
        "- NIRKPM 是未稳定节点积分基线，细化后可接近参考值，但不具备稳定化保证；",
        f'- 当前最细 level {finest_level} 结果：'
        + ", ".join(
            f'{method}={item["compression_at_a"]:.8f}'
            for method, item in finest.items())+"。", "",
        "每个结果目录均包含位移、压力和六分量应力；根目录的 `vtk` 子目录"
        "汇总全部 legacy VTK 文件。", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-level", type=int, default=2,
                        help="maximum refinement level; level 3 is substantially slower")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output-root", type=Path,
                        default=Path("results3d")/"incompressible-block")
    parser.add_argument("--mesh-type", choices=["uniform", "nonuniform"],
                        default="uniform",
                        help="Mesh type (default: uniform; nonuniform "
                             "perturbs interior nodes by 0.25 h).")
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
            (method, level, str(arguments.output_root),
             arguments.mesh_type)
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
