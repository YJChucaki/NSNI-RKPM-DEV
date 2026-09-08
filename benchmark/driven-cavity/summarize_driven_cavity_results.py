"""Summarize and compare the six RKPM driven-cavity result sets.

The expected data are three methods (NIRKPM, NSRKPM and NSRKPMDEV) on uniform
and nonuniform meshes.  The script writes a CSV table, a Markdown report,
common-scale field plots, particle-layout plots and vertical-centreline curves.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np


METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
MESHES = ("uniform", "nonuniform")


def parse_key_values(path: Path):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()
    return values


def result_folder(root: Path, method: str, mesh: str, level: int, nu: str):
    return root/("%s-driven-cavity-%s-mesh_%d-linear_ghost_True_nu%s"
                 % (method, mesh, level, nu))


def load_result(root: Path, method: str, mesh: str, level: int, nu: str):
    folder = result_folder(root, method, mesh, level, nu)
    required = (
        "nodes.txt", "disp.txt", "pressure.txt", "physical_node_flag.txt",
        "RKPM_diagnostics.txt", "run_parameters.txt")
    missing = [name for name in required if not (folder/name).exists()]
    if missing:
        raise FileNotFoundError("%s is missing: %s" % (folder, ", ".join(missing)))
    nodes = np.loadtxt(folder/"nodes.txt")
    displacement = np.loadtxt(folder/"disp.txt")
    pressure = np.loadtxt(folder/"pressure.txt")
    physical = np.loadtxt(folder/"physical_node_flag.txt", dtype=int).astype(bool)
    diagnostics = parse_key_values(folder/"RKPM_diagnostics.txt")
    parameters = parse_key_values(folder/"run_parameters.txt")
    return {
        "folder": folder,
        "method": method,
        "mesh": mesh,
        "nodes": nodes,
        "disp": displacement,
        "pressure": pressure,
        "physical": physical,
        "diagnostics": diagnostics,
        "parameters": parameters,
    }


def calculate_metrics(result):
    physical = result["physical"]
    displacement = result["disp"][physical]
    pressure = result["pressure"][physical]
    magnitude = np.linalg.norm(displacement, axis=1)
    diagnostics = result["diagnostics"]
    return {
        "method": result["method"],
        "mesh": result["mesh"],
        "total_nodes": result["nodes"].shape[0],
        "physical_nodes": int(np.count_nonzero(physical)),
        "ux_min": np.min(displacement[:, 0]),
        "ux_max": np.max(displacement[:, 0]),
        "uy_min": np.min(displacement[:, 1]),
        "uy_max": np.max(displacement[:, 1]),
        "displacement_magnitude_max": np.max(magnitude),
        "pressure_min": np.min(pressure),
        "pressure_max": np.max(pressure),
        "pressure_abs_p99": np.percentile(np.abs(pressure), 99.0),
        "relative_solver_residual": float(diagnostics["relative_solver_residual"]),
        "top_lid_boundary_error": float(diagnostics["top_lid_boundary_error"]),
        "fixed_wall_boundary_error": float(diagnostics["fixed_wall_boundary_error"]),
        "max_moment_condition": float(diagnostics["max_moment_condition"]),
    }


def write_csv(metrics, output: Path):
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)


def write_markdown(metrics, output: Path, level: int, nu: str):
    by_case = {(item["method"], item["mesh"]): item for item in metrics}
    uniform_pressure_ratio = (
        by_case[("NSRKPM", "uniform")]["pressure_abs_p99"]
        / by_case[("NSRKPMDEV", "uniform")]["pressure_abs_p99"])
    nonuniform_pressure_ratio = (
        by_case[("NSRKPM", "nonuniform")]["pressure_abs_p99"]
        / by_case[("NSRKPMDEV", "nonuniform")]["pressure_abs_p99"])
    lines = [
        "# 近不可压缩 Driven cavity 计算结果",
        "",
        "统一参数：加密等级 %d、线性 RKPM 基、E = 1e5、nu = %s、"
        "u0 = 0.1、计算域 [-1, 1]^2。" % (level, nu),
        "",
        "| 方法 | 网格 | max |u| | ux 范围 | uy 范围 | 压力范围 | "
        "P99(|p|) | 相对残差 | 顶盖误差 | 固定壁误差 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in metrics:
        lines.append(
            "| {method} | {mesh} | {displacement_magnitude_max:.6e} | "
            "[{ux_min:.3e}, {ux_max:.3e}] | [{uy_min:.3e}, {uy_max:.3e}] | "
            "[{pressure_min:.3e}, {pressure_max:.3e}] | "
            "{pressure_abs_p99:.3e} | {relative_solver_residual:.3e} | "
            "{top_lid_boundary_error:.3e} | "
            "{fixed_wall_boundary_error:.3e} |".format(**item))
    lines.extend([
        "",
        "## 数值观察",
        "",
        "- 六组计算的最大位移均为顶盖给定值 0.1，边界误差保持在 "
        "1e-10 量级或更小。",
        "- 规则网格中，NSRKPM 的 P99(|p|) 是 NSRKPMDEV 的 %.2f 倍；"
        "非规则网格中为 %.2f 倍。" % (
            uniform_pressure_ratio, nonuniform_pressure_ratio),
        "- NIRKPM 未加入稳定项，场分布中可看到更明显的节点积分振荡；"
        "NSRKPM 对完整材料矩阵稳定，在近不可压缩情况下产生较强的压力"
        "带；NSRKPMDEV 仅稳定偏量部分，其稳健压力幅值明显较低，且非规则"
        "网格的中心线竖向位移更接近对称解的零值。",
        "- 压力绝对极值包含顶盖与侧壁位移不连续造成的两个顶角奇异点。"
        "压力对比图使用六组数据共同的 99% 稳健绝对压力作为显示范围，"
        "以便观察内部压力场。",
        "",
        "## 对比图",
        "",
        "![规则与非规则粒子分布](mesh_comparison.png)",
        "",
        "![水平位移对比](ux_comparison.png)",
        "",
        "![竖向位移对比](uy_comparison.png)",
        "",
        "![位移模对比](displacement_magnitude_comparison.png)",
        "",
        "![静水压力对比](pressure_comparison.png)",
        "",
        "![竖向中心线位移](vertical_centerline_displacement.png)",
        "",
    ])
    output.write_text("\n".join(lines), encoding="utf-8")


def configure_matplotlib(output_dir: Path):
    config_dir = output_dir/"matplotlib-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(config_dir.resolve())
    import matplotlib
    matplotlib.use("Agg")


def common_field_limits(results, field_name: str):
    fields = []
    for result in results:
        physical = result["physical"]
        if field_name == "ux":
            field = result["disp"][physical, 0]
        elif field_name == "uy":
            field = result["disp"][physical, 1]
        elif field_name == "magnitude":
            field = np.linalg.norm(result["disp"][physical], axis=1)
        elif field_name == "pressure":
            field = result["pressure"][physical]
        fields.append(field)
    combined = np.concatenate(fields)
    if field_name == "pressure":
        limit = np.percentile(np.abs(combined), 99.0)
        return -limit, limit
    return float(np.min(combined)), float(np.max(combined))


def plot_field_comparison(results, field_name: str, output: Path):
    import matplotlib.colors as colors
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    titles = {
        "ux": r"horizontal displacement $u_x$",
        "uy": r"vertical displacement $u_y$",
        "magnitude": r"displacement magnitude $|u|$",
        "pressure": "hydrostatic pressure",
    }
    vmin, vmax = common_field_limits(results, field_name)
    if field_name in ("uy", "pressure") and vmin < 0 < vmax:
        scale = max(abs(vmin), abs(vmax))
        norm = colors.TwoSlopeNorm(vmin=-scale, vcenter=0.0, vmax=scale)
        levels = np.linspace(-scale, scale, 41)
    else:
        norm = colors.Normalize(vmin=vmin, vmax=vmax)
        levels = np.linspace(vmin, vmax, 41)

    fig, axes = plt.subplots(3, 2, figsize=(10, 13), constrained_layout=True)
    contour = None
    for axis, result in zip(axes.ravel(), results):
        physical = result["physical"]
        nodes = result["nodes"][physical]
        if field_name == "ux":
            field = result["disp"][physical, 0]
        elif field_name == "uy":
            field = result["disp"][physical, 1]
        elif field_name == "magnitude":
            field = np.linalg.norm(result["disp"][physical], axis=1)
        else:
            field = result["pressure"][physical]
        triangulation = mtri.Triangulation(nodes[:, 0], nodes[:, 1])
        contour = axis.tricontourf(
            triangulation, field, levels=levels, norm=norm, cmap="jet",
            extend="both")
        axis.set_title("%s — %s" % (result["method"], result["mesh"]))
        axis.set_aspect("equal")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    fig.colorbar(contour, ax=axes, shrink=0.75, label=titles[field_name])
    fig.suptitle("Driven cavity: "+titles[field_name], fontsize=15)
    fig.savefig(output, dpi=250)
    plt.close(fig)


def plot_meshes(results, output: Path):
    import matplotlib.pyplot as plt

    representatives = [
        next(item for item in results if item["method"] == "NIRKPM"
             and item["mesh"] == mesh)
        for mesh in MESHES
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    for axis, result in zip(axes, representatives):
        nodes = result["nodes"][result["physical"]]
        axis.scatter(nodes[:, 0], nodes[:, 1], s=3, facecolors="none",
                     edgecolors="black", linewidths=0.35)
        axis.set_title(result["mesh"]+" mesh")
        axis.set_aspect("equal")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    fig.suptitle("Driven-cavity physical particle distributions")
    fig.savefig(output, dpi=250)
    plt.close(fig)


def plot_vertical_centerline(results, output: Path):
    import matplotlib.pyplot as plt
    from scipy.interpolate import griddata

    colors = {"NIRKPM": "black", "NSRKPM": "tab:blue",
              "NSRKPMDEV": "tab:red"}
    styles = {"uniform": "-", "nonuniform": "--"}
    y_line = np.linspace(-1.0, 1.0, 301)
    sample_points = np.column_stack([np.zeros_like(y_line), y_line])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    for result in results:
        physical = result["physical"]
        nodes = result["nodes"][physical]
        label = "%s — %s" % (result["method"], result["mesh"])
        for component, axis in enumerate(axes):
            values = griddata(
                nodes, result["disp"][physical, component], sample_points,
                method="linear")
            axis.plot(values, y_line, color=colors[result["method"]],
                      linestyle=styles[result["mesh"]], label=label)
    axes[0].set_xlabel(r"$u_x(0,y)$")
    axes[1].set_xlabel(r"$u_y(0,y)$")
    for axis in axes:
        axis.set_ylabel("y")
        axis.grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle("Driven-cavity vertical-centreline displacement")
    fig.savefig(output, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("driven_cavity_results"))
    parser.add_argument("--level", type=int, default=2)
    parser.add_argument("--nu", default="0.4999")
    arguments = parser.parse_args()
    arguments.root.mkdir(parents=True, exist_ok=True)

    results = [
        load_result(arguments.root, method, mesh, arguments.level, arguments.nu)
        for method in METHODS for mesh in MESHES
    ]
    metrics = [calculate_metrics(result) for result in results]
    write_csv(metrics, arguments.root/"driven_cavity_summary.csv")
    write_markdown(metrics, arguments.root/"README.md", arguments.level, arguments.nu)

    image_dir = arguments.root/"png"
    image_dir.mkdir(parents=True, exist_ok=True)
    configure_matplotlib(arguments.root)
    plot_meshes(results, image_dir/"mesh_comparison.png")
    plot_field_comparison(results, "ux", image_dir/"ux_comparison.png")
    plot_field_comparison(results, "uy", image_dir/"uy_comparison.png")
    plot_field_comparison(
        results, "magnitude", image_dir/"displacement_magnitude_comparison.png")
    plot_field_comparison(results, "pressure", image_dir/"pressure_comparison.png")
    plot_vertical_centerline(
        results, image_dir/"vertical_centerline_displacement.png")
    print("Wrote driven-cavity comparison to %s" % arguments.root)


if __name__ == "__main__":
    main()
