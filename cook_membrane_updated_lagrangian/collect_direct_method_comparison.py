"""Collect direct-boundary Cook results for the three RKPM methods."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


RESULTS = Path(__file__).resolve().parent/"results_updated_lagrangian"
OUTPUT = RESULTS/"comparison_direct"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
RESOLUTIONS = (4, 8, 12, 16)
REFERENCE = 6.9253


def case_folder(method: str, resolution: int) -> Path:
    return RESULTS/(
        f"{method}-UL-Cook-{resolution}x{resolution}-traction6.25-direct")


def read_summary(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(" = ", 1)
        result[key] = value
    return result


def triangles(resolution: int) -> np.ndarray:
    items = []
    width = resolution+1
    for i in range(resolution):
        for j in range(resolution):
            n00 = i*width+j
            n10 = (i+1)*width+j
            n11 = (i+1)*width+j+1
            n01 = i*width+j+1
            items.extend(((n00, n10, n11), (n00, n11, n01)))
    return np.asarray(items, dtype=int)


def collect_rows() -> list[dict]:
    rows = []
    for method in METHODS:
        for resolution in RESOLUTIONS:
            summary = read_summary(case_folder(method, resolution)/"run_summary.txt")
            rows.append({
                "method": method,
                "resolution": resolution,
                "tip_vertical_displacement_mm": float(
                    summary["tip_vertical_displacement_mm"]),
                "tip_relative_error_percent": float(
                    summary["tip_relative_error_percent"]),
                "minimum_jacobian": float(summary["minimum_jacobian"]),
                "maximum_jacobian": float(summary["maximum_jacobian"]),
                "newton_iterations_recorded": int(
                    summary["newton_iterations_recorded"]),
                "elapsed_seconds": float(summary["elapsed_seconds"]),
            })
    return rows


def plot_convergence(rows: list[dict]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    markers = {"NIRKPM": "o", "NSRKPM": "s", "NSRKPMDEV": "^"}
    for method in METHODS:
        selected = [item for item in rows if item["method"] == method]
        resolution = np.array([item["resolution"] for item in selected])
        tip = np.array([item["tip_vertical_displacement_mm"] for item in selected])
        error = np.array([item["tip_relative_error_percent"] for item in selected])
        axes[0].plot(resolution, tip, marker=markers[method], label=method)
        axes[1].loglog(resolution, error, marker=markers[method], label=method)
    axes[0].axhline(
        REFERENCE, color="black", linestyle="--",
        label=f"reference {REFERENCE:g} mm")
    axes[0].set_xlabel("resolution $n_x=n_y$")
    axes[0].set_ylabel("$u_y(C)$ [mm]")
    axes[1].set_xlabel("resolution $n_x=n_y$")
    axes[1].set_ylabel("relative error [%]")
    for axis in axes:
        axis.set_xticks(RESOLUTIONS)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend()
    figure.suptitle("Updated-Lagrangian Cook membrane: direct boundary constraints")
    figure.savefig(OUTPUT/"Cook-three-method-convergence-direct.png", dpi=240)
    plt.close(figure)


def plot_cloud_comparisons(resolution: int) -> None:
    cases = []
    for method in METHODS:
        folder = case_folder(method, resolution)
        nodes = np.loadtxt(folder/"nodes.txt")
        displacement = np.loadtxt(folder/"disp.txt")
        pressure = np.loadtxt(folder/"pressure.txt")
        current = nodes+displacement
        triangulation = mtri.Triangulation(
            current[:, 0], current[:, 1], triangles(resolution))
        cases.append((method, triangulation, displacement, pressure))

    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, (method, triangulation, displacement, _) in zip(axes, cases):
        magnitude = np.linalg.norm(displacement, axis=1)
        magnitude_levels = np.linspace(
            float(np.min(magnitude)), float(np.max(magnitude)), 31)
        contour = axis.tricontourf(
            triangulation, magnitude,
            levels=magnitude_levels, cmap="viridis")
        axis.set_title(method)
        axis.set_aspect("equal")
        axis.set_axis_off()
        figure.colorbar(
            contour, ax=axis, label="$|u|$ [mm]", shrink=0.82,
            pad=0.02)
    figure.suptitle(f"Cook membrane displacement magnitude: {resolution}x{resolution}")
    figure.savefig(
        OUTPUT/f"Cook-{resolution}x{resolution}-displacement-comparison.png",
        dpi=240)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, (method, triangulation, _, pressure) in zip(axes, cases):
        pressure_levels = np.linspace(
            float(np.min(pressure)), float(np.max(pressure)), 31)
        contour = axis.tricontourf(
            triangulation, pressure, levels=pressure_levels, cmap="coolwarm")
        axis.set_title(method)
        axis.set_aspect("equal")
        axis.set_axis_off()
        figure.colorbar(
            contour, ax=axis, label="p = -tr(sigma)/3 [MPa]", shrink=0.82,
            pad=0.02)
    figure.suptitle(f"Cook membrane Cauchy pressure: {resolution}x{resolution}")
    figure.savefig(
        OUTPUT/f"Cook-{resolution}x{resolution}-pressure-comparison.png",
        dpi=240)
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = collect_rows()
    with (OUTPUT/"Cook-three-method-convergence-direct.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_convergence(rows)
    for resolution in RESOLUTIONS:
        plot_cloud_comparisons(resolution)
    print(OUTPUT)


if __name__ == "__main__":
    main()
