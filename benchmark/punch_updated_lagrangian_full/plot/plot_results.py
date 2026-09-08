"""Plot deformed fields and pressure-compression curves from saved results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CASE_ROOT = Path(__file__).resolve().parents[1]


def exterior_mask(X: np.ndarray) -> np.ndarray:
    """Select points on the six faces of the reference box."""
    x_min = np.min(X, axis=0)
    x_max = np.max(X, axis=0)
    tol = 1.0e-10*max(float(np.max(x_max-x_min)), 1.0)
    return np.any(
        (np.abs(X-x_min) <= tol) | (np.abs(X-x_max) <= tol), axis=1)


def equal_axes(ax, x: np.ndarray) -> None:
    """Use one scale for all three spatial axes."""
    x_min = np.min(x, axis=0)
    x_max = np.max(x, axis=0)
    c = 0.5*(x_min+x_max)
    r = 0.55*float(np.max(x_max-x_min))
    ax.set_xlim(c[0]-r, c[0]+r)
    ax.set_ylim(c[1]-r, c[1]+r)
    ax.set_zlim(c[2]-r, c[2]+r)


def plot_case(folder: Path, output: Path) -> Path:
    """Plot ``u_z`` and ``p=-tr(sigma)/3`` on the deformed configuration."""
    with np.load(folder/"fields.npz") as data:
        X = data["nodes"]
        x_ip = data["integration_points"]
        u = data["displacement"]
        u_ip = data["integration_displacement"]
        p = data["integration_pressure"]
    mask = exterior_mask(X)
    mask_ip = exterior_mask(x_ip)
    fig = plt.figure(figsize=(13, 5.5), constrained_layout=True)
    for col, (x, q, title, cmap) in enumerate((
            (X[mask]+u[mask], u[mask, 2], r"$u_z$ (mm)", "coolwarm"),
            (x_ip[mask_ip]+u_ip[mask_ip], p[mask_ip],
             r"$p=-\mathrm{tr}(\sigma)/3$ (MPa)", "viridis")), start=1):
        ax = fig.add_subplot(1, 2, col, projection="3d")
        art = ax.scatter(x[:, 0], x[:, 1], x[:, 2], c=q, cmap=cmap, s=24)
        equal_axes(ax, x)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        ax.set_title(title)
        fig.colorbar(art, ax=ax, shrink=0.72)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def load_summaries(root: Path) -> list[dict]:
    rows = []
    for path in root.glob("*/summary.json"):
        with path.open(encoding="utf-8") as stream:
            rows.append(json.load(stream))
    return sorted(rows, key=lambda row: (
        row["method"], row["full_level"], row["pressure_mpa"]))


def plot_load_curves(root: Path, output: Path) -> Path:
    """Plot top-center compression against applied pressure."""
    rows = load_summaries(root)
    if not rows:
        raise ValueError(f"no summary.json files found below {root}")
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    keys = sorted({(row["method"], row["full_level"]) for row in rows})
    for method, level in keys:
        group = [row for row in rows
                 if row["method"] == method and row["full_level"] == level]
        ax.plot(
            [row["pressure_mpa"] for row in group],
            [row["compression_percent"] for row in group],
            marker="o", label=f"{method}, level={level}")
    ax.set_xlabel("Pressure (MPa)")
    ax.set_ylabel("Top-center compression (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=CASE_ROOT/"result")
    parser.add_argument("--case", type=Path)
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT/"plot")
    args = parser.parse_args()
    if args.case is not None:
        print(plot_case(args.case, args.output_dir/f"{args.case.name}.png"))
    print(plot_load_curves(
        args.result_root, args.output_dir/"load_compression.png"))


if __name__ == "__main__":
    main()
