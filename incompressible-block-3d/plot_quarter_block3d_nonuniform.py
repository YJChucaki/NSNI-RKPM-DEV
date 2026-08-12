"""Plot nonuniform-mesh quarter 3-D block results.

Reads the uniform results under ``results3d/incompressible-block`` and the
nonuniform results under ``results3d/incompressible-block-nonuniform`` and
writes:

* ``quarter_block_point_A_compression_nonuniform_convergence.png``: A-point
  compression and its relative error (uniform dashed, nonuniform solid);
* ``quarter_block3d_nonuniform_midplane_slices_level3.png``: u_z, |u| and
  pressure contours on the y=0.5 mid-plane at the finest level;
* ``quarter_block3d_nonuniform_nodes_levels.png``: node distributions at the
  four refinement levels (x-y projection).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
UNIFORM_ROOT = ROOT/"results3d"/"incompressible-block"
NONUNIFORM_ROOT = ROOT/"results3d"/"incompressible-block-nonuniform"
IMAGE_DIR = ROOT/"png"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
LEVELS = (0, 1, 2, 3)
REFERENCE = 0.2165
STYLES = {"NIRKPM": "black", "NSRKPM": "tab:blue",
          "NSRKPMDEV": "tab:red"}
MARKERS = {"NIRKPM": "o", "NSRKPM": "s", "NSRKPMDEV": "^"}
LABELS = {"NIRKPM": "NIRKPM (no stabilization)",
          "NSRKPM": "NSRKPM (full stabilization)",
          "NSRKPMDEV": "NSRKPMDEV (deviatoric-only)"}


def load_diagnostics(folder: Path):
    values = {}
    for line in (folder/"diagnostics.txt").read_text(
            encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = float(value.strip())
    return values


def compression_series(root: Path, method: str) -> np.ndarray:
    values = []
    for level in LEVELS:
        folder = root/(
            f"{method}3D-incompressible-block-level_{level}-nu0.4999"
            + ("-nonuniform" if root is NONUNIFORM_ROOT else ""))
        values.append(load_diagnostics(folder)["compression_at_a"])
    return np.asarray(values)


def plot_convergence() -> Path:
    cells = np.asarray([2, 4, 8, 16])
    h = 0.5/cells
    figure, axes = plt.subplots(1, 2, figsize=(13.0, 5.6),
                                constrained_layout=True)
    for method in METHODS:
        uniform = compression_series(UNIFORM_ROOT, method)
        nonuniform = compression_series(NONUNIFORM_ROOT, method)
        color = STYLES[method]
        marker = MARKERS[method]
        axes[0].plot(cells, uniform, "--", color=color, marker=marker,
                     ms=6, lw=1.6, mfc="white", mew=1.5, alpha=0.7)
        axes[0].plot(cells, nonuniform, "-", color=color, marker=marker,
                     ms=8, lw=2.2, mfc="white", mew=1.8,
                     label=LABELS[method])
        e_uniform = np.abs(uniform-REFERENCE)/REFERENCE
        e_nonuniform = np.abs(nonuniform-REFERENCE)/REFERENCE
        fit = np.polyfit(np.log(h), np.log(e_nonuniform), 1)[0]
        axes[1].loglog(h, e_uniform, "--", color=color, marker=marker,
                       ms=5, lw=1.5, mfc="white", mew=1.3, alpha=0.6)
        axes[1].loglog(h, e_nonuniform, "-", color=color, marker=marker,
                       ms=8, lw=2.2, mfc="white", mew=1.8,
                       label=rf"{LABELS[method]} (nonuniform, $p={fit:.2f}$)")
    axes[0].axhline(REFERENCE, color="#555555", lw=1.4, ls="--",
                    label="Reference 0.2165")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(cells, labels=[r"$2^3$", r"$4^3$", r"$8^3$", r"$16^3$"])
    axes[0].set_xlabel("Mesh (cells per direction)")
    axes[0].set_ylabel(r"Compression $-u_z(A)$")
    axes[0].set_title("Quarter 3-D block: compression at point A")
    axes[0].grid(True, which="major", lw=0.6, alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    axes[1].loglog(h, 0.02*(h/0.5)**1, "--", color="0.6", lw=1.2,
                   label=r"Reference $O(h)$")
    axes[1].loglog(h, 0.02*(h/0.5)**2, ":", color="#b45309", lw=1.5,
                   label=r"Reference $O(h^2)$")
    axes[1].set_xlabel(r"Spacing $h$")
    axes[1].set_ylabel(r"Relative error $|u_z(A)-0.2165|/0.2165$")
    axes[1].set_title("A-point compression error (solid: nonuniform)")
    axes[1].grid(True, which="both", ls="--", lw=0.4, alpha=0.4)
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    output = IMAGE_DIR/"quarter_block_point_A_compression_nonuniform_convergence.png"
    figure.savefig(output, dpi=300)
    plt.close(figure)
    return output


def load_case(method: str, level: int):
    folder = NONUNIFORM_ROOT/(
        f"{method}3D-incompressible-block-level_{level}-nu0.4999-nonuniform")
    nodes = np.loadtxt(folder/"nodes.txt")
    disp = np.loadtxt(folder/"disp.txt")
    pressure = np.loadtxt(folder/"pressure.txt")
    return nodes, disp, pressure


def slice_near_plane(nodes, values, axis, target, tolerance):
    mask = np.abs(nodes[:, axis]-target) <= tolerance
    coords = [nodes[mask, 0], nodes[mask, 1], nodes[mask, 2]]
    return coords, values[mask], mask


def plot_midplane_slices(level: int) -> Path:
    h = 0.5/2.0**level
    tolerance = 0.5*h
    fields = (("uz", r"$u_z$", 2), ("mag", r"$|u|$", None),
              ("pressure", "pressure", None))
    data = {}
    for method in METHODS:
        nodes, disp, pressure = load_case(method, level)
        coords, uz, _ = slice_near_plane(nodes, disp[:, 2], 1, 0.5, tolerance)
        _, mag, _ = slice_near_plane(nodes, np.linalg.norm(disp, axis=1),
                                     1, 0.5, tolerance)
        _, pr, _ = slice_near_plane(nodes, pressure, 1, 0.5, tolerance)
        data[method] = (coords, uz, mag, pr)
    figure, axes = plt.subplots(
        len(fields), len(METHODS), figsize=(13.5, 10.5),
        constrained_layout=True)
    for row, (key, label, component) in enumerate(fields):
        all_values = []
        for method in METHODS:
            coords, uz, mag, pr = data[method]
            values = uz if key == "uz" else (mag if key == "mag" else pr)
            all_values.append(values)
        vmin = min(float(v.min()) for v in all_values)
        vmax = max(float(v.max()) for v in all_values)
        for col, method in enumerate(METHODS):
            coords, uz, mag, pr = data[method]
            values = uz if key == "uz" else (mag if key == "mag" else pr)
            axis = axes[row, col]
            contour = axis.tricontourf(
                coords[0], coords[2], values,
                levels=np.linspace(vmin, vmax, 41), cmap="viridis",
                extend="both")
            figure.colorbar(contour, ax=axis, fraction=0.046, pad=0.02)
            if row == 0:
                axis.set_title(method, fontsize=12, color=STYLES[method])
            if col == 0:
                axis.set_ylabel(f"{label}\nz", fontsize=10)
            axis.set_xlabel("x", fontsize=10)
            axis.set_aspect("equal")
    figure.suptitle(
        f"Quarter 3-D block (nonuniform mesh), level {level}: "
        "mid-plane y=0.5", fontsize=14)
    output = IMAGE_DIR/f"quarter_block3d_nonuniform_midplane_slices_level{level}.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def plot_nodes() -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(9.0, 9.0),
                                constrained_layout=True)
    marker_sizes = {0: 40.0, 1: 16.0, 2: 5.0, 3: 2.0}
    for index, level in enumerate(LEVELS):
        nodes, _, _ = load_case("NIRKPM", level)
        axis = axes.flat[index]
        axis.scatter(nodes[:, 0], nodes[:, 1], s=marker_sizes[level],
                     color="black", linewidths=0)
        axis.set_aspect("equal")
        axis.axis("off")
        axis.set_title(f"level {level}: h={0.5/2.0**level:g}, "
                       f"{nodes.shape[0]} nodes", fontsize=10)
    figure.suptitle("Quarter 3-D block: nonuniform node distribution "
                    "(x-y projection)", fontsize=12)
    output = IMAGE_DIR/"quarter_block3d_nonuniform_nodes_levels.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=3,
                        help="Finest level for the mid-plane slices "
                             "(default: 3).")
    arguments = parser.parse_args()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    print("Wrote", plot_convergence())
    print("Wrote", plot_midplane_slices(arguments.level))
    print("Wrote", plot_nodes())


if __name__ == "__main__":
    main()
