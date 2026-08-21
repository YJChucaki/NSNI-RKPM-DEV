"""Plot relative displacement L2 convergence by interior/boundary region.

The norm uses clipped nodal-cell areas: ``h**2`` for interior nodes,
``h**2/2`` for edge nodes and ``h**2/4`` for corner nodes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = (
    ("NIRKPM", "NIRKPM (no stabilization)", "black"),
    ("NSRKPM", "NSRKPM (full stabilization)", "#2563eb"),
    ("NSRKPMDEV", "NSRKPMDEV (deviatoric-only)", "#dc2626"),
)


def load_region_error(
    root: Path,
    method: str,
    level: int,
    nu: str,
    base_spacing: float,
    region: str,
) -> tuple[float, int]:
    """Return a region-relative L2 error and retained-node count."""
    folder = root/f"{method}-uniform-mesh_{level}-linear_ghost_False_nu{nu}"
    nodes = np.atleast_2d(np.loadtxt(folder/"nodes.txt"))
    displacement = np.atleast_2d(np.loadtxt(folder/"disp.txt"))
    exact = np.atleast_2d(np.loadtxt(folder/"exact.txt"))
    if nodes.shape[0] != displacement.shape[0] or displacement.shape != exact.shape:
        raise ValueError(f"Inconsistent result-array sizes in {folder}")

    spacing = base_spacing/2.0**level
    tolerance = max(1.0e-12, spacing*1.0e-8)
    interior = (
        (nodes[:, 0] > -1.0+tolerance)
        & (nodes[:, 0] < 1.0-tolerance)
        & (nodes[:, 1] > -1.0+tolerance)
        & (nodes[:, 1] < 1.0-tolerance)
    )
    selected = interior if region == "interior" else ~interior
    if not np.any(selected):
        raise ValueError(f"No {region} nodes found in {folder}")

    x_width = np.where(
        np.isclose(np.abs(nodes[:, 0]), 1.0, atol=tolerance),
        spacing/2.0, spacing)
    y_width = np.where(
        np.isclose(np.abs(nodes[:, 1]), 1.0, atol=tolerance),
        spacing/2.0, spacing)
    cell_area = x_width*y_width
    error = displacement[selected]-exact[selected]
    selected_area = cell_area[selected]
    error_norm = np.sqrt(np.sum(np.sum(error*error, axis=1)*selected_area))
    exact_norm = np.sqrt(np.sum(
        np.sum(exact[selected]*exact[selected], axis=1)*selected_area))
    if not np.isfinite(exact_norm) or exact_norm <= 0.0:
        raise ValueError(f"Invalid {region} exact-solution norm in {folder}")
    return float(error_norm/exact_norm), int(np.count_nonzero(selected))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--nu", default="0.3")
    parser.add_argument("--base-spacing", type=float, default=0.2)
    parser.add_argument("--region", choices=("interior", "boundary"),
                        default="interior")
    parser.add_argument("--horizon-factor", type=float, default=1.7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    spacings = args.base_spacing/2.0**np.asarray(args.levels, dtype=float)
    datasets = []
    print(f"Region: {args.region}")
    print("method       level          h       selected nodes     relative L2")
    for method, label, color in METHODS:
        errors = []
        for level, spacing in zip(args.levels, spacings):
            error, node_count = load_region_error(
                args.root.resolve(), method, level, args.nu,
                args.base_spacing, args.region)
            errors.append(error)
            print(
                f"{method:10s}  {level:5d}  {spacing:11.5e}  "
                f"{node_count:14d}  {error:14.7e}")
        errors = np.asarray(errors)
        fitted_order = float(np.polyfit(np.log(spacings), np.log(errors), 1)[0])
        local_orders = np.log(errors[:-1]/errors[1:])/np.log(
            spacings[:-1]/spacings[1:])
        datasets.append((label, color, errors, local_orders, fitted_order))
        print(
            f"{method:10s}  fitted order={fitted_order:.6f}; "
            f"adjacent orders={np.array2string(local_orders, precision=4)}")

    figure, axis = plt.subplots(figsize=(9.0, 6.6))
    order_label_offsets = ((0, -13), (0, 8), (0, -7))
    for dataset_index, (label, color, errors, local_orders, fitted_order) in enumerate(
            datasets):
        axis.loglog(
            spacings, errors, color=color, marker="o", markersize=8,
            linewidth=2.4, markerfacecolor="white", markeredgewidth=2.0,
            label=rf"{label} (fit $p={fitted_order:.3f}$)")
        if args.region == "interior":
            for index, local_order in enumerate(local_orders):
                midpoint_h = np.sqrt(spacings[index]*spacings[index+1])
                midpoint_error = np.sqrt(errors[index]*errors[index+1])
                axis.annotate(
                    rf"$p={local_order:.3f}$",
                    (midpoint_h, midpoint_error),
                    xytext=order_label_offsets[dataset_index],
                    textcoords="offset points", ha="center", fontsize=7.5,
                    color=color,
                    bbox=dict(facecolor="white", alpha=0.72,
                              edgecolor="none", pad=0.15))
    if args.region == "boundary":
        boundary_errors = datasets[0][2]
        boundary_orders = datasets[0][3]
        for index, local_order in enumerate(boundary_orders):
            midpoint_h = np.sqrt(spacings[index]*spacings[index+1])
            midpoint_error = np.sqrt(
                boundary_errors[index]*boundary_errors[index+1])
            axis.annotate(
                rf"$p={local_order:.3f}$",
                (midpoint_h, midpoint_error),
                xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8, color="black",
                bbox=dict(facecolor="white", alpha=0.78,
                          edgecolor="none", pad=0.15))
    reference_anchor = datasets[0][2][-1]
    reference_first = reference_anchor*(spacings/spacings[-1])
    reference_second = reference_anchor*(spacings/spacings[-1])**2
    axis.loglog(
        spacings, reference_first, "--", color="#6b7280", linewidth=1.5,
        label=r"Reference $O(h)$")
    axis.loglog(
        spacings, reference_second, ":", color="#b45309", linewidth=1.8,
        label=r"Reference $O(h^2)$")
    region_label = args.region.capitalize()
    axis.set_title(
        rf"{region_label}-node displacement convergence "
        rf"(direct boundary, no ghost, $\nu={args.nu}$, "
        rf"$\delta={args.horizon_factor:g}h$)")
    axis.set_xlabel(r"Particle spacing $h$")
    axis.set_ylabel(
        rf"{region_label} relative displacement $L_2$ error")
    axis.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.45)
    axis.legend()
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved figure: {args.output.resolve()}")


if __name__ == "__main__":
    main()
