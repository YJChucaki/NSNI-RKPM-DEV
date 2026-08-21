"""Plot relative L2 and gradient-only H1 convergence side by side."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_complete_polynomial_convergence import (
    METHODS,
    convergence_orders,
    load_errors,
    parse_bool,
)


def load_datasets(root: Path, error_file: str, ghost_layer: bool,
                  nu: str, base_spacing: float):
    """Load errors and calculate local/global orders for all methods."""
    datasets = {}
    for method, _, _ in METHODS:
        levels, spacings, errors = load_errors(
            root, method, ghost_layer, nu, base_spacing, error_file)
        local_orders, fitted_order = convergence_orders(spacings, errors)
        datasets[method] = (
            levels, spacings, errors, local_orders, fitted_order)
    return datasets


def plot_panel(axes, datasets, title: str, ylabel: str):
    """Draw one convergence panel including segment and fitted orders."""
    label_offsets = {
        "NIRKPM": (0, 8),
        "NSRKPM": (0, 8),
        "NSRKPMDEV": (0, -13),
    }
    endpoint_offsets = {
        "NIRKPM": (5, 9),
        "NSRKPM": (5, 7),
        "NSRKPMDEV": (5, -14),
    }
    for method, label, color in METHODS:
        levels, spacings, errors, local_orders, fitted_order = datasets[method]
        axes.loglog(
            spacings, errors, color=color, marker="o", markersize=6.8,
            linewidth=2.1, markerfacecolor="white", markeredgewidth=1.8,
            label=rf"{label} (fit $p={fitted_order:.3f}$)")
        for level, spacing, error in (
                (levels[0], spacings[0], errors[0]),
                (levels[-1], spacings[-1], errors[-1])):
            axes.annotate(
                rf"$r={level}$", (spacing, error),
                xytext=endpoint_offsets[method], textcoords="offset points",
                fontsize=7.2, color=color)
        for index, local_order in enumerate(local_orders):
            midpoint = (
                np.sqrt(spacings[index]*spacings[index+1]),
                np.sqrt(errors[index]*errors[index+1]))
            axes.annotate(
                rf"$p={local_order:.3f}$", midpoint,
                xytext=label_offsets[method], textcoords="offset points",
                ha="center", fontsize=6.8, color=color,
                bbox=dict(facecolor="white", alpha=0.74,
                          edgecolor="none", pad=0.12))

    _, spacings, errors, _, _ = datasets["NIRKPM"]
    axes.loglog(
        spacings, errors[-1]*(spacings/spacings[-1]),
        "--", color="#6b7280", linewidth=1.4, label=r"Reference $O(h)$")
    axes.loglog(
        spacings, errors[-1]*(spacings/spacings[-1])**2,
        ":", color="#b45309", linewidth=1.7, label=r"Reference $O(h^2)$")
    axes.set_title(title)
    axes.set_xlabel(r"Particle spacing $h$")
    axes.set_ylabel(ylabel)
    axes.grid(True, which="both", linestyle="--", linewidth=0.55, alpha=0.45)
    axes.legend(fontsize=7.2, loc="upper left")


def print_orders(norm_name: str, datasets) -> None:
    print(f"\n{norm_name} relative error")
    print("method       fitted order      adjacent orders")
    for method, _, _ in METHODS:
        _, _, _, local_orders, fitted_order = datasets[method]
        local_text = " ".join(f"{order:.3f}" for order in local_orders)
        print(f"{method:10s} {fitted_order:12.6f}      {local_text}")


def main() -> None:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Plot L2 and gradient-only H1 convergence side by side.")
    parser.add_argument("--root", type=Path, default=script_directory /
                        "results_cubic_direct_noghost_uniform_nu0.3_hf1.75")
    parser.add_argument("--base-spacing", type=float, default=0.2)
    parser.add_argument("--nu", default="0.3")
    parser.add_argument("--ghost-layer", type=parse_bool, default=False)
    parser.add_argument("--output", type=Path, default=script_directory / "png" /
                        "complete_cubic_hf1.75_l2_h1_convergence_side_by_side.png")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    l2_datasets = load_datasets(
        root, "L2_error_disp.txt", args.ghost_layer, args.nu,
        args.base_spacing)
    h1_datasets = load_datasets(
        root, "H1_error_disp.txt", args.ghost_layer, args.nu,
        args.base_spacing)
    print_orders("L2", l2_datasets)
    print_orders("Gradient-only H1", h1_datasets)

    figure, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))
    plot_panel(
        axes[0], l2_datasets, r"(a) Relative $L_2$ error",
        r"Relative displacement $L_2$ error")
    plot_panel(
        axes[1], h1_datasets, r"(b) Relative gradient-only $H^1$ seminorm",
        r"Relative displacement-gradient error")
    figure.tight_layout()
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"\nSaved figure: {output}")


if __name__ == "__main__":
    main()
