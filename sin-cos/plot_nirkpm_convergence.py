"""Plot the displacement-error convergence curve for NIRKPM.

The script mirrors ``plot_nsrkpmdev_convergence.py`` and reads error values
produced by the NIRKPM solver from folders such as
``NIRKPM-uniform-mesh_0-linear_ghost_True``.  It reports both adjacent mesh
convergence orders and a least-squares fitted global order.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_bool(value: str) -> bool:
    """Convert a command-line true/false string to bool."""
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def load_errors(
    root: Path,
    mesh_type: str,
    basis_order: str,
    ghost_layer: bool,
    base_spacing: float,
    error_file: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read refinement levels, grid spacings, and errors from result folders."""
    folder_pattern = re.compile(
        rf"^NIRKPM-{re.escape(mesh_type)}-mesh_(\d+)-"
        rf"{re.escape(basis_order)}_ghost_{ghost_layer}$"
    )
    records: list[tuple[int, float, float]] = []

    for folder in root.glob("NIRKPM-*-mesh_*-*_ghost_*"):
        if not folder.is_dir():
            continue
        match = folder_pattern.match(folder.name)
        if match is None:
            continue
        level = int(match.group(1))
        error_path = folder / error_file
        if not error_path.is_file():
            raise FileNotFoundError(f"Missing error file: {error_path}")
        error = float(np.loadtxt(error_path))
        if not np.isfinite(error) or error <= 0.0:
            raise ValueError(f"Error must be positive and finite: {error_path}")
        spacing = base_spacing / 2.0**level
        records.append((level, spacing, error))

    if len(records) < 2:
        raise FileNotFoundError(
            "At least two matching NIRKPM result folders are required in "
            f"{root}"
        )

    records.sort(key=lambda item: item[0])
    levels, spacings, errors = map(np.asarray, zip(*records))
    return levels.astype(int), spacings.astype(float), errors.astype(float)


def calculate_orders(spacings: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, float]:
    """Return adjacent-mesh orders and the log-log least-squares order."""
    local_orders = np.log(errors[:-1] / errors[1:]) / np.log(
        spacings[:-1] / spacings[1:]
    )
    fitted_order, _ = np.polyfit(np.log(spacings), np.log(errors), 1)
    return local_orders, float(fitted_order)


def plot_convergence(
    levels: np.ndarray,
    spacings: np.ndarray,
    errors: np.ndarray,
    local_orders: np.ndarray,
    fitted_order: float,
    output_path: Path,
) -> None:
    """Create and save the log-log convergence plot."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.loglog(
        spacings,
        errors,
        color="#1769aa",
        marker="o",
        markersize=8,
        linewidth=2.4,
        markerfacecolor="white",
        markeredgewidth=2.0,
        label=rf"NIRKPM (fit $p={fitted_order:.3f}$)",
    )

    reference_first = errors[-1] * (spacings / spacings[-1])
    reference_second = errors[-1] * (spacings / spacings[-1]) ** 2
    ax.loglog(spacings, reference_first, "--", color="#6b7280", linewidth=1.5,
              label=r"Reference $O(h)$")
    ax.loglog(spacings, reference_second, ":", color="#b45309", linewidth=1.8,
              label=r"Reference $O(h^2)$")

    for level, spacing, error in zip(levels, spacings, errors):
        ax.annotate(
            rf"$r={level}$" + "\n" + rf"${error:.3e}$",
            (spacing, error),
            xytext=(7, 8),
            textcoords="offset points",
            fontsize=9,
        )

    order_text = "Adjacent orders: " + ", ".join(f"{value:.3f}" for value in local_orders)
    ax.text(
        0.97,
        0.04,
        order_text,
        transform=ax.transAxes,
        horizontalalignment="right",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85,
              "edgecolor": "#c7c7c7"},
    )

    ax.set_title("NIRKPM displacement convergence (no stabilization)")
    ax.set_xlabel(r"Particle spacing $h$")
    ax.set_ylabel(r"Relative displacement $L_2$ error")
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot the NIRKPM displacement-error convergence curve."
    )
    parser.add_argument("--base-spacing", type=float, default=0.2,
                        help="Spacing at refinement level 0 (default: 0.2).")
    parser.add_argument("--mesh-type", default="uniform",
                        help="Mesh name used in result folders (default: uniform).")
    parser.add_argument("--basis-order", default="linear",
                        help="Basis name used in result folders (default: linear).")
    parser.add_argument("--ghost-layer", type=parse_bool, default=True,
                        help="Ghost-layer setting used in folder names (default: true).")
    parser.add_argument("--error-file", default="L2_error_disp.txt",
                        help="Error filename inside each result folder.")
    parser.add_argument("--output", type=Path,
                        default=Path("NIRKPM_convergence.png"),
                        help="Output image path (default: NIRKPM_convergence.png).")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    script_directory = Path(__file__).resolve().parent
    png_directory = script_directory / "png"
    png_directory.mkdir(parents=True, exist_ok=True)
    output_path = args.output
    if not output_path.is_absolute():
        output_path = png_directory / output_path

    levels, spacings, errors = load_errors(
        root=script_directory,
        mesh_type=args.mesh_type,
        basis_order=args.basis_order,
        ghost_layer=args.ghost_layer,
        base_spacing=args.base_spacing,
        error_file=args.error_file,
    )
    local_orders, fitted_order = calculate_orders(spacings, errors)
    plot_convergence(
        levels, spacings, errors, local_orders, fitted_order, output_path
    )

    print("NIRKPM convergence data")
    print("level          h             error       adjacent order")
    for index, (level, spacing, error) in enumerate(zip(levels, spacings, errors)):
        order = "-" if index == 0 else f"{local_orders[index - 1]:.6f}"
        print(f"{level:5d}  {spacing:11.5e}  {error:14.7e}  {order:>14}")
    print(f"Fitted convergence order: {fitted_order:.6f}")
    print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
