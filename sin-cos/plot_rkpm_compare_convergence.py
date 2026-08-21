"""Plot relative displacement-error curves for NIRKPM, NSRKPM and NSRKPMDEV.

The script reads ``L2_error_disp.txt`` from the result folders of the three RKPM
variants (``NIRKPM-*``, ``NSRKPM-*`` and ``NSRKPMDEV-*``) and draws a combined
log-log convergence plot with least-squares fitted orders and reference slopes.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    ("NIRKPM", "NIRKPM (no stabilization)", "k"),
    ("NSRKPM", "NSRKPM (full stabilization)", "b"),
    ("NSRKPMDEV", "NSRKPMDEV (deviatoric-only)", "r"),
]


def parse_bool(value: str) -> bool:
    """Convert a command-line true/false string to bool."""
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def load_method_errors(
    root: Path,
    prefix: str,
    mesh_type: str,
    basis_order: str,
    ghost_layer: bool,
    base_spacing: float,
    error_file: str,
    nu_suffix: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read refinement levels, grid spacings, and errors for one method."""
    folder_pattern = re.compile(
        rf"^{re.escape(prefix)}-{re.escape(mesh_type)}-mesh_(\d+)-"
        rf"{re.escape(basis_order)}_ghost_{ghost_layer}"
        rf"{re.escape(nu_suffix)}$"
    )
    records: list[tuple[int, float, float]] = []
    for folder in root.glob(f"{prefix}-*-mesh_*-*_ghost_*"):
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
            f"At least two matching {prefix} result folders are required in {root}"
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


def plot_comparison(
    method_data: dict[
        str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    output_path: Path,
) -> None:
    """Create and save the combined log-log convergence plot."""
    fig, ax = plt.subplots(figsize=(9.0, 6.6))
    order_label_offsets = {
        "NIRKPM": (0, -13),
        "NSRKPM": (0, 8),
        "NSRKPMDEV": (0, -7),
    }
    for prefix, label, color in METHODS:
        levels, spacings, errors, local_orders, fitted_order = method_data[prefix]
        ax.loglog(
            spacings,
            errors,
            color=color,
            marker="o",
            markersize=8,
            linewidth=2.4,
            markerfacecolor="white",
            markeredgewidth=2.0,
            label=rf"{label} (fit $p={fitted_order:.3f}$)",
        )
        for level, spacing, error in zip(
                (levels[0], levels[-1]),
                (spacings[0], spacings[-1]),
                (errors[0], errors[-1])):
            ax.annotate(
                rf"$r={level}$",
                (spacing, error),
                xytext=(6, 7),
                textcoords="offset points",
                fontsize=8,
                color=color,
            )
        for index, local_order in enumerate(local_orders):
            midpoint_h = np.sqrt(spacings[index]*spacings[index+1])
            midpoint_error = np.sqrt(errors[index]*errors[index+1])
            ax.annotate(
                rf"$p={local_order:.3f}$",
                (midpoint_h, midpoint_error),
                xytext=order_label_offsets[prefix],
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                color=color,
                bbox=dict(facecolor="white", alpha=0.72,
                          edgecolor="none", pad=0.15),
            )

    _, spacings, errors, _, _ = method_data["NIRKPM"]
    reference_first = errors[-1] * (spacings / spacings[-1])
    reference_second = errors[-1] * (spacings / spacings[-1]) ** 2
    ax.loglog(spacings, reference_first, "--", color="#6b7280", linewidth=1.5,
              label=r"Reference $O(h)$")
    ax.loglog(spacings, reference_second, ":", color="#b45309", linewidth=1.8,
              label=r"Reference $O(h^2)$")

    ax.set_title("RKPM convergence: NIRKPM vs NSRKPM vs NSRKPMDEV")
    ax.set_xlabel(r"Particle spacing $h$")
    ax.set_ylabel(r"Relative displacement $L_2$ error")
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot NIRKPM / NSRKPM / NSRKPMDEV convergence comparison."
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
    parser.add_argument("--nu", default=None,
                        help="Optional Poisson-ratio suffix of the result "
                             "folders, e.g. 0.4999 (default: no suffix).")
    parser.add_argument("--output", type=Path,
                        default=Path("NIRKPM_NSRKPM_NSRKPMDEV_convergence.png"),
                        help="Output image path.")
    parser.add_argument("--root", type=Path, default=None,
                        help="Directory containing result folders (default: script directory).")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    script_directory = Path(__file__).resolve().parent
    result_root = (script_directory if args.root is None
                   else args.root.expanduser().resolve())
    png_directory = script_directory / "png"
    png_directory.mkdir(parents=True, exist_ok=True)
    output_path = args.output
    if not output_path.is_absolute():
        output_path = png_directory / output_path

    method_data = {}
    print("method       level          h             error       adjacent order")
    for prefix, _, _ in METHODS:
        nu_suffix = "" if args.nu is None else "_nu"+str(args.nu)
        levels, spacings, errors = load_method_errors(
            root=result_root,
            prefix=prefix,
            mesh_type=args.mesh_type,
            basis_order=args.basis_order,
            ghost_layer=args.ghost_layer,
            base_spacing=args.base_spacing,
            error_file=args.error_file,
            nu_suffix=nu_suffix,
        )
        local_orders, fitted_order = calculate_orders(spacings, errors)
        method_data[prefix] = (
            levels, spacings, errors, local_orders, fitted_order)
        for index, (level, spacing, error) in enumerate(zip(levels, spacings, errors)):
            order = "-" if index == 0 else f"{local_orders[index - 1]:.3f}"
            print(f"{prefix:10s}  {level:5d}  {spacing:11.5e}  {error:14.7e}  {order:>10}")
        print(f"{prefix:10s}  fitted order: {fitted_order:.6f}")

    plot_comparison(method_data, output_path)
    print(f"Saved figure: {output_path}")


if __name__ == "__main__":
    main()
