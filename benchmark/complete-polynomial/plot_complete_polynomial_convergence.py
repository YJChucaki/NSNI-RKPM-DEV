"""Plot relative L2 or H1 convergence for the complete-cubic RKPM example."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = (
    ("NIRKPM", "NIRKPM (no stabilization)", "k"),
    ("NSRKPM", "NSRKPM (full stabilization)", "b"),
    ("NSRKPMDEV", "NSRKPMDEV (deviatoric-only)", "r"),
)


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def load_errors(root: Path, method: str, ghost_layer: bool, nu: str,
                base_spacing: float, error_file: str):
    pattern = re.compile(
        rf"^{method}-uniform-mesh_(\d+)-linear_ghost_{ghost_layer}_nu{nu}$")
    records = []
    for folder in root.glob(f"{method}-uniform-mesh_*-linear_ghost_*"):
        match = pattern.match(folder.name) if folder.is_dir() else None
        if match is None:
            continue
        level = int(match.group(1))
        error_path = folder / error_file
        if not error_path.is_file():
            raise FileNotFoundError(f"Missing error file: {error_path}")
        error = float(np.loadtxt(error_path))
        if not np.isfinite(error) or error <= 0.0:
            raise ValueError(f"Invalid relative error in {error_path}")
        records.append((level, base_spacing/2.0**level, error))
    if len(records) < 2:
        raise FileNotFoundError(
            f"At least two {method} refinement levels are required in {root}")
    records.sort()
    levels, spacings, errors = map(np.asarray, zip(*records))
    return levels.astype(int), spacings.astype(float), errors.astype(float)


def convergence_orders(spacings: np.ndarray, errors: np.ndarray):
    local = np.log(errors[:-1]/errors[1:]) / np.log(
        spacings[:-1]/spacings[1:])
    fitted = np.polyfit(np.log(spacings), np.log(errors), 1)[0]
    return local, float(fitted)


def main() -> None:
    script_directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=script_directory /
                        "results_cubic_direct_noghost_uniform_nu0.3_hf1.75")
    parser.add_argument("--base-spacing", type=float, default=0.2)
    parser.add_argument("--nu", default="0.3")
    parser.add_argument("--ghost-layer", type=parse_bool, default=False)
    parser.add_argument("--norm", choices=("L2", "H1"), default="L2")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    error_file = "L2_error_disp.txt" if args.norm == "L2" else "H1_error_disp.txt"
    default_filename = ("complete_cubic_hf1.75_relative_convergence.png"
                        if args.norm == "L2"
                        else "complete_cubic_hf1.75_relative_h1_convergence.png")
    output = ((script_directory / "png" / default_filename)
              if args.output is None else args.output.expanduser().resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    datasets = {}
    print(f"method       level          h       relative {args.norm:2s}    "
          "adjacent order")
    for method, _, _ in METHODS:
        levels, spacings, errors = load_errors(
            root, method, args.ghost_layer, args.nu, args.base_spacing,
            error_file)
        local_orders, fitted_order = convergence_orders(spacings, errors)
        datasets[method] = (
            levels, spacings, errors, local_orders, fitted_order)
        for index, (level, spacing, error) in enumerate(
                zip(levels, spacings, errors)):
            adjacent = "-" if index == 0 else f"{local_orders[index-1]:.3f}"
            print(f"{method:10s} {level:5d} {spacing:11.5e} "
                  f"{error:14.7e} {adjacent:>10s}")
        print(f"{method:10s} fitted order: {fitted_order:.6f}")

    figure, axes = plt.subplots(figsize=(9.0, 6.6))
    label_offsets = {
        "NIRKPM": (0, 8),
        "NSRKPM": (0, 8),
        "NSRKPMDEV": (0, -13),
    }
    endpoint_offsets = {
        "NIRKPM": (6, 10),
        "NSRKPM": (6, 7),
        "NSRKPMDEV": (6, -15),
    }
    for method, label, color in METHODS:
        levels, spacings, errors, local_orders, fitted_order = datasets[method]
        axes.loglog(
            spacings, errors, color=color, marker="o", markersize=8,
            linewidth=2.4, markerfacecolor="white", markeredgewidth=2.0,
            label=rf"{label} (fit $p={fitted_order:.3f}$)")
        for level, spacing, error in (
                (levels[0], spacings[0], errors[0]),
                (levels[-1], spacings[-1], errors[-1])):
            axes.annotate(rf"$r={level}$", (spacing, error),
                          xytext=endpoint_offsets[method],
                          textcoords="offset points", fontsize=8, color=color)
        for index, local_order in enumerate(local_orders):
            midpoint = (np.sqrt(spacings[index]*spacings[index+1]),
                        np.sqrt(errors[index]*errors[index+1]))
            axes.annotate(
                rf"$p={local_order:.3f}$", midpoint,
                xytext=label_offsets[method], textcoords="offset points",
                ha="center", fontsize=7.5, color=color,
                bbox=dict(facecolor="white", alpha=0.72,
                          edgecolor="none", pad=0.15))

    _, spacings, errors, _, _ = datasets["NIRKPM"]
    reference_first = errors[-1]*(spacings/spacings[-1])
    reference_second = errors[-1]*(spacings/spacings[-1])**2
    axes.loglog(spacings, reference_first, "--", color="#6b7280",
                linewidth=1.5, label=r"Reference $O(h)$")
    axes.loglog(spacings, reference_second, ":", color="#b45309",
                linewidth=1.8, label=r"Reference $O(h^2)$")
    norm_title = (r"$L_2$" if args.norm == "L2"
                  else r"gradient-only $H^1$ seminorm")
    axes.set_title(
        f"Complete-cubic manufactured-solution {norm_title} convergence")
    axes.set_xlabel(r"Particle spacing $h$")
    if args.norm == "L2":
        axes.set_ylabel(r"Relative displacement $L_2$ error")
    else:
        axes.set_ylabel(r"Relative displacement-gradient error")
    axes.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.45)
    axes.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved figure: {output}")


if __name__ == "__main__":
    main()
