"""Plot quadratic/cubic square-support convergence for all three methods."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_complete_polynomial_l2_h1_convergence import (
    load_datasets,
    plot_panel,
    print_orders,
)


SCRIPT_DIR = Path(__file__).resolve().parent


def default_root(degree: int) -> Path:
    name = "quadratic" if degree == 2 else "cubic"
    return SCRIPT_DIR / (
        f"results_{name}_tensor_direct_noghost_uniform_nu0.3_hf1.75")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quadratic-root", type=Path, default=default_root(2))
    parser.add_argument("--cubic-root", type=Path, default=default_root(3))
    parser.add_argument("--base-spacing", type=float, default=0.2)
    parser.add_argument("--nu", default="0.3")
    parser.add_argument("--output", type=Path, default=(
        SCRIPT_DIR / "png" /
        "tensor_product_quadratic_cubic_l2_h1_convergence.png"))
    args = parser.parse_args()
    roots = {2: args.quadratic_root.resolve(), 3: args.cubic_root.resolve()}
    datasets = {}
    for degree in (2, 3):
        l2 = load_datasets(
            roots[degree], "L2_error_disp.txt", False, args.nu,
            args.base_spacing)
        h1 = load_datasets(
            roots[degree], "H1_error_disp.txt", False, args.nu,
            args.base_spacing)
        datasets[degree] = (l2, h1)
        print_orders(f"Degree-{degree} L2", l2)
        print_orders(f"Degree-{degree} gradient-only H1", h1)

    figure, axes = plt.subplots(2, 2, figsize=(15.5, 12.0))
    for row, degree in enumerate((2, 3)):
        degree_label = "Quadratic" if degree == 2 else "Cubic"
        plot_panel(
            axes[row, 0], datasets[degree][0],
            rf"({chr(97+2*row)}) {degree_label}: relative $L_2$ error",
            r"Relative displacement $L_2$ error")
        plot_panel(
            axes[row, 1], datasets[degree][1],
            rf"({chr(98+2*row)}) {degree_label}: relative gradient-only $H^1$",
            r"Relative displacement-gradient error")
    figure.suptitle(
        "Tensor-product cubic B-spline (square support, a/h=1.75)",
        fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"\nSaved figure: {output}")


if __name__ == "__main__":
    main()
