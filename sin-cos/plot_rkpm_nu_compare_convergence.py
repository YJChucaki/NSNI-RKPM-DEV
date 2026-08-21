"""Convergence comparison across Poisson ratios for the three RKPM solvers.

Reads ``L2_error_disp.txt`` from the result folders of ``NIRKPM``, ``NSRKPM``
and ``NSRKPMDEV`` for several Poisson ratios and draws a combined log-log
convergence plot in which

* colors/markers distinguish the method, and
* line styles distinguish the Poisson ratio,

with two separate legends (method and ``nu``) so that compressible and
incompressible curves are easy to tell apart.

``nu = 0.3`` folders are the legacy unsuffixed ones; any other ``nu`` is looked
up with a ``_nu<value>`` suffix.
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
    ("NIRKPM", "k", "o"),
    ("NSRKPM", "b", "s"),
    ("NSRKPMDEV", "r", "^"),
]
LINE_STYLES = ["-", "--", ":", "-."]


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def load_errors(
    root: Path,
    prefix: str,
    mesh_type: str,
    basis_order: str,
    ghost_layer: bool,
    base_spacing: float,
    nu: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Load (levels, spacings, errors) for one method and one Poisson ratio."""
    suffix = "" if nu is None else "_nu"+str(nu)
    folder_pattern = re.compile(
        rf"^{re.escape(prefix)}-{re.escape(mesh_type)}-mesh_(\d+)-"
        rf"{re.escape(basis_order)}_ghost_{ghost_layer}"
        rf"{re.escape(suffix)}$")
    records: list[tuple[int, float, float]] = []
    for folder in root.glob(f"{prefix}-{mesh_type}-mesh_*-*_ghost_*"):
        if not folder.is_dir():
            continue
        match = folder_pattern.match(folder.name)
        if match is None:
            continue
        error_path = folder / "L2_error_disp.txt"
        if not error_path.is_file():
            continue
        level = int(match.group(1))
        records.append(
            (level, base_spacing/2.0**level, float(np.loadtxt(error_path))))
    if len(records) < 2:
        if suffix:  # fall back to the legacy unsuffixed folders (nu=0.3)
            return load_errors(
                root, prefix, mesh_type, basis_order, ghost_layer,
                base_spacing, None)
        return None
    records.sort(key=lambda item: item[0])
    levels, spacings, errors = map(np.asarray, zip(*records))
    return levels.astype(int), spacings.astype(float), errors.astype(float)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare convergence of the three RKPM solvers across "
                    "Poisson ratios.")
    parser.add_argument("--mesh-type", default="uniform",
                        help="Mesh name used in result folders (default: uniform).")
    parser.add_argument("--basis-order", default="linear",
                        help="Basis name used in result folders (default: linear).")
    parser.add_argument("--ghost-layer", type=parse_bool, default=True,
                        help="Ghost-layer setting used in folder names (default: true).")
    parser.add_argument("--base-spacing", type=float, default=0.2,
                        help="Spacing at refinement level 0 (default: 0.2).")
    parser.add_argument("--nus", type=float, nargs="+",
                        default=[0.3, 0.4999, 0.49999999],
                        help="Poisson ratios to compare (default: 0.3 0.4999 0.49999999).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output image path.")
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    script_directory = Path(__file__).resolve().parent
    png_directory = script_directory / "png"
    png_directory.mkdir(parents=True, exist_ok=True)
    output_path = args.output
    if output_path is None:
        output_path = png_directory / (
            f"nu_compare_{args.mesh_type}_convergence.png")
    if not output_path.is_absolute():
        output_path = png_directory / output_path

    fig, ax = plt.subplots(figsize=(9.2, 6.8))
    method_handles: list = []
    nu_handles: list = []
    order_texts: list[str] = []

    for index, nu in enumerate(args.nus):
        line_style = LINE_STYLES[index % len(LINE_STYLES)]
        nu_label = r"$\nu=0.3$" if nu == 0.3 else rf"$\nu={nu}$"
        handle, = ax.plot([], [], line_style, color="0.35", linewidth=2.2,
                          label=nu_label)
        nu_handles.append(handle)

    for method, color, marker in METHODS:
        handle, = ax.plot([], [], color=color, marker=marker,
                          markerfacecolor="white", markeredgewidth=1.8,
                          linewidth=2.0, label=method)
        method_handles.append(handle)
        orders = []
        for nu_index, nu in enumerate(args.nus):
            line_style = LINE_STYLES[nu_index % len(LINE_STYLES)]
            data = load_errors(
                root=script_directory,
                prefix=method,
                mesh_type=args.mesh_type,
                basis_order=args.basis_order,
                ghost_layer=args.ghost_layer,
                base_spacing=args.base_spacing,
                nu=nu,
            )
            if data is None:
                continue
            levels, spacings, errors = data
            fitted_order = np.polyfit(np.log(spacings), np.log(errors), 1)[0]
            orders.append(fitted_order)
            ax.loglog(
                spacings, errors,
                color=color, marker=marker, linestyle=line_style,
                markerfacecolor="white", markeredgewidth=1.8,
                markersize=7, linewidth=2.0)
        order_texts.append(
            f"{method}: " + " / ".join(f"{value:.2f}" for value in orders))

    ax.set_title(
        rf"Convergence vs Poisson ratio ($\nu$ = "
        + ", ".join(str(nu) for nu in args.nus) + ")")
    ax.set_xlabel(r"Particle spacing $h$")
    ax.set_ylabel(r"Relative displacement $L_2$ error")
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.45)

    legend_method = ax.legend(
        handles=method_handles, title="Method", loc="upper left", fontsize=10)
    ax.add_artist(legend_method)
    legend_nu = ax.legend(
        handles=nu_handles, title=r"Poisson ratio $\nu$",
        loc="lower left", fontsize=10)
    ax.add_artist(legend_nu)
    order_box = "\n".join(order_texts)
    ax.text(
        0.985, 0.985, "Fitted order " + order_box,
        transform=ax.transAxes, verticalalignment="top",
        horizontalalignment="right", fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white",
              "alpha": 0.85, "edgecolor": "#c7c7c7"})
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    # plt.show(fig)  # 显示图片
    print("Saved figure: {outpufit_path}")


if __name__ == "__main__":
    main()
