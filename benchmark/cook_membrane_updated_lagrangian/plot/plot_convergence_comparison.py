"""Plot Cook membrane method convergence from saved result data."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULT_ROOT = CASE_ROOT/"result"
DEFAULT_OUTPUT = CASE_ROOT/"plot"/"cook_three_method_convergence.png"
REFERENCE = 6.9253
METHODS = (
    "NIRKPM", "NSRKPM", "NSRKPMDEV", "NSRKPMDEV_FBAR")
DEFAULT_METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
DEFAULT_BASIS_ORDER = 2
COLORS = {
    "NIRKPM": "#2775b6",
    "NSRKPM": "#d97706",
    "NSRKPMDEV": "#16803c",
    "NSRKPMDEV_FBAR": "#dc2626",
}
MARKERS = {
    "NIRKPM": "o", "NSRKPM": "s", "NSRKPMDEV": "^",
    "NSRKPMDEV_FBAR": "v"}
LABELS = {
    "NSRKPMDEV_FBAR": "NSRKPMDEV-Fbar",
}


def read_rows(
        path: Path,
        methods: tuple[str, ...] | None = None,
        ) -> list[dict[str, float | str]]:
    """Read and validate the convergence fields used by the figure."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"method", "tip_vertical_displacement_mm",
                "tip_relative_error_percent"}
    has_resolution = {"resolution", "grid_nx_ny"}
    if (not rows or not required.issubset(rows[0])
            or not has_resolution & set(rows[0])):
        raise ValueError(f"invalid Cook convergence data: {path}")
    parsed = []
    for row in rows:
        if methods is not None and row["method"] not in methods:
            continue
        resolution = (row["resolution"] if "resolution" in row
                      else str(json.loads(row["grid_nx_ny"])[0]))
        parsed.append({
            "method": row["method"],
            "resolution": float(resolution),
            "tip": float(row["tip_vertical_displacement_mm"]),
            "error": float(row["tip_relative_error_percent"]),
            "basis_order": None,
            "folder": f"{path.name}:{row['method']}:{resolution}",
        })
    if not parsed:
        raise ValueError(f"no matching rows in Cook convergence data: {path}")
    return _collapse_duplicates(parsed)


def read_result_rows(
        root: Path,
        methods: tuple[str, ...] | None = None,
        basis_order: int | None = DEFAULT_BASIS_ORDER,
        fbar_ring: int = 1,
        horizon_factor: float | None = None,
        ) -> list[dict[str, float | str]]:
    """Read direct-boundary convergence data produced by the new runner.

    ``result/`` keeps historical runs of the same case, so several
    ``summary.json`` files can describe one (method, resolution) pair. The
    requested ``basis_order`` selects a single case definition, and any
    remaining duplicates are collapsed in favour of the newest case naming.

    Summaries written before the quadratic basis was introduced carry no
    ``basis_order``/``horizon_factor`` field; those folders were produced with
    a linear basis and ``horizon_factor = 2.5`` and are therefore treated as
    ``basis_order = 1``.
    """
    rows: list[dict[str, float | str]] = []
    for path in sorted(root.glob("*/summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("boundary_enforcement") != "direct":
            continue
        if methods is not None and summary["method"] not in methods:
            continue
        if summary["method"] == "NSRKPMDEV_FBAR":
            if summary.get("fbar_formulation") != (
                    "overlapping_nodal_dilatational_domain"):
                continue
            if summary.get("fbar_dilatational_ring") != fbar_ring:
                continue
        legacy = "basis_order" not in summary
        effective_basis = 1 if legacy else summary["basis_order"]
        if basis_order is not None and effective_basis != basis_order:
            continue
        effective_horizon = 2.5 if legacy else summary.get("horizon_factor")
        if (horizon_factor is not None and (
                effective_horizon is None
                or not np.isclose(effective_horizon, horizon_factor))):
            continue
        error = summary.get("tip_relative_error_percent")
        if error is None:
            continue
        rows.append({
            "method": summary["method"],
            "resolution": float(summary["grid_nx_ny"][0]),
            "tip": float(summary["tip_vertical_displacement_mm"]),
            "error": float(error),
            "basis_order": effective_basis,
            "horizon_factor": effective_horizon,
            "fbar_ring": summary.get("fbar_dilatational_ring"),
            "folder": path.parent.name,
        })
    if not rows:
        raise ValueError(f"no direct-boundary summary.json files found below {root}")
    return _collapse_duplicates(rows)


def _collapse_duplicates(
        rows: list[dict[str, float | str]],
        ) -> list[dict[str, float | str]]:
    """Keep one row per (method, resolution), preferring the newest schema."""
    grouped: dict[tuple[str, float], dict[str, float | str]] = {}
    for row in rows:
        key = (str(row["method"]), float(row["resolution"]))
        current = grouped.get(key)
        if current is None:
            grouped[key] = row
            continue
        previous = current.get("basis_order")
        candidate = row.get("basis_order")
        keep = row if (previous is None and candidate is not None) else current
        dropped = current if keep is row else row
        print(
            f"note: ignoring {dropped['folder']} "
            f"(same method/resolution as {keep['folder']})",
            file=sys.stderr)
        grouped[key] = keep
    return list(grouped.values())


def plot_comparison(
        rows: list[dict[str, float | str]],
        output: Path,
        methods: tuple[str, ...] = DEFAULT_METHODS,
        subtitle: str | None = None,
        ) -> Path:
    """Create the Cook tip-displacement convergence figure."""
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 9.5,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
    })
    figure, axis = plt.subplots(figsize=(6.6, 4.8), constrained_layout=True)
    for method in methods:
        group = sorted(
            (row for row in rows if row["method"] == method),
            key=lambda row: row["resolution"])
        if not group:
            continue
        resolution = np.array([row["resolution"] for row in group])
        tip = np.array([row["tip"] for row in group])
        style = dict(
            color=COLORS[method], marker=MARKERS[method],
            markeredgecolor="white", markeredgewidth=0.7,
            label=LABELS.get(method, method))
        axis.plot(resolution, tip, **style)

    axis.axhline(
        REFERENCE, color="#2f2f2f", linewidth=1.5, linestyle=(0, (5, 3)),
        label=f"Reference: {REFERENCE:.4f} mm")
    axis.set_title("Tip displacement")
    axis.set_xlabel(r"Grid level $n_x=n_y$")
    axis.set_ylabel(r"$u_y(C)$ (mm)")
    resolutions = sorted({int(row["resolution"]) for row in rows})
    axis.set_xticks(resolutions)
    axis.grid(True, which="major", color="#d4d4d4", linewidth=0.75)
    axis.grid(True, which="minor", color="#ededed", linewidth=0.5)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="best")
    figure.suptitle(
        "Updated-Lagrangian Cook membrane convergence\n"
        + (subtitle if subtitle is not None
           else "Direct boundary constraints, traction = 6.25 N/mm"),
        fontsize=14)
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=240, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--result-root", type=Path, default=DEFAULT_RESULT_ROOT,
        help="New-run result directory containing per-case summary.json files.")
    source.add_argument(
        "--data", type=Path,
        help="Compatibility CSV input with historical convergence data.")
    parser.add_argument(
        "--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS),
        help="Methods to draw, in legend order.")
    parser.add_argument(
        "--basis-order", type=int, choices=(1, 2),
        default=DEFAULT_BASIS_ORDER,
        help="Restrict summary.json inputs to one RKPM basis order.")
    parser.add_argument(
        "--fbar-ring", type=int, choices=(1, 2), default=1,
        help="Select overlapping F-bar results with this domain ring depth.")
    parser.add_argument(
        "--horizon-factor", type=float, default=None,
        help="Restrict summary.json inputs to one RKPM horizon factor.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    methods = tuple(args.methods)
    rows = (read_rows(args.data, methods) if args.data is not None
            else read_result_rows(
                args.result_root, methods, args.basis_order, args.fbar_ring,
                args.horizon_factor))
    basis = ("all basis orders" if args.basis_order is None
             else f"basis order p={args.basis_order}")
    horizons = sorted({row["horizon_factor"] for row in rows
                       if row.get("horizon_factor") is not None})
    horizon = ("horizon 2.5 (legacy schema)" if not horizons
               else "horizon " + "/".join(f"{value:g}" for value in horizons))
    subtitle = (
        f"Direct boundary constraints, traction = 6.25 N/mm, "
        f"{basis}, {horizon}, F-bar ring={args.fbar_ring}")
    print(plot_comparison(rows, args.output, methods, subtitle))


if __name__ == "__main__":
    main()
