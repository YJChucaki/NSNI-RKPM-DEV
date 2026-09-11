"""Compare local-volume NSRKPM-DEV with overlapping-domain F-bar."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CASE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT/"src"))
sys.path.insert(0, str(CASE_ROOT/"main"))

import run_cook_membrane as cook  # noqa: E402


COMPARISON_METHODS = (
    "NSRKPMDEV",
    "NSRKPMDEV_FBAR",
)


def plot_comparison(records, output: Path) -> Path:
    """Plot displacement and active pressure-oscillation comparisons."""
    labels = [record["method"].replace("NSRKPMDEV_", "")
              for record in records]
    colors = ["#16803c", "#dc2626"]
    figure, axes = plt.subplots(
        1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    tip = [record["tip_vertical_displacement_mm"] for record in records]
    oscillation = [record["pressure_oscillation_active"] for record in records]
    axes[0].bar(labels, tip, color=colors)
    axes[0].axhline(
        cook.REFERENCE_TIP_DISPLACEMENT, color="black", linestyle="--",
        linewidth=1.2, label="reference")
    axes[0].set_ylabel("Tip vertical displacement (mm)")
    axes[0].legend(frameon=False)
    axes[1].bar(labels, oscillation, color=colors)
    axes[1].set_ylabel("Active pressure oscillation metric")
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def comparison_record(result: cook.CaseResult) -> dict[str, object]:
    setup = result.setup
    state = setup.assembler.assemble(
        result.u, external_force=result.config.traction*setup.f_unit,
        need_tangent=False)
    left = np.asarray(setup.model.node_sets["left"], dtype=int)
    reaction = state.internal_force.reshape(-1, 2)[left].sum(axis=0)
    return {
        "method": result.config.method,
        "tip_vertical_displacement_mm": result.tip_vertical_displacement,
        "load_steps": result.config.load_steps,
        "load_increment": 1.0/result.config.load_steps,
        "newton_iteration_records": len(result.history),
        "fbar_dilatational_ring": (
            setup.assembler.fbar_domains.ring_depth
            if setup.assembler.fbar_domains is not None else None),
        "minimum_J_raw": float(np.min(result.J)),
        "maximum_J_raw": float(np.max(result.J)),
        "minimum_J_bar": float(np.min(result.J_bar)),
        "maximum_J_bar": float(np.max(result.J_bar)),
        "minimum_p_raw_mpa": float(np.min(result.p_raw)),
        "maximum_p_raw_mpa": float(np.max(result.p_raw)),
        "minimum_p_bar_mpa": float(np.min(result.p_bar)),
        "maximum_p_bar_mpa": float(np.max(result.p_bar)),
        "minimum_p_effective_mpa": float(np.min(result.p_eff)),
        "maximum_p_effective_mpa": float(np.max(result.p_eff)),
        "pressure_oscillation_raw": cook.pressure_oscillation_metric(
            setup.disc, result.p_raw),
        "pressure_oscillation_active": cook.pressure_oscillation_metric(
            setup.disc, result.p_eff),
        "strain_energy_n_mm": state.strain_energy,
        "clamp_reaction_x_n": float(reaction[0]),
        "clamp_reaction_y_n": float(reaction[1]),
        "fbar_domain_count": (
            setup.assembler.fbar_domains.number_of_domains
            if setup.assembler.fbar_domains is not None else 0),
        "fbar_minimum_domain_size": (
            int(np.min(setup.assembler.fbar_domains.domain_sizes))
            if setup.assembler.fbar_domains is not None else 0),
        "fbar_maximum_domain_size": (
            int(np.max(setup.assembler.fbar_domains.domain_sizes))
            if setup.assembler.fbar_domains is not None else 0),
    }


def run_comparison(
        mesh: Path, traction: float, output: Path,
        fbar_ring: int = cook.FBAR_DILATATIONAL_RING,
        load_steps: int = cook.LOAD_STEPS):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for method in COMPARISON_METHODS:
        config = cook.CaseConfig(
            mesh_path=mesh,
            method=method,
            traction=traction,
            assembly_backend="python",
            fbar_dilatational_ring=fbar_ring,
            load_steps=load_steps,
        )
        setup = cook.build_setup(config)
        cook.log_fbar_domain_summary(setup)
        result = cook.run_case(config, setup)
        cook.save_case_result(result, output/"cases")
        results.append(result)
    baseline_norm = max(
        float(np.linalg.norm(results[0].u_node)), np.finfo(float).eps)
    records = []
    for result in results:
        record = comparison_record(result)
        record["relative_displacement_change_from_local"] = float(
            np.linalg.norm(result.u_node-results[0].u_node)/baseline_norm)
        records.append(record)

    csv_path = output/"comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(records[0]))
        writer.writeheader()
        writer.writerows(records)
    payload = {
        "mesh": str(mesh.resolve()),
        "traction_n_per_mm": traction,
        "methods": records,
    }
    json_path = output/"comparison.json"
    json_path.write_text(
        json.dumps(payload, indent=2)+"\n", encoding="utf-8")
    figure_path = plot_comparison(records, output/"comparison.png")
    return csv_path, json_path, figure_path, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mesh", type=Path,
        default=CASE_ROOT/"msh"/"cook_quad4_uniform_5.msh")
    parser.add_argument("--traction", type=float, default=cook.TRACTION)
    parser.add_argument(
        "--fbar-ring", type=int, choices=(1, 2),
        default=cook.FBAR_DILATATIONAL_RING)
    parser.add_argument("--load-steps", type=int, default=cook.LOAD_STEPS)
    parser.add_argument(
        "--output", type=Path,
        default=CASE_ROOT/"result"/"fbar_comparison")
    arguments = parser.parse_args()
    _, json_path, figure_path, records = run_comparison(
        arguments.mesh, arguments.traction, arguments.output,
        arguments.fbar_ring, arguments.load_steps)
    for record in records:
        print(json.dumps(record, ensure_ascii=False))
    print(json_path)
    print(figure_path)


if __name__ == "__main__":
    main()
