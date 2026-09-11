"""Run ``NSRKPMDEV_FBAR`` on every Cook mesh used by the convergence study.

The convergence figure compares ``NIRKPM``, ``NSRKPM``, ``NSRKPMDEV`` and
``NSRKPMDEV_FBAR`` over the four uniform meshes. Only the F-bar data was
missing outside the coarsest grid, so this driver reuses the active
``main/run_cook_membrane.py`` case definition and writes results into the
standard ``result/`` tree where the plot scripts pick them up.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

CASE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_ROOT/"main"))

import run_cook_membrane as cook  # noqa: E402


def load_first_step_predictor(
        setup: cook.CookSetup, output_root: Path, warm_start_method: str,
        warm_start_horizon_factor: float | None = None,
        ) -> np.ndarray:
    """Load a same-grid solution and scale it to the first fixed load point."""
    config = setup.config
    source_horizon = (config.horizon_factor if warm_start_horizon_factor is None
                      else warm_start_horizon_factor)
    warm_config = cook.CaseConfig(
        mesh_path=config.mesh_path,
        method=warm_start_method,
        basis_order=config.basis_order,
        horizon_factor=source_horizon,
        traction=config.traction,
        load_steps=config.load_steps)
    folder = output_root/cook.case_folder_name(warm_config, setup.disc)
    fields_path = folder/"fields.npz"
    if (not fields_path.is_file() and config.basis_order == 1
            and np.isclose(source_horizon, 2.5)):
        # Historical p=1/h=2.5 summaries predate the explicit basis suffix.
        legacy_name = folder.name.replace("-horizon2.5", "").removesuffix(
            "-basis-p1")
        fields_path = output_root/legacy_name/"fields.npz"
    if not fields_path.is_file():
        raise FileNotFoundError(
            f"no {warm_start_method} warm-start fields for "
            f"{setup.disc.nx}x{setup.disc.ny}: {fields_path}")
    with np.load(fields_path) as fields:
        predictor = np.asarray(
            fields["displacement_coefficients"], dtype=float).copy()
    expected = (setup.model.number_of_nodes, setup.model.dimension)
    if predictor.shape != expected:
        raise ValueError(
            f"warm-start displacement has shape {predictor.shape}, "
            f"expected {expected}")
    cook.terminal_log(
        f"[{config.method}] first-step predictor from {fields_path.parent.name}")
    return predictor/config.load_steps


def run_cases(
        meshes: tuple[Path, ...],
        methods: tuple[str, ...],
        output_root: Path,
        basis_order: int,
        horizon_factor: float,
        fbar_ring: int,
        load_steps: int,
        skip_existing: bool,
        warm_start_method: str | None,
        warm_start_horizon_factor: float | None,
        ) -> list[Path]:
    """Solve every (mesh, method) pair and return the result folders."""
    written: list[Path] = []
    for mesh_path in meshes:
        for method in methods:
            config = cook.CaseConfig(
                mesh_path=mesh_path, method=method,
                basis_order=basis_order, horizon_factor=horizon_factor,
                fbar_dilatational_ring=fbar_ring,
                load_steps=load_steps)
            cook.terminal_log(f"[{method}] building src model from {mesh_path.name}")
            setup = cook.build_setup(config)
            cook.log_fbar_domain_summary(setup)
            folder = output_root/cook.case_folder_name(config, setup.disc)
            if skip_existing and (folder/"summary.json").is_file():
                cook.terminal_log(f"[{method}] {folder.name} already present, skipping")
                written.append(folder)
                continue
            use_predictor = warm_start_method is not None
            u_start = (
                load_first_step_predictor(
                    setup, output_root, warm_start_method,
                    warm_start_horizon_factor)
                if use_predictor else None)
            result = cook.run_case(
                config, setup, u_start=u_start,
                proportional_predictor=use_predictor)
            folder = cook.save_case_result(result, output_root)
            cook.terminal_log(
                f"[{method}] {setup.disc.nx}x{setup.disc.ny}: "
                f"uy(C)={result.tip_vertical_displacement:.8f} mm, "
                f"J_min={np.min(result.J):.8f} -> {folder}")
            written.append(folder)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods", nargs="+", default=["NSRKPMDEV_FBAR"],
        choices=tuple(cook.METHODS))
    parser.add_argument(
        "--basis-order", type=int, choices=(1, 2),
        default=cook.BASIS_ORDER,
        help="RKPM basis order of the case definition to run.")
    parser.add_argument(
        "--horizon-factor", type=float, default=cook.HORIZON_FACTOR,
        help="RKPM support-size factor of the case definition to run.")
    parser.add_argument(
        "--fbar-ring", type=int, choices=(1, 2),
        default=cook.FBAR_DILATATIONAL_RING,
        help="Topological dilatational-domain ring depth.")
    parser.add_argument("--load-steps", type=int, default=cook.LOAD_STEPS)
    parser.add_argument(
        "--output-root", type=Path, default=cook.OUTPUT_ROOT)
    parser.add_argument(
        "--mesh", type=Path, action="append", default=None,
        help="Restrict to a specific mesh; repeatable. Defaults to all "
             "MESH_FILES defined in the case.")
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute cases whose summary.json already exists.")
    parser.add_argument(
        "--warm-start-method", choices=tuple(cook.METHODS),
        default="NSRKPMDEV",
        help="Use the same-grid full-load solution as a load-path Newton "
             "predictor for F-bar; use --cold-start to disable it.")
    parser.add_argument(
        "--cold-start", action="store_true",
        help="Disable the proportional predictor and start from zero.")
    parser.add_argument(
        "--warm-start-horizon-factor", type=float, default=None,
        help="Horizon factor of the warm-start result. Defaults to the "
             "current horizon factor.")
    arguments = parser.parse_args()
    meshes = tuple(arguments.mesh) if arguments.mesh else cook.MESH_FILES
    run_cases(
        meshes, tuple(arguments.methods), arguments.output_root,
        basis_order=arguments.basis_order,
        horizon_factor=arguments.horizon_factor,
        fbar_ring=arguments.fbar_ring,
        load_steps=arguments.load_steps,
        skip_existing=not arguments.force,
        warm_start_method=(
            None if arguments.cold_start else arguments.warm_start_method),
        warm_start_horizon_factor=arguments.warm_start_horizon_factor)


if __name__ == "__main__":
    main()
