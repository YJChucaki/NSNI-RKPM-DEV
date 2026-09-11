"""Find the numerical rotation limit of all three square-bar RKPM methods.

The search follows one continuous equilibrium branch. Failed trial steps are
repeated with a smaller angular increment. The last converged angle is called
the numerical limit only when a trial one minimum increment beyond it still
fails; reaching ``--maximum-angle`` instead produces a censored result.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CASE_ROOT))

from export_twist_vtk_series import export_vtk_series, save_load_step_fields
from run_twist import (
    ASSEMBLY_BACKEND,
    ASSEMBLY_CHUNK_SIZE,
    ASSEMBLY_THREADS,
    BULK_MODULUS,
    HIGHER_TANGENT_STEP,
    HORIZON_FACTOR,
    LINE_SEARCH_REDUCTION,
    MAX_ITERATIONS,
    METHOD_MODES,
    MESH_FILES,
    MINIMUM_STEP_LENGTH,
    OUTPUT_ROOT,
    PENALTY_FACTOR,
    RESIDUAL_TOLERANCE,
    SHEAR_MODULUS,
    STABILIZATION_SCALE,
    CaseConfig,
    LoadState,
    TwistSetup,
    build_setup,
    project_ip_field,
    reaction_torque,
    recover_state,
    solve_load_segment,
    stress_to_voigt,
    terminal_log,
    top_target_displacement,
    write_history,
)


METHODS = tuple(METHOD_MODES)
LIMIT_OUTPUT_ROOT = OUTPUT_ROOT / "limit_rotation"


@dataclass(frozen=True)
class LimitSearchOptions:
    """Method-independent protocol defining a reproducible numerical limit."""

    maximum_angle_degrees: float = 720.0
    initial_increment_degrees: float = 9.0
    maximum_increment_degrees: float = 18.0
    minimum_increment_degrees: float = 0.25
    increment_growth: float = 1.25
    failure_reduction: float = 0.5
    minimum_jacobian: float = 1.0e-6
    boundary_absolute_tolerance_mm: float = 1.0e-4
    boundary_relative_tolerance: float = 1.0e-3
    write_vtu: bool = True

    def __post_init__(self) -> None:
        positive = (
            self.maximum_angle_degrees,
            self.initial_increment_degrees,
            self.maximum_increment_degrees,
            self.minimum_increment_degrees,
            self.increment_growth,
            self.failure_reduction,
            self.minimum_jacobian,
            self.boundary_absolute_tolerance_mm,
            self.boundary_relative_tolerance,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("limit-search parameters must be positive and finite")
        if self.minimum_increment_degrees > self.initial_increment_degrees:
            raise ValueError("minimum increment cannot exceed initial increment")
        if self.initial_increment_degrees > self.maximum_increment_degrees:
            raise ValueError("initial increment cannot exceed maximum increment")
        if self.increment_growth < 1.0:
            raise ValueError("increment_growth must be at least one")
        if self.failure_reduction >= 1.0:
            raise ValueError("failure_reduction must be less than one")


@dataclass(frozen=True)
class TrialDiagnostics:
    minimum_jacobian: float
    maximum_jacobian: float
    relative_residual: float
    boundary_error_mm: float
    boundary_tolerance_mm: float
    newton_iterations: int


@dataclass(frozen=True)
class LimitSearchResult:
    method: str
    status: str
    last_converged_angle_degrees: float
    first_failed_angle_degrees: float | None
    angular_uncertainty_degrees: float | None
    failure_reason: str | None
    accepted_steps: int
    rejected_trials: int
    elapsed_seconds: float
    setup: TwistSetup
    states: tuple[LoadState, ...]
    history: tuple[object, ...]
    trials: tuple[dict[str, object], ...]


def validate_trial(
        setup: TwistSetup,
        result,
        target_factor: float,
        options: LimitSearchOptions,
        ) -> TrialDiagnostics:
    """Apply checks not already guaranteed by the Newton driver."""
    if not result.iterations:
        raise RuntimeError("Newton returned no iteration diagnostics")
    last = result.iterations[-1]
    if (not np.isfinite(last.relative_residual)
            or last.relative_residual > setup.config.residual_tolerance):
        raise RuntimeError(
            "nonlinear residual criterion was not satisfied: "
            f"{last.relative_residual:.6e}")
    coefficients = np.asarray(result.displacement_coefficients, dtype=float)
    if not np.all(np.isfinite(coefficients)):
        raise RuntimeError("displacement coefficients contain non-finite values")

    u_node, _, jacobian, stress, pressure, energy = recover_state(
        setup, coefficients)
    arrays = (u_node, jacobian, stress, pressure, energy)
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise RuntimeError("recovered state contains non-finite values")
    minimum_jacobian = float(np.min(jacobian))
    if minimum_jacobian < options.minimum_jacobian:
        raise RuntimeError(
            f"minimum Jacobian {minimum_jacobian:.6e} is below "
            f"{options.minimum_jacobian:.6e}")

    bottom = setup.model.node_sets["z_min"]
    top = setup.model.node_sets["z_max"]
    target = top_target_displacement(
        setup.model, target_factor, setup.config.twist_radians)
    boundary_error = max(
        float(np.max(np.abs(u_node[bottom]))),
        float(np.max(np.abs(u_node[top] - target))),
    )
    target_scale = max(1.0, float(np.max(np.abs(target), initial=0.0)))
    boundary_tolerance = max(
        options.boundary_absolute_tolerance_mm,
        options.boundary_relative_tolerance * target_scale,
    )
    if boundary_error > boundary_tolerance:
        raise RuntimeError(
            f"boundary error {boundary_error:.6e} mm exceeds "
            f"{boundary_tolerance:.6e} mm")
    return TrialDiagnostics(
        minimum_jacobian=minimum_jacobian,
        maximum_jacobian=float(np.max(jacobian)),
        relative_residual=float(last.relative_residual),
        boundary_error_mm=boundary_error,
        boundary_tolerance_mm=boundary_tolerance,
        newton_iterations=int(last.iteration),
    )


def _failure_text(error: BaseException) -> str:
    text = " ".join(str(error).split())
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def search_method_limit(
        config: CaseConfig,
        options: LimitSearchOptions,
        segment_solver: Callable = solve_load_segment,
        ) -> LimitSearchResult:
    """Follow and refine one method's equilibrium path up to failure or cap."""
    setup = build_setup(config)
    maximum_angle = options.maximum_angle_degrees
    displacement = np.zeros((setup.model.number_of_nodes, 3))
    angle = 0.0
    increment = options.initial_increment_degrees
    previous_angle: float | None = None
    previous_displacement: np.ndarray | None = None
    states: list[LoadState] = []
    history = []
    trials: list[dict[str, object]] = []
    rejected = 0
    failure_angle = None
    failure_reason = None
    started = time.perf_counter()

    while angle < maximum_angle - 1.0e-12:
        trial_angle = min(maximum_angle, angle + increment)
        start_factor = angle / maximum_angle
        target_factor = trial_angle / maximum_angle
        guess = displacement.copy()
        if previous_displacement is not None and angle > previous_angle:
            ratio = (trial_angle - angle) / (angle - previous_angle)
            guess = displacement + ratio * (displacement - previous_displacement)
        terminal_log(
            f"[{config.method}:limit] trial {angle:.6f} -> "
            f"{trial_angle:.6f} deg (increment={trial_angle-angle:.6f})")
        trial_started = time.perf_counter()
        try:
            result = segment_solver(
                setup, guess, start_factor, target_factor)
            diagnostics = validate_trial(setup, result, target_factor, options)
        except (RuntimeError, ValueError, np.linalg.LinAlgError,
                FloatingPointError, OverflowError) as error:
            rejected += 1
            failure_reason = _failure_text(error)
            trials.append({
                "trial": len(trials) + 1,
                "start_angle_degrees": angle,
                "target_angle_degrees": trial_angle,
                "increment_degrees": trial_angle - angle,
                "accepted": False,
                "reason": failure_reason,
                "elapsed_seconds": time.perf_counter() - trial_started,
            })
            attempted_increment = trial_angle - angle
            if attempted_increment <= (
                    options.minimum_increment_degrees * (1.0 + 1.0e-12)):
                failure_angle = trial_angle
                break
            increment = max(
                options.minimum_increment_degrees,
                attempted_increment * options.failure_reduction,
            )
            terminal_log(
                f"[{config.method}:limit] rejected {trial_angle:.6f} deg: "
                f"{failure_reason}; retry increment={increment:.6f} deg")
            continue

        previous_angle = angle
        previous_displacement = displacement.copy()
        angle = trial_angle
        displacement = np.asarray(
            result.displacement_coefficients, dtype=float).copy()
        history.extend(
            replace(item, load_step=len(states) + 1)
            for item in result.iterations)
        states.append(LoadState(
            target_factor, displacement.copy(), diagnostics.minimum_jacobian))
        trials.append({
            "trial": len(trials) + 1,
            "start_angle_degrees": previous_angle,
            "target_angle_degrees": angle,
            "increment_degrees": angle - previous_angle,
            "accepted": True,
            "reason": "",
            "relative_residual": diagnostics.relative_residual,
            "minimum_jacobian": diagnostics.minimum_jacobian,
            "maximum_jacobian": diagnostics.maximum_jacobian,
            "boundary_error_mm": diagnostics.boundary_error_mm,
            "boundary_tolerance_mm": diagnostics.boundary_tolerance_mm,
            "newton_iterations": diagnostics.newton_iterations,
            "elapsed_seconds": time.perf_counter() - trial_started,
        })
        increment = min(
            options.maximum_increment_degrees,
            increment * options.increment_growth,
        )

    status = "limit_found" if failure_angle is not None else "angle_cap_reached"
    uncertainty = None if failure_angle is None else failure_angle - angle
    return LimitSearchResult(
        method=config.method,
        status=status,
        last_converged_angle_degrees=angle,
        first_failed_angle_degrees=failure_angle,
        angular_uncertainty_degrees=uncertainty,
        failure_reason=failure_reason if failure_angle is not None else None,
        accepted_steps=len(states),
        rejected_trials=rejected,
        elapsed_seconds=time.perf_counter() - started,
        setup=setup,
        states=tuple(states),
        history=tuple(history),
        trials=tuple(trials),
    )


def save_limit_result(
        result: LimitSearchResult,
        options: LimitSearchOptions,
        output_root: Path,
        ) -> Path:
    """Write accepted states, diagnostics, summary, and optional VTU series."""
    config = result.setup.config
    folder = Path(output_root) / (
        f"{result.method}-UL-{config.mesh_path.stem}-"
        f"{result.setup.discretization.resolution_label}-limit-search")
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "nodes_mm.txt", result.setup.model.nodes)
    write_history(folder / "newton_history.csv", result.history)

    trial_fields = sorted({key for row in result.trials for key in row})
    with (folder / "limit_search_trials.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=trial_fields)
        writer.writeheader()
        writer.writerows(result.trials)

    factors = [0.0]
    displacements = [np.zeros_like(result.setup.model.nodes)]
    pressures = [np.zeros(result.setup.model.number_of_nodes)]
    stresses = [np.zeros((result.setup.model.number_of_nodes, 6))]
    response_rows = []
    for state in result.states:
        u_node, _, jacobian, stress, pressure, energy = recover_state(
            result.setup, state.coefficients)
        angle = options.maximum_angle_degrees * state.load_factor
        factors.append(state.load_factor)
        displacements.append(u_node)
        pressures.append(project_ip_field(result.setup, pressure))
        stresses.append(project_ip_field(result.setup, stress_to_voigt(stress)))
        response_rows.append({
            "load_step": len(response_rows) + 1,
            "load_factor": state.load_factor,
            "twist_angle_degrees": angle,
            "reaction_torque_n_mm": reaction_torque(
                result.setup, state.coefficients, state.load_factor, u_node),
            "strain_energy_n_mm": float(np.dot(
                result.setup.discretization.integration.volumes, energy)),
            "minimum_jacobian": float(np.min(jacobian)),
            "maximum_jacobian": float(np.max(jacobian)),
        })
    response_fields = (
        "load_step", "load_factor", "twist_angle_degrees",
        "reaction_torque_n_mm", "strain_energy_n_mm",
        "minimum_jacobian", "maximum_jacobian",
    )
    with (folder / "torque_twist_history.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=response_fields)
        writer.writeheader()
        writer.writerows(response_rows)
    save_load_step_fields(
        folder, np.asarray(factors), np.asarray(displacements),
        np.asarray(pressures), np.asarray(stresses),
        cells=result.setup.discretization.geometry.cells)
    if options.write_vtu:
        export_vtk_series(folder, options.maximum_angle_degrees)

    summary = {
        "framework": "src-only",
        "benchmark": "square_bar_numerical_rotation_limit",
        "method": result.method,
        "mesh": str(config.mesh_path),
        "mesh_layout": ("structured" if result.setup.discretization.is_structured
                        else "unstructured"),
        "grid_nx_ny_nz": (None if result.setup.discretization.grid_shape is None
                           else list(result.setup.discretization.grid_shape)),
        "nodes": result.setup.model.number_of_nodes,
        "assembly_backend": result.setup.assembler.assembly_backend_used,
        "linear_solver": "PardisoLinearSystemSolver",
        "status": result.status,
        "last_converged_angle_degrees": result.last_converged_angle_degrees,
        "first_failed_angle_degrees": result.first_failed_angle_degrees,
        "angular_uncertainty_degrees": result.angular_uncertainty_degrees,
        "failure_reason": result.failure_reason,
        "accepted_steps": result.accepted_steps,
        "rejected_trials": result.rejected_trials,
        "elapsed_seconds": result.elapsed_seconds,
        "criteria": {
            "nonlinear_relative_residual_tolerance": config.residual_tolerance,
            "maximum_newton_iterations": config.max_iterations,
            "minimum_line_search_step_length": config.minimum_step_length,
            "minimum_deformation_jacobian": options.minimum_jacobian,
            "boundary_absolute_tolerance_mm": (
                options.boundary_absolute_tolerance_mm),
            "boundary_relative_tolerance": options.boundary_relative_tolerance,
            "minimum_angular_increment_degrees": (
                options.minimum_increment_degrees),
        },
        "search_options": asdict(options),
    }
    (folder / "limit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return folder


def write_comparison(results, output_root: Path) -> tuple[Path, Path]:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = [{
        "method": item.method,
        "status": item.status,
        "last_converged_angle_degrees": item.last_converged_angle_degrees,
        "first_failed_angle_degrees": item.first_failed_angle_degrees,
        "angular_uncertainty_degrees": item.angular_uncertainty_degrees,
        "accepted_steps": item.accepted_steps,
        "rejected_trials": item.rejected_trials,
        "failure_reason": item.failure_reason,
        "elapsed_seconds": item.elapsed_seconds,
    } for item in results]
    csv_path = output_root / "limit_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_root / "limit_comparison.json"
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=MESH_FILES[0])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--maximum-angle", type=float, default=720.0)
    parser.add_argument("--initial-angle-increment", type=float, default=9.0)
    parser.add_argument("--maximum-angle-increment", type=float, default=18.0)
    parser.add_argument("--minimum-angle-increment", type=float, default=0.25)
    parser.add_argument("--increment-growth", type=float, default=1.25)
    parser.add_argument("--failure-reduction", type=float, default=0.5)
    parser.add_argument("--minimum-jacobian", type=float, default=1.0e-6)
    parser.add_argument("--boundary-absolute-tolerance", type=float, default=1.0e-4)
    parser.add_argument("--boundary-relative-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--residual-tolerance", type=float, default=RESIDUAL_TOLERANCE)
    parser.add_argument("--output-root", type=Path, default=LIMIT_OUTPUT_ROOT)
    parser.add_argument(
        "--write-vtu", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    arguments = argument_parser().parse_args()
    options = LimitSearchOptions(
        maximum_angle_degrees=arguments.maximum_angle,
        initial_increment_degrees=arguments.initial_angle_increment,
        maximum_increment_degrees=arguments.maximum_angle_increment,
        minimum_increment_degrees=arguments.minimum_angle_increment,
        increment_growth=arguments.increment_growth,
        failure_reduction=arguments.failure_reduction,
        minimum_jacobian=arguments.minimum_jacobian,
        boundary_absolute_tolerance_mm=arguments.boundary_absolute_tolerance,
        boundary_relative_tolerance=arguments.boundary_relative_tolerance,
        write_vtu=arguments.write_vtu,
    )
    results = []
    for method in arguments.methods:
        config = CaseConfig(
            mesh_path=arguments.mesh,
            method=method,
            twist_radians=np.radians(options.maximum_angle_degrees),
            shear_modulus=SHEAR_MODULUS,
            bulk_modulus=BULK_MODULUS,
            horizon_factor=HORIZON_FACTOR,
            stabilization_scale=STABILIZATION_SCALE,
            penalty_factor=PENALTY_FACTOR,
            max_iterations=arguments.max_iterations,
            residual_tolerance=arguments.residual_tolerance,
            line_search_reduction=LINE_SEARCH_REDUCTION,
            minimum_step_length=MINIMUM_STEP_LENGTH,
            higher_tangent_step=HIGHER_TANGENT_STEP,
            assembly_backend=ASSEMBLY_BACKEND,
            assembly_threads=ASSEMBLY_THREADS,
            assembly_chunk_size=ASSEMBLY_CHUNK_SIZE,
            write_load_step_vtk=options.write_vtu,
        )
        result = search_method_limit(config, options)
        folder = save_limit_result(result, options, arguments.output_root)
        results.append(result)
        terminal_log(
            f"[{method}:limit] {result.status}: last converged="
            f"{result.last_converged_angle_degrees:.6f} deg, first failed="
            f"{result.first_failed_angle_degrees}; results={folder}")
    csv_path, json_path = write_comparison(results, arguments.output_root)
    terminal_log(f"limit comparison: {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
