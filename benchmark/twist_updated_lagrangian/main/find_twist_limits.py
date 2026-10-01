"""Find the numerical rotation limit of all three square-bar RKPM methods.

The search follows one continuous equilibrium branch. Failed trial steps are
repeated with a smaller angular increment. The last converged angle is called
the numerical limit only when a trial one minimum increment beyond it still
fails. There is no prescribed maximum angle: the search continues until that
minimum-increment failure criterion is met or the process is interrupted.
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
    BOUNDARY_ENFORCEMENTS,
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
    direct_prescribed_values,
    prescribed_values,
    project_ip_field,
    reaction_torque,
    recover_state,
    solve_load_segment,
    stress_to_voigt,
    terminal_log,
    top_target_displacement,
    write_history,
)
from solvers import (
    NonlinearConstraintHandler,
    ULNewtonResult,
    ULPenaltyConstraints,
)


METHODS = tuple(METHOD_MODES)
LIMIT_OUTPUT_ROOT = OUTPUT_ROOT / "limit_rotation_unbounded_1.2"
REFERENCE_ANGLE_DEGREES = 360.0
# The limit protocol deliberately defaults to algebraic coefficient
# constraints. Reconstructed physical boundary error remains a diagnostic;
# select ``penalty`` explicitly when that physical constraint is the study.
LIMIT_BOUNDARY_ENFORCEMENT = "direct"
EASY_CORRECTIONS = 5
MODERATE_CORRECTIONS = 10
EASY_MINIMUM_STEP = 0.5
MODERATE_MINIMUM_STEP = 0.125
DIFFICULT_STEP_FACTOR = 0.75


@dataclass(frozen=True)
class LimitSearchOptions:
    """Method-independent protocol defining a reproducible numerical limit."""

    initial_increment_degrees: float = 0.25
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


class TrialFailure(RuntimeError):
    """A rejected converged state with a machine-readable failure category."""

    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class NewtonEffort:
    corrections: int
    minimum_step_length: float
    backtracks: int


@dataclass(frozen=True)
class StateDiagnostics:
    minimum_jacobian: float
    maximum_jacobian: float
    relative_residual: float
    boundary_error_mm: float
    boundary_tolerance_mm: float
    boundary_error_measure: str
    recovered_boundary_error_mm: float


@dataclass
class TrialRecord:
    trial: int
    start_angle_degrees: float
    target_angle_degrees: float
    increment_degrees: float
    accepted: bool
    failure_category: str = ""
    reason: str = ""
    relative_residual: float | None = None
    minimum_jacobian: float | None = None
    maximum_jacobian: float | None = None
    boundary_error_mm: float | None = None
    boundary_tolerance_mm: float | None = None
    boundary_error_measure: str = ""
    recovered_boundary_error_mm: float | None = None
    newton_iterations: int = 0
    newton_corrections: int = 0
    minimum_line_search_step: float = 1.0
    backtracked_corrections: int = 0
    step_difficulty: str = ""
    next_increment_degrees: float | None = None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class TrialAttempt:
    record: TrialRecord
    result: ULNewtonResult | None = None


@dataclass(frozen=True)
class LimitSearchResult:
    method: str
    status: str
    last_converged_angle_degrees: float
    first_failed_angle_degrees: float | None
    angular_uncertainty_degrees: float | None
    failure_category: str | None
    failure_reason: str | None
    accepted_steps: int
    rejected_trials: int
    elapsed_seconds: float
    setup: TwistSetup
    states: tuple[LoadState, ...]
    history: tuple[object, ...]
    trials: tuple[TrialRecord, ...]


def validate_trial(
        setup: TwistSetup,
        result,
        target_factor: float,
        options: LimitSearchOptions,
        ) -> StateDiagnostics:
    """Apply checks not already guaranteed by the Newton driver."""
    if not result.iterations:
        raise TrialFailure(
            "state_validation", "Newton returned no iteration diagnostics")
    last = result.iterations[-1]
    if (not np.isfinite(last.relative_residual)
            or last.relative_residual > setup.config.residual_tolerance):
        raise TrialFailure(
            "state_validation",
            "nonlinear residual criterion was not satisfied: "
            f"{last.relative_residual:.6e}")
    coefficients = np.asarray(result.displacement_coefficients, dtype=float)
    if not np.all(np.isfinite(coefficients)):
        raise TrialFailure(
            "state_validation",
            "displacement coefficients contain non-finite values")

    u_node, _, jacobian, stress, pressure, energy = recover_state(
        setup, coefficients)
    arrays = (u_node, jacobian, stress, pressure, energy)
    if any(not np.all(np.isfinite(array)) for array in arrays):
        raise TrialFailure(
            "state_validation", "recovered state contains non-finite values")
    minimum_jacobian = float(np.min(jacobian))
    if minimum_jacobian < options.minimum_jacobian:
        raise TrialFailure(
            "jacobian",
            f"minimum Jacobian {minimum_jacobian:.6e} is below "
            f"{options.minimum_jacobian:.6e}")

    bottom = setup.model.node_sets["z_min"]
    top = setup.model.node_sets["z_max"]
    target = top_target_displacement(
        setup.model, target_factor, setup.config.twist_radians)
    recovered_boundary_error = max(
        float(np.max(np.abs(u_node[bottom]))),
        float(np.max(np.abs(u_node[top] - target))),
    )
    coefficient_vector = coefficients.reshape(-1)
    if setup.config.boundary_enforcement == "direct":
        fixed_dofs = setup.constraints.fixed_dofs
        prescribed = setup.constraints.prescribed_values
        prescribed_values = (
            prescribed(target_factor) if callable(prescribed) else prescribed)
        prescribed_values = np.asarray(prescribed_values, dtype=float)
        boundary_error = float(np.max(np.abs(
            coefficient_vector[fixed_dofs] - prescribed_values), initial=0.0))
        boundary_error_measure = "direct_coefficient"
    elif setup.config.boundary_enforcement == "penalty":
        penalty = setup.constraints.penalty_constraints
        if penalty is None:
            raise TrialFailure(
                "state_validation",
                "penalty boundary enforcement has no penalty constraints")
        boundary_error = float(np.max(np.abs(
            penalty.matrix @ coefficient_vector
            - penalty.target(target_factor)), initial=0.0))
        boundary_error_measure = "reconstructed_displacement"
    else:
        raise TrialFailure(
            "state_validation",
            f"unsupported boundary enforcement: {setup.config.boundary_enforcement}")
    target_scale = max(1.0, float(np.max(np.abs(target), initial=0.0)))
    boundary_tolerance = max(
        options.boundary_absolute_tolerance_mm,
        options.boundary_relative_tolerance * target_scale,
    )
    if boundary_error > boundary_tolerance:
        raise TrialFailure(
            "boundary_accuracy",
            f"{boundary_error_measure} boundary error "
            f"{boundary_error:.6e} mm exceeds {boundary_tolerance:.6e} mm")
    return StateDiagnostics(
        minimum_jacobian=minimum_jacobian,
        maximum_jacobian=float(np.max(jacobian)),
        relative_residual=float(last.relative_residual),
        boundary_error_mm=boundary_error,
        boundary_tolerance_mm=boundary_tolerance,
        boundary_error_measure=boundary_error_measure,
        recovered_boundary_error_mm=recovered_boundary_error,
    )


def _failure_text(error: BaseException) -> str:
    text = " ".join(str(error).split())
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def newton_effort(iterations) -> NewtonEffort:
    """Summarize Newton corrections identically for accepted and failed trials."""
    corrections = tuple(
        item for item in iterations if getattr(item, "step_length", 0.0) > 0.0)
    return NewtonEffort(
        corrections=len(corrections),
        minimum_step_length=min(
            (float(item.step_length) for item in corrections), default=1.0),
        backtracks=sum(item.step_length < 1.0 for item in corrections),
    )


def classify_accepted_step(
        effort: NewtonEffort,
        options: LimitSearchOptions,
        ) -> tuple[str, float]:
    """Classify an accepted solve and return its next-step multiplier."""
    if (effort.corrections <= EASY_CORRECTIONS
            and effort.minimum_step_length >= EASY_MINIMUM_STEP):
        return "easy", options.increment_growth
    if (effort.corrections <= MODERATE_CORRECTIONS
            and effort.minimum_step_length >= MODERATE_MINIMUM_STEP):
        return "moderate", 1.0
    return "difficult", DIFFICULT_STEP_FACTOR


def next_accepted_increment(
        accepted_increment: float,
        effort: NewtonEffort,
        failed_increment: float | None,
        options: LimitSearchOptions,
        ) -> tuple[str, float]:
    """Return difficulty and next increment, including one-step failure cap."""
    difficulty, step_factor = classify_accepted_step(effort, options)
    increment = min(
        options.maximum_increment_degrees,
        accepted_increment * step_factor)
    if failed_increment is not None:
        increment = min(
            increment, options.failure_reduction * failed_increment)
    return difficulty, max(options.minimum_increment_degrees, increment)


def extrapolate_guess(
        angle: float,
        trial_angle: float,
        displacement: np.ndarray,
        previous_angle: float | None,
        previous_displacement: np.ndarray | None,
        ) -> np.ndarray:
    """Return a secant predictor, or the accepted state when unavailable."""
    if previous_displacement is None or previous_angle is None:
        return displacement.copy()
    ratio = (trial_angle - angle) / (angle - previous_angle)
    return displacement + ratio * (displacement - previous_displacement)


def _failed_trial_record(
        trial_number: int,
        angle: float,
        trial_angle: float,
        error: BaseException,
        elapsed_seconds: float,
        ) -> TrialRecord:
    category = error.category if isinstance(error, TrialFailure) else "newton"
    effort = newton_effort(getattr(error, "iterations", ()))
    return TrialRecord(
        trial=trial_number,
        start_angle_degrees=angle,
        target_angle_degrees=trial_angle,
        increment_degrees=trial_angle - angle,
        accepted=False,
        failure_category=category,
        reason=_failure_text(error),
        newton_corrections=effort.corrections,
        minimum_line_search_step=effort.minimum_step_length,
        backtracked_corrections=effort.backtracks,
        elapsed_seconds=elapsed_seconds,
    )


def setup_trial_reference(
        setup: TwistSetup,
        reference_angle_degrees: float,
        ) -> TwistSetup:
    """Return a lightweight setup whose unit load is one trial target angle."""
    trial_config = replace(
        setup.config,
        twist_radians=np.radians(reference_angle_degrees),
    )
    if trial_config.boundary_enforcement == "direct":
        fixed_dofs = setup.constraints.fixed_dofs
        constraints = NonlinearConstraintHandler(
            setup.assembler.num_dofs,
            fixed_dofs=fixed_dofs,
            prescribed_values=lambda factor: direct_prescribed_values(
                setup.model,
                fixed_dofs,
                factor,
                trial_config.twist_radians,
            ),
        )
    else:
        current_penalty = setup.constraints.penalty_constraints
        if current_penalty is None:
            raise RuntimeError(
                "penalty boundary enforcement has no penalty constraints")
        penalty = ULPenaltyConstraints(
            current_penalty.matrix,
            lambda factor: prescribed_values(
                setup.model,
                factor,
                trial_config.twist_radians,
            ),
            setup.alpha_pen,
        )
        constraints = NonlinearConstraintHandler(
            setup.assembler.num_dofs,
            penalty_constraints=penalty,
        )
    return replace(
        setup,
        config=trial_config,
        constraints=constraints,
    )


def run_trial(
        setup: TwistSetup,
        guess: np.ndarray,
        angle: float,
        trial_angle: float,
        options: LimitSearchOptions,
        trial_number: int,
        segment_solver: Callable,
        ) -> TrialAttempt:
    """Solve, validate, and record one proposed continuation step."""
    started = time.perf_counter()
    trial_setup = setup_trial_reference(setup, trial_angle)
    start_factor = angle / trial_angle
    target_factor = 1.0
    try:
        result = segment_solver(
            trial_setup, guess, start_factor, target_factor)
    except (RuntimeError, np.linalg.LinAlgError,
            FloatingPointError, OverflowError) as error:
        return TrialAttempt(_failed_trial_record(
            trial_number, angle, trial_angle, error,
            time.perf_counter() - started))
    try:
        diagnostics = validate_trial(
            trial_setup, result, target_factor, options)
    except TrialFailure as error:
        return TrialAttempt(_failed_trial_record(
            trial_number, angle, trial_angle, error,
            time.perf_counter() - started))
    except (RuntimeError, ValueError, np.linalg.LinAlgError,
            FloatingPointError, OverflowError) as error:
        wrapped = TrialFailure("state_validation", _failure_text(error))
        return TrialAttempt(_failed_trial_record(
            trial_number, angle, trial_angle, wrapped,
            time.perf_counter() - started))

    effort = newton_effort(result.iterations)
    last = result.iterations[-1]
    record = TrialRecord(
        trial=trial_number,
        start_angle_degrees=angle,
        target_angle_degrees=trial_angle,
        increment_degrees=trial_angle - angle,
        accepted=True,
        relative_residual=diagnostics.relative_residual,
        minimum_jacobian=diagnostics.minimum_jacobian,
        maximum_jacobian=diagnostics.maximum_jacobian,
        boundary_error_mm=diagnostics.boundary_error_mm,
        boundary_tolerance_mm=diagnostics.boundary_tolerance_mm,
        boundary_error_measure=diagnostics.boundary_error_measure,
        recovered_boundary_error_mm=diagnostics.recovered_boundary_error_mm,
        newton_iterations=int(last.iteration),
        newton_corrections=effort.corrections,
        minimum_line_search_step=effort.minimum_step_length,
        backtracked_corrections=effort.backtracks,
        elapsed_seconds=time.perf_counter() - started,
    )
    return TrialAttempt(record, result)


def search_method_limit(
        config: CaseConfig,
        options: LimitSearchOptions,
        segment_solver: Callable = solve_load_segment,
        ) -> LimitSearchResult:
    """Follow and refine one method's equilibrium path until limit failure."""
    setup = build_setup(config)
    history_reference_angle = float(np.degrees(config.twist_radians))
    displacement = np.zeros((setup.model.number_of_nodes, 3))
    angle, increment = 0.0, options.initial_increment_degrees
    previous_angle = None
    previous_displacement = None
    failed_increment = None
    states: list[LoadState] = []
    history: list[object] = []
    trials: list[TrialRecord] = []
    failure_angle = None
    started = time.perf_counter()

    while True:
        trial_angle = angle + increment
        guess = extrapolate_guess(
            angle, trial_angle, displacement,
            previous_angle, previous_displacement)
        terminal_log(
            f"[{config.method}:limit] trial {angle:.6f} -> "
            f"{trial_angle:.6f} deg (increment={trial_angle-angle:.6f})")
        attempt = run_trial(
            setup, guess, angle, trial_angle, options,
            len(trials) + 1, segment_solver)
        trials.append(attempt.record)

        if not attempt.record.accepted:
            failed_increment = attempt.record.increment_degrees
            if failed_increment <= (
                    options.minimum_increment_degrees * (1.0 + 1.0e-12)):
                failure_angle = trial_angle
                terminal_log(
                    f"[{config.method}:limit] rejected {trial_angle:.6f} deg "
                    f"at the minimum increment: category="
                    f"{attempt.record.failure_category}; {attempt.record.reason}")
                break
            increment = max(
                options.minimum_increment_degrees,
                failed_increment * options.failure_reduction)
            terminal_log(
                f"[{config.method}:limit] rejected {trial_angle:.6f} deg: "
                f"category={attempt.record.failure_category}; "
                f"{attempt.record.reason}; retry increment={increment:.6f} deg")
            continue

        result = attempt.result
        if result is None:  # Defensive invariant; cannot occur through run_trial.
            raise RuntimeError("accepted trial has no Newton result")
        previous_angle, previous_displacement = angle, displacement.copy()
        angle = trial_angle
        displacement = np.asarray(
            result.displacement_coefficients, dtype=float).copy()
        history.extend(replace(item, load_step=len(states) + 1)
                       for item in result.iterations)
        states.append(LoadState(
            angle / history_reference_angle,
            displacement.copy(), float(attempt.record.minimum_jacobian)))

        effort = NewtonEffort(
            attempt.record.newton_corrections,
            attempt.record.minimum_line_search_step,
            attempt.record.backtracked_corrections)
        difficulty, increment = next_accepted_increment(
            attempt.record.increment_degrees, effort, failed_increment, options)
        failed_increment = None
        attempt.record.step_difficulty = difficulty
        attempt.record.next_increment_degrees = increment
        terminal_log(
            f"[{config.method}:limit] accepted {angle:.6f} deg: "
            f"corrections={effort.corrections}, "
            f"alpha_min={effort.minimum_step_length:.6g}, "
            f"difficulty={difficulty}, next increment={increment:.6f} deg")

    final_failure = trials[-1] if failure_angle is not None else None
    return LimitSearchResult(
        method=config.method,
        status="limit_found",
        last_converged_angle_degrees=angle,
        first_failed_angle_degrees=failure_angle,
        angular_uncertainty_degrees=(
            None if failure_angle is None else failure_angle - angle),
        failure_category=(
            None if final_failure is None else final_failure.failure_category),
        failure_reason=(None if final_failure is None else final_failure.reason),
        accepted_steps=len(states),
        rejected_trials=sum(not item.accepted for item in trials),
        elapsed_seconds=time.perf_counter() - started,
        setup=setup,
        states=tuple(states),
        history=tuple(history),
        trials=tuple(trials),
    )


def prepare_output_folder(result: LimitSearchResult, output_root: Path) -> Path:
    config = result.setup.config
    folder = Path(output_root) / (
        f"{result.method}-UL-{config.mesh_path.stem}-"
        f"{result.setup.discretization.resolution_label}-"
        f"{config.boundary_enforcement}-limit-search")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_trial_history(result: LimitSearchResult, folder: Path) -> None:
    """Write Newton and continuation-trial diagnostics."""
    np.savetxt(folder / "nodes_mm.txt", result.setup.model.nodes)
    write_history(folder / "newton_history.csv", result.history)
    trial_rows = [asdict(item) for item in result.trials]
    trial_fields = list(trial_rows[0])
    with (folder / "limit_search_trials.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=trial_fields)
        writer.writeheader()
        writer.writerows(trial_rows)


def save_response_history(
        result: LimitSearchResult,
        options: LimitSearchOptions,
        folder: Path,
        ) -> None:
    """Recover and save accepted torque, field, and optional VTK histories."""
    factors = [0.0]
    displacements = [np.zeros_like(result.setup.model.nodes)]
    pressures = [np.zeros(result.setup.model.number_of_nodes)]
    stresses = [np.zeros((result.setup.model.number_of_nodes, 6))]
    response_rows = []
    for state in result.states:
        u_node, _, jacobian, stress, pressure, energy = recover_state(
            result.setup, state.coefficients)
        angle = float(np.degrees(
            result.setup.config.twist_radians)) * state.load_factor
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
        export_vtk_series(
            folder, float(np.degrees(result.setup.config.twist_radians)))


def build_limit_summary(
        result: LimitSearchResult,
        options: LimitSearchOptions,
        ) -> dict[str, object]:
    """Build reproducibility metadata without performing file I/O."""
    config = result.setup.config
    failure_counts: dict[str, int] = {}
    for record in result.trials:
        category = record.failure_category
        if category:
            failure_counts[category] = failure_counts.get(category, 0) + 1
    boundary_error_measure = (
        "direct_coefficient" if config.boundary_enforcement == "direct"
        else "reconstructed_displacement")
    return {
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
        "boundary_enforcement": config.boundary_enforcement,
        "boundary_error_measure": boundary_error_measure,
        "material": {
            "shear_modulus_mpa": config.shear_modulus,
            "bulk_modulus_mpa": config.bulk_modulus,
        },
        "horizon_factor": config.horizon_factor,
        "load_factor_reference_angle_degrees": float(
            np.degrees(config.twist_radians)),
        "penalty_factor": (
            config.penalty_factor
            if config.boundary_enforcement == "penalty" else None),
        "status": result.status,
        "last_converged_angle_degrees": result.last_converged_angle_degrees,
        "first_failed_angle_degrees": result.first_failed_angle_degrees,
        "angular_uncertainty_degrees": result.angular_uncertainty_degrees,
        "failure_category": result.failure_category,
        "failure_reason": result.failure_reason,
        "failure_counts": failure_counts,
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
            "boundary_error_measure": boundary_error_measure,
            "minimum_angular_increment_degrees": (
                options.minimum_increment_degrees),
        },
        "search_options": asdict(options),
        "adaptive_policy": {
            "easy_correction_limit": EASY_CORRECTIONS,
            "moderate_correction_limit": MODERATE_CORRECTIONS,
            "easy_minimum_step_length": EASY_MINIMUM_STEP,
            "moderate_minimum_step_length": MODERATE_MINIMUM_STEP,
            "difficult_step_factor": DIFFICULT_STEP_FACTOR,
        },
    }


def save_limit_result(
        result: LimitSearchResult,
        options: LimitSearchOptions,
        output_root: Path,
        ) -> Path:
    """Orchestrate all output for a completed numerical-limit search."""
    folder = prepare_output_folder(result, output_root)
    save_trial_history(result, folder)
    save_response_history(result, options, folder)
    summary = build_limit_summary(result, options)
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
        "failure_category": item.failure_category,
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
    parser.add_argument("--initial-angle-increment", type=float, default=0.25)
    parser.add_argument("--maximum-angle-increment", type=float, default=18.0)
    parser.add_argument("--minimum-angle-increment", type=float, default=0.25)
    parser.add_argument("--minimum-jacobian", type=float, default=1.0e-6)
    parser.add_argument("--boundary-absolute-tolerance", type=float, default=1.0e-4)
    parser.add_argument("--boundary-relative-tolerance", type=float, default=1.0e-3)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--residual-tolerance", type=float, default=RESIDUAL_TOLERANCE)
    parser.add_argument(
        "--boundary-enforcement", choices=BOUNDARY_ENFORCEMENTS,
        default=LIMIT_BOUNDARY_ENFORCEMENT,
        help=("direct checks prescribed coefficient DOFs; penalty checks "
              "reconstructed top/bottom displacement constraints"))
    parser.add_argument("--output-root", type=Path, default=LIMIT_OUTPUT_ROOT)
    parser.add_argument(
        "--write-vtu", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    arguments = argument_parser().parse_args()
    options = LimitSearchOptions(
        initial_increment_degrees=arguments.initial_angle_increment,
        maximum_increment_degrees=arguments.maximum_angle_increment,
        minimum_increment_degrees=arguments.minimum_angle_increment,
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
            twist_radians=np.radians(REFERENCE_ANGLE_DEGREES),
            shear_modulus=SHEAR_MODULUS,
            bulk_modulus=BULK_MODULUS,
            horizon_factor=HORIZON_FACTOR,
            stabilization_scale=STABILIZATION_SCALE,
            boundary_enforcement=arguments.boundary_enforcement,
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
            f"{result.first_failed_angle_degrees}, failure category="
            f"{result.failure_category}; results={folder}")
    csv_path, json_path = write_comparison(results, arguments.output_root)
    terminal_log(f"limit comparison: {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
