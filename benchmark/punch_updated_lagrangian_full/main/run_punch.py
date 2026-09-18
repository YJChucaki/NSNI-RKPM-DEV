"""Research entry point for the full 3-D updated-Lagrangian punch problem.

Internal units are mm, N, and MPa.  Researchers normally edit only the
``RESEARCHER INPUT`` block below.  The computation then follows the mechanics
workflow explicitly:

1. import the mesh and construct nodal integration and RKPM approximations;
2. define material, essential constraints, and the unit pressure load;
3. solve ``R(u, λ) = f_int(u) - λ f_ext = 0`` along an adaptive load path;
4. recover displacement, ``J = det(F)``, Cauchy stress, and pressure;
5. write reproducible field, history, visualization, and summary files.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from assemble import (
    UpdatedLagrangianRKPMAssembler,
    assemble_direct_vector_load,
    assemble_vector_load,
)
from core import ComputationalModel, DirichletCondition
from import_punch import (
    NewtonControl,
    PunchBoundaryConditions,
    PunchImportedModel,
    PunchInput,
    PunchSetup,
    SolveResult,
    import_punch,
)
from output_punch import (
    CaseResult,
    case_result_name,
    make_load_step_exporter,
    recover_case_result,
    save_case_failure,
    save_case_result,
    write_load_step_pvd,
)
from solvers import (
    PardisoLinearSystemSolver,
    NonlinearConstraintHandler,
    ULPenaltyConstraints,
    ULNewtonIteration,
    ULNewtonConvergenceError,
    ULNewtonOptions,
    ULNewtonResidual,
    ULNewtonResult,
    UpdatedLagrangianNewtonSolver,
    build_direct_dof_constraints,
    build_rkpm_dirichlet_constraints,
)


ResidualCallback = Callable[[ULNewtonResidual], None]
AcceptedStepCallback = Callable[[np.ndarray, float, int], None]


# ============================================================
# RESEARCHER INPUT
# Modify this block to define the numerical experiment.  Code below the next
# separator implements the workflow and normally does not need editing.
# ============================================================

# Study matrix and pressure path (MPa).
MESH_FILES = (
    CASE_ROOT / "msh" / "punch_tet4_uniform_33.msh",
)
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
PRESSURE_MILESTONES = (80.0, 160.0, 240.0, 320.0)
TARGET_PRESSURE = max(PRESSURE_MILESTONES)

# Displacement components used by the declarations below.
UX, UY, UZ = 0, 1, 2

# Essential displacement boundary conditions.
# Format: DirichletCondition("Gmsh/node-set name", constrained components, value)
DISPLACEMENT_BOUNDARIES = (
    DirichletCondition("z_min", (UZ,), 0.0),
    DirichletCondition("z_max", (UX, UY), 0.0),
)

# Essential-boundary enforcement and pressure-load declaration.
BOUNDARY_CONDITIONS = PunchBoundaryConditions(
    displacement=DISPLACEMENT_BOUNDARIES,
    enforcement="direct",
    penalty_factor=1.0e5,
    pressure_node_set="z_max",
    pressure_direction=(0.0, 0.0, -1.0),
    pressure_patch_min=(-0.5, -0.5),
    pressure_patch_max=(0.5, 0.5),
    load_application="rkpm",
)

# Compressible Neo-Hookean material parameters (MPa).
MU = 80.194
KAPPA = 400889.806

# RKPM support and stabilization controls.
HORIZON_FACTOR = 1.6
STABILIZATION_SCALE = 1.0

# Residual/tangent assembly backend.
HIGHER_TANGENT_STEP = 1.0e-6
ASSEMBLY_BACKEND = "taichi_cpu"
ASSEMBLY_THREADS = 50
ASSEMBLY_CHUNK_SIZE = 64

# Newton, line search, and adaptive load continuation.
NEWTON = NewtonControl(
    maximum_iterations=11,
    residual_tolerance=1.0e-8,
    linear_residual_tolerance=1.0e-9,
    line_search_reduction=0.5,
    minimum_step_length=1.0e-7,
    armijo_coefficient=1.0e-4,
    nominal_load_steps=30,
    initial_load_increment=None,
    maximum_load_increment=0.1,
    minimum_load_increment=1.0e-8,
    target_newton_iterations=8,
    minimum_load_growth=0.75,
    maximum_load_growth=1.50,
    load_failure_reduction=0.5,
)

# Reproducible output.
OUTPUT_ROOT = CASE_ROOT / "result" / "julia_style_architecture"
EXPORT_LOAD_STEPS = True


# ============================================================
# BOUNDARY CONDITIONS AND EXTERNAL PRESSURE
# Definitions are above; construction and application happen here.
# ============================================================


def apply_displacement_boundary_conditions(
        imported: PunchImportedModel,
        boundary: PunchBoundaryConditions,
        ) -> tuple[ComputationalModel, NonlinearConstraintHandler, float]:
    """Attach declared displacement conditions and build their enforcement."""
    required_node_sets = {
        condition.node_set for condition in boundary.displacement}
    required_node_sets.add(boundary.pressure_node_set)
    missing_node_sets = required_node_sets.difference(
        imported.model.node_sets)
    if missing_node_sets:
        available = ", ".join(sorted(imported.model.node_sets))
        missing = ", ".join(sorted(missing_node_sets))
        raise ValueError(
            f"mesh is missing required boundary node sets: {missing}; "
            f"available sets: {available}")

    model = replace(
        imported.model,
        boundary_conditions=boundary.displacement,
    )
    n_dof = 3 * model.number_of_nodes
    if boundary.enforcement == "direct":
        fixed = build_direct_dof_constraints(model, field_dimension=3)
        constraints = NonlinearConstraintHandler(
            n_dof,
            fixed_dofs=fixed.dofs,
            prescribed_values=fixed.values,
        )
        return model, constraints, 0.0

    reconstructed = build_rkpm_dirichlet_constraints(
        model, imported.approx_node, field_dimension=3)
    h = float(np.min(imported.disc.spacing))
    penalty_parameter = boundary.penalty_factor * imported.case.κ * h
    penalty = ULPenaltyConstraints(
        reconstructed.matrix,
        reconstructed.values,
        penalty_parameter,
    )
    constraints = NonlinearConstraintHandler(
        n_dof, penalty_constraints=penalty)
    return model, constraints, penalty_parameter


def assemble_unit_pressure_load(
        imported: PunchImportedModel,
        model: ComputationalModel,
        boundary: PunchBoundaryConditions,
        ) -> tuple[np.ndarray, np.ndarray, float]:
    """Assemble the declared unit pressure on its named boundary patch."""
    X = model.nodes
    h = imported.disc.spacing
    patch_min = np.asarray(boundary.pressure_patch_min, dtype=float)
    patch_max = np.asarray(boundary.pressure_patch_max, dtype=float)
    pressure_direction = np.asarray(boundary.pressure_direction, dtype=float)
    nodal_area = np.zeros(model.number_of_nodes)
    unit_traction = np.zeros((model.number_of_nodes, 3))
    for node in model.node_sets[boundary.pressure_node_set]:
        x, y = X[node, :2]
        patch_width_x = max(
            0.0,
            min(x + 0.5 * h[0], patch_max[0])
            - max(x - 0.5 * h[0], patch_min[0]),
        )
        patch_width_y = max(
            0.0,
            min(y + 0.5 * h[1], patch_max[1])
            - max(y - 0.5 * h[1], patch_min[1]),
        )
        nodal_area[node] = patch_width_x * patch_width_y
        unit_traction[node] = pressure_direction

    loaded_nodes = np.flatnonzero(nodal_area > 0.0)
    if boundary.load_application == "direct":
        unit_force = assemble_direct_vector_load(
            model.number_of_nodes,
            3,
            nodal_area,
            unit_traction,
            loaded_nodes,
        )
    else:
        unit_force = assemble_vector_load(
            model.number_of_nodes,
            3,
            imported.approx_node.supports,
            imported.approx_node.values,
            nodal_area,
            unit_traction,
            loaded_nodes,
        )
    return unit_force, loaded_nodes, float(np.sum(nodal_area))


def apply_boundary_conditions_and_loads(
        imported: PunchImportedModel,
        boundary: PunchBoundaryConditions,
        ) -> PunchSetup:
    """Create the solver-ready problem from imported groups and BC declarations."""
    model, constraints, penalty_parameter = (
        apply_displacement_boundary_conditions(imported, boundary))
    unit_force, loaded_nodes, loaded_area = assemble_unit_pressure_load(
        imported, model, boundary)
    case = imported.case
    assembler = UpdatedLagrangianRKPMAssembler(
        model,
        imported.approx_ip,
        imported.material,
        stabilization_mode=imported.stabilization_mode,
        stabilization_scale=imported.stabilization_scale,
        higher_tangent_step=case.higher_tangent_step,
        assembly_backend=case.assembly_backend,
        assembly_threads=case.assembly_threads,
        assembly_chunk_size=case.assembly_chunk_size,
    )
    return PunchSetup(
        case=case,
        boundary=boundary,
        disc=imported.disc,
        model=model,
        approx_ip=imported.approx_ip,
        approx_node=imported.approx_node,
        material=imported.material,
        assembler=assembler,
        constraints=constraints,
        f_unit=unit_force,
        loaded_nodes=loaded_nodes,
        loaded_area=loaded_area,
        alpha_pen=penalty_parameter,
        stabilization_mode=imported.stabilization_mode,
        stabilization_scale=imported.stabilization_scale,
    )


# ============================================================
# NONLINEAR EQUILIBRIUM AND ADAPTIVE LOAD PATH
# ============================================================


def build_newton_options(control: NewtonControl) -> ULNewtonOptions:
    """Translate case-level controls into the solver's explicit options."""
    return ULNewtonOptions(
        load_steps=1,
        maximum_iterations=control.maximum_iterations,
        residual_tolerance=control.residual_tolerance,
        line_search_reduction=control.line_search_reduction,
        minimum_step_length=control.minimum_step_length,
        armijo_coefficient=control.armijo_coefficient,
    )


def solve_equilibrium_increment(
        setup: PunchSetup,
        displacement: np.ndarray,
        reference_pressure: float,
        λ_start: float,
        λ_stop: float,
        control: NewtonControl,
        residual_callback: ResidualCallback | None = None,
        ) -> ULNewtonResult:
    """Solve equilibrium for one increment ``(u_n, λ_n) -> (u_n+1, λ_n+1)``."""
    reference_external_force = reference_pressure * setup.f_unit
    linear_solver = PardisoLinearSystemSolver(
        residual_tolerance=control.linear_residual_tolerance)
    newton_solver = UpdatedLagrangianNewtonSolver(
        setup.assembler,
        reference_external_force,
        constraints=setup.constraints,
        linear_solver=linear_solver,
        options=build_newton_options(control),
        residual_callback=residual_callback,
    )
    return newton_solver.solve(
        displacement,
        initial_load_factor=λ_start,
        final_load_factor=λ_stop,
    )


def solve_adaptive_load_path(
        setup: PunchSetup,
        reference_pressure: float,
        λ_start: float,
        λ_stop: float,
        control: NewtonControl,
        u_start: np.ndarray | None = None,
        residual_callback: ResidualCallback | None = None,
        accepted_step_callback: AcceptedStepCallback | None = None,
        required_load_factors: Iterable[float] = (),
        ) -> tuple[np.ndarray, tuple[ULNewtonIteration, ...], int, int]:
    """Advance a pressure path by adaptive calls to the Newton solver."""
    u = (np.zeros((setup.model.number_of_nodes, 3))
         if u_start is None else np.asarray(u_start, dtype=float).copy())
    λ = float(λ_start)
    if control.initial_load_increment is None:
        Δλ = min(
            (λ_stop - λ) / control.nominal_load_steps,
            0.05 * setup.case.μ / setup.case.κ,
        )
    else:
        Δλ = min(float(control.initial_load_increment), λ_stop - λ)

    history: list[ULNewtonIteration] = []
    accepted_steps = 0
    rejected_steps = 0
    failed_increment = None
    previous_u = None
    previous_increment = None
    milestones = sorted(
        factor for factor in required_load_factors
        if λ < factor < λ_stop - 1.0e-14)

    while λ < λ_stop - 1.0e-14:
        # 1. Construct trial load step.
        λ_trial = min(λ + Δλ, λ_stop)
        if milestones:
            λ_trial = min(λ_trial, milestones[0])
        attempted_increment = λ_trial - λ

        # 2. Displacement predictor.
        trial_u = u
        if previous_u is not None and previous_increment is not None:
            ratio = attempted_increment / previous_increment
            trial_u = u + ratio * (u - previous_u)

        # 3. Trial Newton solve.
        try:
            solution = solve_equilibrium_increment(
                setup,
                trial_u,
                reference_pressure,
                λ,
                λ_trial,
                control,
                residual_callback,
            )
        except ULNewtonConvergenceError:
            # 4a. Reject and reduce the increment that actually failed.
            failed_increment = attempted_increment
            Δλ = attempted_increment * control.load_failure_reduction
            rejected_steps += 1
            if Δλ < control.minimum_load_increment:
                raise
            continue

        # 4b. Accept converged load step.
        accepted_steps += 1
        previous_u = u
        previous_increment = attempted_increment
        u = solution.displacement_coefficients
        history.extend(
            replace(item, load_step=accepted_steps)
            for item in solution.iterations)
        λ = λ_trial
        if milestones and abs(λ - milestones[0]) <= 1.0e-14:
            milestones.pop(0)
        if accepted_step_callback is not None:
            accepted_step_callback(u, λ, accepted_steps)

        # 5. Adaptive growth from the Newton iteration count.
        newton_iterations = max(1, solution.iterations[-1].iteration)
        growth = np.sqrt(
            control.target_newton_iterations / newton_iterations)
        growth = float(np.clip(
            growth,
            control.minimum_load_growth,
            control.maximum_load_growth,
        ))
        proposed_increment = growth * attempted_increment

        # 6. One-shot protection after crossing a failed increment.
        if failed_increment is not None:
            proposed_increment = min(
                proposed_increment, 0.8 * failed_increment)
            failed_increment = None

        # 7. Set the next increment.
        Δλ = min(control.maximum_load_increment, proposed_increment)

    return u, tuple(history), accepted_steps, rejected_steps


def solve_punch(
        setup: PunchSetup,
        pressure: float,
        control: NewtonControl,
        initial_pressure: float = 0.0,
        reference_pressure: float | None = None,
        required_pressures: Iterable[float] = (),
        u_start: np.ndarray | None = None,
        residual_callback: ResidualCallback | None = None,
        accepted_step_callback: AcceptedStepCallback | None = None,
        ) -> SolveResult:
    """Solve ``R(u, λ)=0`` over one adaptive Punch3D pressure path."""
    pressure_reference = (
        float(pressure)
        if reference_pressure is None
        else float(reference_pressure))
    if not np.isfinite(pressure_reference) or pressure_reference <= 0.0:
        raise ValueError("reference_pressure must be positive and finite")

    λ_start = float(initial_pressure) / pressure_reference
    λ_stop = float(pressure) / pressure_reference
    if not 0.0 <= λ_start < λ_stop <= 1.0:
        raise ValueError(
            "pressures must satisfy "
            "0 <= initial_pressure < pressure <= reference_pressure")
    required_load_factors = (
        float(required_pressure) / pressure_reference
        for required_pressure in required_pressures)
    (
        displacement,
        history,
        accepted_steps,
        rejected_steps,
    ) = solve_adaptive_load_path(
        setup,
        pressure_reference,
        λ_start,
        λ_stop,
        control,
        u_start=u_start,
        residual_callback=residual_callback,
        accepted_step_callback=accepted_step_callback,
        required_load_factors=required_load_factors,
    )
    return SolveResult(
        displacement=displacement,
        history=history,
        accepted_steps=accepted_steps,
        rejected_steps=rejected_steps,
        reference_pressure_mpa=pressure_reference,
        initial_load_factor=λ_start,
        final_load_factor=λ_stop,
        control=control,
    )


# ============================================================
# RESEARCH WORKFLOW: IMPORT -> SOLVE -> RECOVER -> OUTPUT
# ============================================================


def terminal_log(message: str) -> None:
    """Write directly to the terminal, bypassing IDE stream wrappers."""
    os.write(2, (message + "\n").encode("utf-8"))


def make_residual_logger(
        method: str,
        reference_pressure: float,
        ) -> ResidualCallback:
    """Create a compact terminal logger for Newton residual events."""
    def log_residual(item) -> None:
        pressure = reference_pressure * item.load_factor
        status = "converged" if item.converged else "assembling tangent"
        terminal_log(
            f"[{method}] p={pressure:.6f} MPa iter={item.iteration:02d} "
            f"|R|={item.residual_norm:.6e} "
            f"rel={item.relative_residual:.6e} "
            f"J_min={item.minimum_jacobian:.8f} {status}")

    return log_residual


def log_case_setup(
        setup: PunchSetup,
        target_pressure: float,
        control: NewtonControl,
        ) -> None:
    """Report the physical model and numerical controls before solving."""
    case = setup.case
    boundary = setup.boundary
    nx, ny, nz = setup.disc.grid_shape
    poisson_ratio = (
        (3.0 * case.κ - 2.0 * case.μ)
        / (2.0 * (3.0 * case.κ + case.μ)))
    displacement_conditions = "; ".join(
        f"{condition.node_set}: "
        + ",".join(("u_x", "u_y", "u_z")[component]
                   for component in condition.components)
        + f"={np.asarray(condition.values).tolist()}"
        for condition in boundary.displacement)
    terminal_log(
        f"[{case.method}] model: mesh={case.mesh_path.name}, "
        f"grid={nx}x{ny}x{nz}, nodes={setup.model.number_of_nodes}, "
        f"dofs={setup.assembler.num_dofs}")
    terminal_log(
        f"[{case.method}] mechanics: μ={case.μ:g} MPa, κ={case.κ:g} MPa, "
        f"ν={poisson_ratio:.8f}, target_pressure={target_pressure:g} MPa, "
        f"loaded_area={setup.loaded_area:g} mm²")
    terminal_log(
        f"[{case.method}] boundaries: {displacement_conditions}; "
        f"pressure={boundary.pressure_node_set}, "
        f"direction={boundary.pressure_direction}")
    terminal_log(
        f"[{case.method}] numerics: stabilization={setup.stabilization_mode}, "
        f"boundary={boundary.enforcement}, "
        f"load={boundary.load_application}, "
        f"assembly={setup.assembler.assembly_backend_used}, "
        f"Newton(max_iter={control.maximum_iterations}, "
        f"rtol={control.residual_tolerance:g}), linear=Pardiso")


def build_case_input(mesh_path: Path, method: str) -> PunchInput:
    """Collect the pressure-independent inputs for one case."""
    return PunchInput(
        mesh_path=mesh_path,
        method=method,
        μ=MU,
        κ=KAPPA,
        horizon_factor=HORIZON_FACTOR,
        stabilization_scale=STABILIZATION_SCALE,
        higher_tangent_step=HIGHER_TANGENT_STEP,
        assembly_backend=ASSEMBLY_BACKEND,
        assembly_threads=ASSEMBLY_THREADS,
        assembly_chunk_size=ASSEMBLY_CHUNK_SIZE,
    )


def run_one_case(
        case: PunchInput,
        boundary_conditions: PunchBoundaryConditions,
        *,
        pressure: float,
        control: NewtonControl,
        output_root: Path,
        export_load_steps: bool,
        required_pressures: Iterable[float] = (),
        ) -> tuple[CaseResult, Path]:
    """Import, solve, recover, and save one defined Punch3D case."""
    # 1. Import mesh and construct the pressure-independent discrete model.
    terminal_log(
        f"[{case.method}] importing and preprocessing {case.mesh_path.name}")
    imported = import_punch(case)

    # 2. Apply the researcher-declared displacement and force boundaries.
    setup = apply_boundary_conditions_and_loads(
        imported, boundary_conditions)
    log_case_setup(setup, pressure, control)

    # 3. Prepare diagnostics and accepted-load-step output callbacks.
    result_folder = output_root / case_result_name(setup, pressure)
    load_step_folder = result_folder / "load_steps"
    if export_load_steps:
        step_exporter, exported_steps = make_load_step_exporter(
            setup, pressure, load_step_folder)
    else:
        step_exporter, exported_steps = None, []
    residual_logger = make_residual_logger(case.method, pressure)

    # 4. Solve nonlinear equilibrium along the adaptive pressure path.
    solution = solve_punch(
        setup,
        pressure,
        control,
        reference_pressure=pressure,
        required_pressures=required_pressures,
        residual_callback=residual_logger,
        accepted_step_callback=step_exporter,
    )

    # 5. Recover physical displacement, volume ratio, stress, and pressure.
    result = recover_case_result(setup, solution)

    # 6. Save the converged fields and reproducibility metadata.
    if export_load_steps:
        write_load_step_pvd(load_step_folder, exported_steps)
    folder = save_case_result(result, output_root)
    return result, folder


def main() -> int:
    """Run every selected mesh/method combination."""
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    failures = 0
    terminal_log(
        "Starting 3-D updated-Lagrangian punch analysis "
        f"({len(MESH_FILES)} mesh, {len(METHODS)} method, "
        f"load={BOUNDARY_CONDITIONS.load_application}, "
        "linear_solver=Pardiso)")
    for mesh_path in MESH_FILES:
        for method in METHODS:
            started = time.perf_counter()
            case = build_case_input(mesh_path, method)
            try:
                result, folder = run_one_case(
                    case,
                    BOUNDARY_CONDITIONS,
                    pressure=TARGET_PRESSURE,
                    control=NEWTON,
                    output_root=OUTPUT_ROOT,
                    export_load_steps=EXPORT_LOAD_STEPS,
                    required_pressures=PRESSURE_MILESTONES,
                )
                terminal_log(
                    f"{method} {mesh_path.name} p={TARGET_PRESSURE:g} MPa: "
                    f"compression={result.compression_percent:.6f}% "
                    f"J_min={np.min(result.J):.8f} -> {folder}")
                terminal_log(
                    f"completed {method} {mesh_path.name} in "
                    f"{time.perf_counter() - started:.3f} s")
            except Exception as error:
                failures += 1
                folder = save_case_failure(
                    case, BOUNDARY_CONDITIONS, TARGET_PRESSURE,
                    OUTPUT_ROOT, error)
                terminal_log(
                    f"FAILED {method} {mesh_path.name} after "
                    f"{time.perf_counter() - started:.3f} s: "
                    f"{error} -> {folder}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
