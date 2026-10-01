"""Finite torsion of a square bar using only the solver-independent src API.

Internal units are mm, N, and MPa. The bar occupies
``[-0.5, 0.5] x [-0.5, 0.5] x [0, 6]``. Its bottom face is fixed and its top
face follows a prescribed rotation about the z axis.

The computation follows the same layers as the full punch benchmark:

1. read a Gmsh mesh and create a typed ``ComputationalModel``;
2. evaluate RKPM values, gradients, and Hessians with ``RKPM3D``;
3. assemble the spatial residual with the explicit Taichi backend;
4. enforce direct coefficient or reconstructed penalty boundary values;
5. solve every Newton system with ``PardisoLinearSystemSolver``;
6. recover and export nodal and integration-point fields.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CASE_ROOT))

from approximation.meshfree import RKPM3D, RKPM3DOptions
from assemble import UpdatedLagrangianRKPMAssembler
from core import ComputationalModel, DirichletCondition
from data_io.vtk import validate_vtu, write_point_data_vtu_3d
from export_twist_vtk_series import export_vtk_series, save_load_step_fields
from integration import NodalIntegrationData
from materials import UpdatedLagrangianNeoHookean
from postprocessing import recover_field
from preprocessing import (
    MeshData,
    build_model,
    mesh_characteristic_spacing,
    nodal_integration_from_mesh,
)
from twist_geometry import read_twist_mesh, cartesian_metadata
from solvers import (
    NonlinearConstraintHandler,
    PardisoLinearSystemSolver,
    ULNewtonIteration,
    ULNewtonOptions,
    ULNewtonResidual,
    ULPenaltyConstraints,
    UpdatedLagrangianNewtonSolver,
    build_direct_dof_constraints,
    build_rkpm_dirichlet_constraints,
)


from twist_output import (
    stress_to_voigt, write_history, plot_surface_cloud, top_target_displacement,
    save_case_result as write_twist_result,
)

from twist_config import (
    LOWER, UPPER, MESH_FILES, METHODS,
    METHOD_MODES, TWIST_DEGREES, TWIST_RADIANS, SHEAR_MODULUS,
    BULK_MODULUS, HORIZON_FACTOR, STABILIZATION_SCALE, BOUNDARY_ENFORCEMENT,
    PENALTY_FACTOR, MAX_ITERATIONS, RESIDUAL_TOLERANCE, LINEAR_RESIDUAL_TOLERANCE,
    LINE_SEARCH_REDUCTION, MINIMUM_STEP_LENGTH, ARMIJO_COEFFICIENT, LOAD_STEPS,
    INITIAL_LOAD_INCREMENT, MAXIMUM_LOAD_INCREMENT, MINIMUM_LOAD_INCREMENT, TARGET_NEWTON_ITERATIONS,
    MINIMUM_LOAD_GROWTH, MAXIMUM_LOAD_GROWTH, LOAD_FAILURE_REDUCTION, LOAD_INCREMENT_GROWTH,
    HIGHER_TANGENT_STEP, ASSEMBLY_BACKEND, ASSEMBLY_THREADS, ASSEMBLY_CHUNK_SIZE,
    OUTPUT_ROOT, BOUNDARY_ENFORCEMENTS,
    TwistCaseConfig, argument_parser, config_from_namespace,
)

@dataclass(frozen=True)
class CaseConfig(TwistCaseConfig):
    """RKPM-specific controls added to the shared physical/solver inputs."""
    horizon_factor: float = HORIZON_FACTOR
    stabilization_scale: float = STABILIZATION_SCALE
    higher_tangent_step: float = HIGHER_TANGENT_STEP
    assembly_threads: int = ASSEMBLY_THREADS
    assembly_chunk_size: int = ASSEMBLY_CHUNK_SIZE

    def __post_init__(self):
        super().__post_init__()
        if any(not np.isfinite(v) or v <= 0 for v in
               (self.horizon_factor, self.higher_tangent_step)):
            raise ValueError("RKPM parameters must be positive and finite")
        if self.assembly_threads < 0 or self.assembly_chunk_size < 1:
            raise ValueError("invalid assembly threads or chunk size")


@dataclass(frozen=True)
class TwistDiscretization:
    """Gmsh geometry and nodal integration for the twist bar."""

    geometry: MeshData
    integration_points: np.ndarray
    integration: NodalIntegrationData
    particle_weights: np.ndarray
    spacing: np.ndarray
    axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    integration_axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    grid_indices: np.ndarray | None

    @property
    def grid_shape(self) -> tuple[int, int, int] | None:
        return (None if self.axes is None else
                tuple(len(axis) for axis in self.axes))

    @property
    def is_structured(self) -> bool:
        return self.grid_shape is not None

    @property
    def resolution_label(self) -> str:
        if self.grid_shape is None:
            return f"unstructured-{len(self.geometry.points)}nodes"
        return "x".join(map(str, self.grid_shape))


@dataclass(frozen=True)
class TwistSetup:
    """Load-independent objects reused throughout the rotation path."""

    config: CaseConfig
    horizon: float
    discretization: TwistDiscretization
    model: ComputationalModel
    approx_ip: object
    approx_node: object
    material: UpdatedLagrangianNeoHookean
    assembler: UpdatedLagrangianRKPMAssembler
    constraints: NonlinearConstraintHandler
    alpha_pen: float
    bottom_row_count: int


@dataclass(frozen=True)
class LoadState:
    """One accepted continuation state retained for history export."""

    load_factor: float
    coefficients: np.ndarray
    minimum_jacobian: float


@dataclass(frozen=True)
class CaseResult:
    """Primary fields and histories of one converged torsion calculation."""

    config: CaseConfig
    setup: TwistSetup
    u: np.ndarray
    u_node: np.ndarray
    u_ip: np.ndarray
    J: np.ndarray
    sigma: np.ndarray
    pressure: np.ndarray
    energy_density: np.ndarray
    history: tuple[ULNewtonIteration, ...]
    load_states: tuple[LoadState, ...]
    accepted_steps: int
    rejected_steps: int


def import_mesh(mesh_path: Path) -> TwistDiscretization:
    """Read a Cartesian or unstructured Gmsh mesh and derive nodal cells.

    Cartesian meshes retain their clipped box cells. For unstructured tet4 or
    hex8 meshes, a barycentric median-dual control volume is assembled around
    every node directly from the element topology.
    """
    geometry = read_twist_mesh(mesh_path)
    X = geometry.points
    axes, grid_indices = cartesian_metadata(X)
    is_structured = axes is not None
    differences = None if axes is None else tuple(np.diff(axis) for axis in axes)
    integration_axes = None
    if is_structured:
        spacing = np.array([np.max(delta) for delta in differences])
        cell_edges = tuple(np.concatenate((
            axis[:1], 0.5*(axis[:-1]+axis[1:]), axis[-1:],
        )) for axis in axes)
        integration_axes = tuple(
            0.5*(edges[:-1]+edges[1:]) for edges in cell_edges)
        cell_widths = tuple(np.diff(edges) for edges in cell_edges)
        widths = np.column_stack([
            cell_widths[component][grid_indices[:, component]]
            for component in range(3)
        ])
        integration_points = np.column_stack([
            integration_axes[component][grid_indices[:, component]]
            for component in range(3)
        ])
        second_moments = np.zeros((len(X), 3, 3))
        for component in range(3):
            second_moments[:, component, component] = (
                widths[:, component]**2/12.0)
        integration = NodalIntegrationData(
            indices=np.arange(len(X)), volumes=np.prod(widths, axis=1),
            first_moments=np.zeros_like(X),
            second_moments=second_moments,
            points=integration_points)
    else:
        node_centered = nodal_integration_from_mesh(geometry)
        offsets = node_centered.first_moments
        integration_points = X+offsets
        centered_second = (
            node_centered.second_moments
            - np.einsum("ni,nj->nij", offsets, offsets)
        )
        centered_second = 0.5*(
            centered_second+centered_second.swapaxes(1, 2))
        integration = NodalIntegrationData(
            indices=node_centered.indices,
            volumes=node_centered.volumes,
            first_moments=np.zeros_like(X),
            second_moments=centered_second,
            points=integration_points)
        characteristic = mesh_characteristic_spacing(geometry)
        spacing = np.full(3, characteristic)
        axes = None

    return TwistDiscretization(
        geometry=geometry,
        integration_points=integration_points,
        integration=integration,
        particle_weights=integration.volumes.copy(),
        spacing=spacing,
        axes=axes,
        integration_axes=integration_axes,
        grid_indices=grid_indices,
    )


def build_twist_model(
        config: CaseConfig,
        ) -> tuple[TwistDiscretization, ComputationalModel]:
    """Import the Gmsh discretization and build the computational model."""
    discretization = import_mesh(config.mesh_path)
    model = build_model(
        discretization.geometry,
        nodal_weights=discretization.particle_weights,
        integration_data=discretization.integration,
        boundary_conditions=(
            DirichletCondition("z_min", (0, 1, 2), 0.0),
            DirichletCondition("z_max", (0, 1, 2), 0.0),
        ),
        metadata={"case": "twist_updated_lagrangian"},
    )
    return discretization, model


def boundary_specs(model: ComputationalModel) -> list[tuple[int, int]]:
    """Return boundary rows in the same order as the src RKPM builder."""
    rows: list[tuple[int, int]] = []
    for condition in model.boundary_conditions:
        rows.extend(
            (int(node), component)
            for node in model.node_sets[condition.node_set]
            for component in condition.components
        )
    return rows


def prescribed_values(
        model: ComputationalModel,
        load_factor: float,
        twist_radians: float = TWIST_RADIANS,
        ) -> np.ndarray:
    """Return reconstructed boundary targets in model-condition row order."""
    bottom = model.node_sets["z_min"]
    return np.concatenate((
        np.zeros(3 * bottom.size),
        top_target_displacement(model, load_factor, twist_radians).ravel(),
    ))


def direct_prescribed_values(
        model: ComputationalModel,
        fixed_dofs: np.ndarray,
        load_factor: float,
        twist_radians: float = TWIST_RADIANS,
        ) -> np.ndarray:
    """Return direct coefficient targets in sorted fixed-DOF order."""
    values = np.zeros((model.number_of_nodes, 3))
    top = model.node_sets["z_max"]
    values[top] = top_target_displacement(
        model, load_factor, twist_radians)
    return values.ravel()[fixed_dofs]


def build_setup(config: CaseConfig) -> TwistSetup:
    """Construct the complete src computation graph for the torsion case."""
    discretization, model = build_twist_model(config)
    horizon = config.horizon_factor * float(np.max(discretization.spacing))
    rkpm = RKPM3D(RKPM3DOptions(horizon=horizon))
    approx_ip = rkpm.evaluate(model, discretization.integration_points)
    approx_node = rkpm.evaluate(model)
    material = UpdatedLagrangianNeoHookean(
        config.shear_modulus, config.bulk_modulus)
    stabilization_mode, method_scale = METHOD_MODES[config.method]
    assembler = UpdatedLagrangianRKPMAssembler(
        model,
        approx_ip,
        material,
        stabilization_mode=stabilization_mode,
        stabilization_scale=method_scale * config.stabilization_scale,
        higher_tangent_step=config.higher_tangent_step,
        assembly_backend=config.assembly_backend,
        assembly_threads=config.assembly_threads,
        assembly_chunk_size=config.assembly_chunk_size,
    )
    if config.boundary_enforcement == "direct":
        fixed = build_direct_dof_constraints(model, field_dimension=3)
        constraints = NonlinearConstraintHandler(
            assembler.num_dofs,
            fixed_dofs=fixed.dofs,
            prescribed_values=lambda factor: direct_prescribed_values(
                model, fixed.dofs, factor, config.twist_radians),
        )
        alpha_pen = 0.0
    else:
        linear_constraints = build_rkpm_dirichlet_constraints(
            model, approx_node, field_dimension=3)
        alpha_pen = (
            config.penalty_factor
            * config.bulk_modulus
            * float(np.max(discretization.spacing))
        )
        penalty = ULPenaltyConstraints(
            linear_constraints.matrix,
            lambda factor: prescribed_values(
                model, factor, config.twist_radians),
            alpha_pen,
        )
        constraints = NonlinearConstraintHandler(
            assembler.num_dofs, penalty_constraints=penalty)
    return TwistSetup(
        config=config,
        horizon=horizon,
        discretization=discretization,
        model=model,
        approx_ip=approx_ip,
        approx_node=approx_node,
        material=material,
        assembler=assembler,
        constraints=constraints,
        alpha_pen=alpha_pen,
        bottom_row_count=3 * model.node_sets["z_min"].size,
    )


def build_newton_options(config: CaseConfig) -> ULNewtonOptions:
    """Translate case controls into one adaptive Newton segment."""
    return ULNewtonOptions(
        load_steps=1,
        maximum_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
        line_search_reduction=config.line_search_reduction,
        minimum_step_length=config.minimum_step_length,
        armijo_coefficient=config.armijo_coefficient,
    )


def build_linear_solver(
        config: CaseConfig | None = None,
        ) -> PardisoLinearSystemSolver:
    """Create the mandatory sparse direct solver for the benchmark."""
    return PardisoLinearSystemSolver(
        residual_tolerance=(
            LINEAR_RESIDUAL_TOLERANCE
            if config is None else config.linear_residual_tolerance),
        thread_count=(0 if config is None else config.linear_solver_threads))


def format_newton_residual(
        method: str,
        twist_radians: float,
        item: ULNewtonResidual,
        ) -> str:
    """Format a residual before the potentially expensive tangent assembly."""
    degrees = np.degrees(twist_radians * item.load_factor)
    status = "converged" if item.converged else "assembling tangent"
    return (
        f"[{method}] theta={degrees:.6f} deg iter={item.iteration:02d} "
        f"|R|={item.residual_norm:.6e} rel={item.relative_residual:.6e} "
        f"J_min={item.minimum_jacobian:.8f} {status}"
    )


def terminal_log(message: str) -> None:
    os.write(2, (message + "\n").encode("utf-8"))


def solve_load_segment(
        setup: TwistSetup,
        displacement: np.ndarray,
        start_factor: float,
        stop_factor: float,
        ):
    """Solve one fixed rotation segment with src Newton and Pardiso."""
    zero_force = np.zeros(setup.assembler.num_dofs)
    solver = UpdatedLagrangianNewtonSolver(
        setup.assembler,
        zero_force,
        constraints=setup.constraints,
        linear_solver=build_linear_solver(setup.config),
        options=build_newton_options(setup.config),
        residual_callback=lambda item: terminal_log(format_newton_residual(
            setup.config.method, setup.config.twist_radians, item)),
    )
    return solver.solve(
        displacement,
        initial_load_factor=start_factor,
        final_load_factor=stop_factor,
    )


def continue_rotation(
        setup: TwistSetup,
        load_step_callback=None,
        ) -> tuple[
            np.ndarray,
            tuple[ULNewtonIteration, ...],
            tuple[LoadState, ...],
            int,
            int,
        ]:
    """Advance from zero to the target rotation with adaptive increments."""
    config = setup.config
    displacement = np.zeros((setup.model.number_of_nodes, 3))
    factor = 0.0
    increment = (
        config.initial_load_increment
        if config.initial_load_increment is not None
        else 1.0 / config.load_steps
    )
    history: list[ULNewtonIteration] = []
    states: list[LoadState] = []
    accepted = 0
    rejected = 0
    previous_displacement: np.ndarray | None = None
    previous_increment: float | None = None
    failed_increment: float | None = None
    while factor < 1.0 - 1.0e-14:
        target = min(1.0, factor + increment)
        attempted_increment = target-factor
        guess = displacement.copy()
        if (previous_displacement is not None
                and previous_increment is not None):
            ratio = attempted_increment/previous_increment
            guess = displacement + ratio * (displacement - previous_displacement)
        try:
            result = solve_load_segment(setup, guess, factor, target)
        except RuntimeError:
            failed_increment = attempted_increment
            increment = attempted_increment*config.load_failure_reduction
            rejected += 1
            if increment < config.minimum_load_increment:
                raise
            terminal_log(
                f"rejected lambda={target:.8f}; retry increment={increment:.3e}")
            continue
        accepted += 1
        previous_displacement = displacement.copy()
        previous_increment = attempted_increment
        displacement = result.displacement_coefficients
        history.extend(
            replace(item, load_step=accepted) for item in result.iterations)
        factor = target
        state = setup.assembler.assemble(displacement, need_tangent=False)
        states.append(LoadState(
            factor, displacement.copy(), state.minimum_jacobian))
        if load_step_callback is not None:
            load_step_callback(states[-1])
        newton_iterations = max(1, result.iterations[-1].iteration)
        growth = np.sqrt(
            config.target_newton_iterations/newton_iterations)
        growth = float(np.clip(
            growth, config.minimum_load_growth,
            config.maximum_load_growth))
        proposed_increment = growth*attempted_increment
        if failed_increment is not None:
            proposed_increment = min(proposed_increment, 0.8*failed_increment)
            failed_increment = None
        increment = float(np.clip(
            proposed_increment,
            config.minimum_load_increment,
            config.maximum_load_increment,
        ))
    return displacement, tuple(history), tuple(states), accepted, rejected


def recover_state(
        setup: TwistSetup,
        coefficients: np.ndarray,
        ) -> tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]:
    """Recover nodal/IP displacement, J, Cauchy stress, pressure, and energy."""
    u_node = recover_field(
        setup.approx_node.supports, setup.approx_node.values, coefficients)
    u_ip = recover_field(
        setup.approx_ip.supports, setup.approx_ip.values, coefficients)
    count = len(setup.approx_ip.supports)
    jacobian = np.empty(count)
    stress = np.empty((count, 3, 3))
    energy = np.empty(count)
    identity = np.eye(3)
    for ip, (support, gradient) in enumerate(zip(
            setup.approx_ip.supports, setup.approx_ip.gradients)):
        deformation = identity + coefficients[support].T @ gradient
        response = setup.material.evaluate(deformation)
        jacobian[ip] = response.jacobian
        stress[ip] = response.cauchy
        energy[ip] = response.energy
    pressure = -np.trace(stress, axis1=1, axis2=2) / 3.0
    return u_node, u_ip, jacobian, stress, pressure, energy


def run_case(config: CaseConfig, setup: TwistSetup | None = None) -> CaseResult:
    """Build, solve, recover, and package one torsion calculation."""
    setup = build_setup(config) if setup is None else setup
    coefficients, history, states, accepted, rejected = continue_rotation(setup)
    u_node, u_ip, jacobian, stress, pressure, energy = recover_state(
        setup, coefficients)
    return CaseResult(
        config=config,
        setup=setup,
        u=coefficients,
        u_node=u_node,
        u_ip=u_ip,
        J=jacobian,
        sigma=stress,
        pressure=pressure,
        energy_density=energy,
        history=history,
        load_states=states,
        accepted_steps=accepted,
        rejected_steps=rejected,
    )


def project_ip_field(setup: TwistSetup, values: np.ndarray) -> np.ndarray:
    """Project an integration field to the corresponding mesh nodes."""
    values = np.asarray(values, dtype=float)
    shape = setup.discretization.grid_shape
    if shape is None:
        if values.shape[0] != setup.model.number_of_nodes:
            raise ValueError("unstructured integration field must align with nodes")
        return values.copy()
    grid = np.empty(shape + values.shape[1:])
    grid_indices = setup.discretization.grid_indices
    axes = setup.discretization.integration_axes
    if grid_indices is None or axes is None:
        raise RuntimeError("structured mesh metadata is incomplete")
    grid[tuple(grid_indices.T)] = values
    interpolator = RegularGridInterpolator(axes, grid, bounds_error=True)
    points = setup.model.nodes.copy()
    for component, axis in enumerate(axes):
        points[:, component] = np.clip(
            points[:, component], axis[0], axis[-1])
    return np.asarray(interpolator(points), dtype=float)


def constraint_reactions(
        setup: TwistSetup,
        coefficients: np.ndarray,
        load_factor: float,
        assembly=None,
    ) -> np.ndarray:
    """Return physical boundary reactions in constraint-row order."""
    penalty = setup.constraints.penalty_constraints
    if penalty is None:
        state = (setup.assembler.assemble(coefficients, need_tangent=False)
                 if assembly is None else assembly)
        return -np.asarray(
            state.residual[setup.constraints.fixed_dofs], dtype=float)
    error = penalty.matrix @ coefficients.ravel() - penalty.target(load_factor)
    return setup.alpha_pen * np.asarray(error).reshape(-1)


def reaction_torque(
        setup: TwistSetup,
        coefficients: np.ndarray,
        load_factor: float,
        u_node: np.ndarray | None = None,
        assembly=None,
        ) -> float:
    """Compute top-clamp torque about the current z axis."""
    if u_node is None:
        u_node = recover_field(
            setup.approx_node.supports,
            setup.approx_node.values,
            coefficients,
        )
    top = setup.model.node_sets["z_max"]
    current = setup.model.nodes[top] + u_node[top]
    reaction = constraint_reactions(
        setup, coefficients, load_factor, assembly)[setup.bottom_row_count:].reshape(-1, 3)
    return float(np.sum(
        current[:, 0] * reaction[:, 1]
        - current[:, 1] * reaction[:, 0]
    ))


def save_case_result(result: CaseResult, output_root: Path | None = None) -> Path:
    """Export RKPM fields using the common twist result writer."""
    def measure(setup, coefficients, factor):
        assembly = setup.assembler.assemble(coefficients, need_tangent=False)
        return reaction_torque(setup, coefficients, factor, assembly=assembly), assembly.strain_energy

    return write_twist_result(
        result, output_root, recover=recover_state, project=project_ip_field,
        measure=measure,
        integration_points=result.setup.discretization.integration_points,
        integration_weights=result.setup.discretization.integration.volumes,
        metadata={
            "stabilization_mode": METHOD_MODES[result.config.method][0],
            "stabilization_scale": METHOD_MODES[result.config.method][1]*result.config.stabilization_scale,
            "integration_partition_error": result.setup.approx_ip.diagnostics.partition,
            "integration_linear_reproduction_error": result.setup.approx_ip.diagnostics.linear,
            "integration_gradient_reproduction_error": result.setup.approx_ip.diagnostics.gradient,
            "maximum_integration_moment_condition": float(np.max(result.setup.approx_ip.moment_condition)),
        })

def save_case_failure(config: CaseConfig, error: BaseException) -> Path:
    """Persist enough context to diagnose one failed batch entry."""
    folder = config.output_root / (
        f"FAILED-{config.method}-{config.mesh_path.stem}-"
        f"{np.degrees(config.twist_radians):g}deg-"
        f"{config.boundary_enforcement}")
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "failed",
        "method": config.method,
        "mesh": str(config.mesh_path),
        "twist_angle_degrees": float(np.degrees(config.twist_radians)),
        "boundary_enforcement": config.boundary_enforcement,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
    }
    (folder / "failure.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return folder


def config_from_arguments(
        arguments: argparse.Namespace,
        mesh_path: Path | None = None,
        method: str | None = None,
        ) -> CaseConfig:
    selected_mesh = (
        mesh_path if mesh_path is not None
        else (arguments.mesh if arguments.mesh is not None else MESH_FILES[0]))
    selected_method = (
        method if method is not None
        else (arguments.method
              if arguments.method not in (None, "all") else METHODS[0]))
    return config_from_namespace(
        CaseConfig, arguments, mesh_path=selected_mesh, method=selected_method)


def selected_methods(arguments: argparse.Namespace) -> tuple[str, ...]:
    """Return the configured method batch or one command-line override."""
    return (METHODS if arguments.method in (None, "all")
            else (arguments.method,))


def selected_meshes(arguments: argparse.Namespace) -> tuple[Path, ...]:
    """Return the configured mesh batch or one command-line override."""
    return MESH_FILES if arguments.mesh is None else (arguments.mesh,)


def main() -> None:
    arguments = argument_parser().parse_args()
    methods = selected_methods(arguments)
    meshes = selected_meshes(arguments)
    terminal_log(
        "Starting 3-D square-bar torsion "
        f"({len(meshes)} mesh, {len(methods)} method, "
        f"boundary={arguments.boundary_enforcement}, "
        "linear_solver=Pardiso)")
    for mesh_path in meshes:
        for method in methods:
            config = config_from_arguments(
                arguments, mesh_path=mesh_path, method=method)
            started = time.perf_counter()
            terminal_log(
                f"[{method}] reading mesh and building RKPM data: "
                f"msh={config.mesh_path.name} ({config.mesh_path}); "
                f"horizon_factor={config.horizon_factor:g}")
            try:
                setup = build_setup(config)
                terminal_log(
                    f"[{method}] setup ready: "
                    f"msh={setup.config.mesh_path.name}, "
                    f"horizon={setup.horizon:.6f} mm, "
                    f"nodes={setup.model.number_of_nodes}, "
                    f"mesh={setup.discretization.resolution_label}, "
                    f"dofs={setup.assembler.num_dofs}, "
                    f"backend={setup.assembler.assembly_backend_used}")
                result = run_case(config, setup)
                folder = save_case_result(result)
            except Exception as error:
                folder = save_case_failure(config, error)
                terminal_log(
                    f"[{method}] failed after "
                    f"{time.perf_counter() - started:.3f} s: {error}; "
                    f"diagnostics={folder}")
                continue
            terminal_log(
                f"[{method}] completed in "
                f"{time.perf_counter() - started:.3f} s; "
                f"J_min={np.min(result.J):.8f}; results={folder}")


if __name__ == "__main__":
    main()
