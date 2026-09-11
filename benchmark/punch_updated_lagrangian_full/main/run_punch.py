"""Full 3-D punch benchmark using only the solver-independent ``src`` API.

Internal units are mm, N, and MPa. The reference body is
``[-1,1] × [-1,1] × [-0.5,0.5]``. A pressure ``p`` acts in ``-z`` on the
top patch ``[-0.5,0.5] × [-0.5,0.5]``.

The computational sequence mirrors the governing equations:

1. build ``X_I``, centered cells ``(x_I, V_I, M_I)`` and the typed model;
2. evaluate ``φ_I``, ``grad_φ_I`` and ``hess_φ_I`` with ``RKPM3D``;
3. assemble ``R(u,λ) = f_int(u) - λ f_ext`` and ``K_T = ∂R/∂u``;
4. solve ``K_ff Δu_f = -R_f`` by the src Newton solver;
5. recover ``F``, ``J``, ``σ`` and pressure ``-tr(σ)/3``.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

if __name__ == "__main__":
    os.write(2, b"[punch] Python process started; loading solver modules...\n")

import numpy as np
from scipy.interpolate import RegularGridInterpolator

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT/"src"))

from approximation.meshfree import RKPM3D, RKPM3DOptions
from assemble import (
    UpdatedLagrangianRKPMAssembler,
    assemble_direct_vector_load,
    assemble_vector_load,
)
from core import ComputationalModel, DirichletCondition
from data_io.vtk import validate_vtu, write_point_data_vtu_3d
from integration import NodalIntegrationData
from materials import UpdatedLagrangianPunchNeoHookean
from postprocessing import recover_field
from preprocessing import (
    MeshData,
    build_model,
)
from preprocessing.readers import read_msh
from solvers import (
    PardisoLinearSystemSolver,
    NonlinearConstraintHandler,
    ULArcLengthIteration,
    ULArcLengthOptions,
    ULNewtonIteration,
    ULNewtonOptions,
    ULNewtonResidual,
    ULNewtonResult,
    ULPenaltyConstraints,
    UpdatedLagrangianArcLengthSolver,
    UpdatedLagrangianNewtonSolver,
    build_direct_dof_constraints,
    build_rkpm_dirichlet_constraints,
)


# ============================================================
# CASE DEFINITION
# Modify the active geometry, loading and solver parameters here.
# ============================================================

# Loaded patch
PUNCH_MIN = np.array([-0.5, -0.5])
PUNCH_MAX = np.array([0.5, 0.5])

# External-load application. ``direct`` applies A_I*t_I to the corresponding
# top nodal coefficient without using the non-interpolatory RKPM shape values;
# ``rkpm`` retains the consistent sum A_I*phi_I^T*t_I assembly.
EXTERNAL_LOAD_APPLICATION = "direct"  # "direct" or "rkpm"

# Meshes and methods
MESH_FILES = (
    # CASE_ROOT / "msh" / "punch_tet4_uniform_9.msh",
    # CASE_ROOT / "msh" / "punch_tet4_uniform_17.msh",
    CASE_ROOT / "msh" / "punch_tet4_uniform_33.msh",
)
# METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
METHODS = ( "NSRKPMDEV",)
# Pressure path (MPa)
PRESSURES = (80.0, 160.0, 240.0, 320.0)
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}

# Material (MPa)
MU = 80.194
KAPPA = 400889.806
# KAPPA = 173
# RKPM and stabilization
HORIZON_FACTOR = 1.8
STABILIZATION_SCALE = 1.0

# Boundary enforcement
# BOUNDARY_ENFORCEMENT = "penalty"
BOUNDARY_ENFORCEMENT = "direct"
PENALTY_FACTOR = 1.0e5

# Newton iteration
ITERATION_METHOD = "newton"  # "newton" or "arc_length"
MAX_ITERATIONS = 11
RESIDUAL_TOLERANCE = 1.0e-8
LINE_SEARCH_REDUCTION = 0.5
MINIMUM_STEP_LENGTH = 1.0e-7
ARMIJO_COEFFICIENT = 1.0e-4

# Spherical arc-length continuation
ARC_LENGTH = 0.05
ARC_LOAD_SCALE = 1.0
ARC_CONSTRAINT_TOLERANCE = 1.0e-8

# Adaptive load continuation
LOAD_STEPS = 30
INITIAL_LOAD_INCREMENT =  None
MAXIMUM_LOAD_INCREMENT = 0.1
MINIMUM_LOAD_INCREMENT = 1.0e-8
TARGET_NEWTON_ITERATIONS = 8
MINIMUM_LOAD_GROWTH = 0.75
MAXIMUM_LOAD_GROWTH = 1.50
LOAD_FAILURE_REDUCTION = 0.5
# Deprecated compatibility value; no longer used by the controller.
LOAD_INCREMENT_GROWTH = 2.0

# Assembly backend selection.  Set this explicitly to ``python``, ``numba`` or
# ``taichi_cpu`` for reproducible runs. ``auto`` remains a compatibility mode
# and selects Numba when the 3-D punch compiled path is available.
HIGHER_TANGENT_STEP = 1.0e-6
ASSEMBLY_BACKEND = "taichi_cpu"  # python, numba, taichi_cpu, or auto
ASSEMBLY_THREADS = 1
ASSEMBLY_CHUNK_SIZE = 64

# Output
OUTPUT_ROOT = CASE_ROOT / "result"
REFERENCE_COMPRESSION = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}


@dataclass(frozen=True)
class CaseConfig:
    """Inputs that define one method/mesh/pressure calculation."""

    # Discretization
    mesh_path: Path = MESH_FILES[0]
    method: str = METHODS[0]
    horizon_factor: float = HORIZON_FACTOR
    stabilization_scale: float = STABILIZATION_SCALE

    # Loading and material
    pressure: float = PRESSURES[0]
    external_load_application: str = EXTERNAL_LOAD_APPLICATION
    μ: float = MU
    κ: float = KAPPA

    # Boundary conditions
    boundary_enforcement: str = BOUNDARY_ENFORCEMENT
    penalty_factor: float = PENALTY_FACTOR

    # Newton iteration
    iteration_method: str = ITERATION_METHOD
    load_steps: int = LOAD_STEPS
    max_iterations: int = MAX_ITERATIONS
    residual_tolerance: float = RESIDUAL_TOLERANCE

    # Line search
    line_search_reduction: float = LINE_SEARCH_REDUCTION
    minimum_step_length: float = MINIMUM_STEP_LENGTH
    armijo_coefficient: float = ARMIJO_COEFFICIENT

    # Arc-length iteration
    arc_length: float = ARC_LENGTH
    arc_load_scale: float = ARC_LOAD_SCALE
    arc_constraint_tolerance: float = ARC_CONSTRAINT_TOLERANCE

    # Load continuation
    initial_load_increment: float | None = INITIAL_LOAD_INCREMENT
    # Retained for compatibility with older callers; continuation uses the
    # iteration-based controller below.
    load_increment_growth: float = 2.0
    maximum_load_increment: float = MAXIMUM_LOAD_INCREMENT
    minimum_load_increment: float = MINIMUM_LOAD_INCREMENT
    target_newton_iterations: int = TARGET_NEWTON_ITERATIONS
    minimum_load_growth: float = MINIMUM_LOAD_GROWTH
    maximum_load_growth: float = MAXIMUM_LOAD_GROWTH
    load_failure_reduction: float = LOAD_FAILURE_REDUCTION

    # Numerical implementation
    higher_tangent_step: float = HIGHER_TANGENT_STEP
    assembly_backend: str = ASSEMBLY_BACKEND
    assembly_threads: int = ASSEMBLY_THREADS
    assembly_chunk_size: int = ASSEMBLY_CHUNK_SIZE

    def __post_init__(self) -> None:
        mesh_path = Path(self.mesh_path).expanduser().resolve()
        object.__setattr__(self, "mesh_path", mesh_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        if self.iteration_method not in ("newton", "arc_length"):
            raise ValueError(
                "iteration_method must be 'newton' or 'arc_length'")
        if self.external_load_application not in ("direct", "rkpm"):
            raise ValueError(
                "external_load_application must be 'direct' or 'rkpm'")


@dataclass(frozen=True)
class PunchDiscretization:
    """Gmsh geometry and Cartesian nodal integration used by the punch case."""

    geometry: MeshData
    integration_points: np.ndarray
    integration: NodalIntegrationData
    particle_weights: np.ndarray
    spacing: np.ndarray
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    integration_axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    grid_indices: np.ndarray

    @property
    def grid_shape(self) -> tuple[int, int, int]:
        return tuple(len(axis) for axis in self.axes)


@dataclass(frozen=True)
class PunchSetup:
    """Pressure-independent objects reused along one load path."""

    config: CaseConfig
    disc: PunchDiscretization
    model: ComputationalModel
    approx_ip: object
    approx_node: object
    material: UpdatedLagrangianPunchNeoHookean
    assembler: UpdatedLagrangianRKPMAssembler
    constraints: NonlinearConstraintHandler
    f_unit: np.ndarray
    loaded_nodes: np.ndarray
    loaded_area: float
    alpha_pen: float

@dataclass(frozen=True)
class CaseResult:
    """Primary fields of one converged pressure state."""

    config: CaseConfig
    setup: PunchSetup
    u: np.ndarray
    u_node: np.ndarray
    u_ip: np.ndarray
    J: np.ndarray
    σ: np.ndarray
    pressure: np.ndarray
    history: tuple[ULNewtonIteration, ...]
    accepted_steps: int
    rejected_steps: int
    continued_from_pressure_mpa: float = 0.0

    @property
    def compression_percent(self) -> float:
        X = self.setup.model.nodes
        top_center = int(np.argmin(np.linalg.norm(
            X-np.array([0.0, 0.0, 0.5]), axis=1)))
        return -100.0*float(self.u_node[top_center, 2])

    @property
    def top_center_uz_mm(self) -> float:
        X = self.setup.model.nodes
        top_center = int(np.argmin(np.linalg.norm(
            X-np.array([0.0, 0.0, 0.5]), axis=1)))
        return float(self.u_node[top_center, 2])


# ============================================================
# DISCRETIZATION AND RKPM
# ============================================================


def import_mesh(mesh_path: Path) -> PunchDiscretization:
    """Read a Cartesian Gmsh mesh and derive centered nodal integration cells."""
    geometry = read_msh(mesh_path, dimension=3)
    X = geometry.points
    axes = tuple(np.unique(X[:, axis]) for axis in range(3))
    differences = tuple(np.diff(axis) for axis in axes)
    if (np.prod([len(axis) for axis in axes]) != len(X)
            or any(len(delta) == 0 for delta in differences)
            or any(not np.allclose(delta, delta[0]) for delta in differences)):
        raise ValueError(
            "punch mesh nodes must form a complete uniform Cartesian grid")

    spacing = np.array([delta[0] for delta in differences])
    grid_indices = np.column_stack([
        np.searchsorted(axis, X[:, component])
        for component, axis in enumerate(axes)
    ])
    flat_indices = np.ravel_multi_index(grid_indices.T, tuple(map(len, axes)))
    if np.unique(flat_indices).size != len(X):
        raise ValueError("punch mesh contains duplicate Cartesian grid nodes")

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
        second_moments[:, component, component] = widths[:, component]**2/12.0
    integration = NodalIntegrationData(
        indices=np.arange(len(X)),
        volumes=np.prod(widths, axis=1),
        first_moments=np.zeros_like(X),
        second_moments=second_moments,
    )

    point_sets = dict(geometry.point_sets)
    boundary_sets = {}
    for component, name in enumerate("xyz"):
        boundary_sets[f"{name}_min"] = np.flatnonzero(
            grid_indices[:, component] == 0)
        boundary_sets[f"{name}_max"] = np.flatnonzero(
            grid_indices[:, component] == len(axes[component])-1)
    point_sets.update(boundary_sets)
    point_sets["boundary"] = np.unique(
        np.concatenate(tuple(boundary_sets.values())))
    geometry = MeshData(
        points=X,
        cells=geometry.cells,
        point_sets=point_sets,
        cell_sets=geometry.cell_sets,
    )
    return PunchDiscretization(
        geometry=geometry,
        integration_points=integration_points,
        integration=integration,
        particle_weights=np.full(len(X), float(np.prod(spacing))),
        spacing=spacing,
        axes=axes,
        integration_axes=integration_axes,
        grid_indices=grid_indices,
    )


def build_punch_model(
        config: CaseConfig,
        ) -> tuple[PunchDiscretization, ComputationalModel]:
    """Import the Gmsh discretization and build the computational model."""
    disc = import_mesh(config.mesh_path)
    model = build_model(
        disc.geometry,
        nodal_weights=disc.particle_weights,
        integration_data=disc.integration,
        boundary_conditions=(
            DirichletCondition("z_min", (2,), 0.0),
            DirichletCondition("z_max", (0, 1), 0.0),
        ),
        metadata={"case": "punch_updated_lagrangian_full"},
    )
    return disc, model


def evaluate_rkpm(
        model: ComputationalModel,
        disc: PunchDiscretization,
        config: CaseConfig,
        ) -> tuple[object, object]:
    """Evaluate RKPM at integration points and nodes."""
    h = float(np.min(disc.spacing))
    rkpm = RKPM3D(RKPM3DOptions(horizon=config.horizon_factor*h))
    approx_ip = rkpm.evaluate(model, disc.integration_points)
    approx_node = rkpm.evaluate(model)
    return approx_ip, approx_node


# ============================================================
# LOAD AND BOUNDARY CONDITIONS
# ============================================================


def build_unit_pressure_load(
        model: ComputationalModel,
        approx_node,
        disc: PunchDiscretization,
        application: str,
        ) -> tuple[np.ndarray, np.ndarray, float]:
    """Assemble unit pressure on the punch by the selected application mode."""
    X = model.nodes
    h = disc.spacing
    A_I = np.zeros(model.number_of_nodes)
    t_I = np.zeros((model.number_of_nodes, 3))
    for node in model.node_sets["z_max"]:
        x, y = X[node, :2]
        patch_width_x = max(0.0, min(x+0.5*h[0], PUNCH_MAX[0])
                            - max(x-0.5*h[0], PUNCH_MIN[0]))
        patch_width_y = max(0.0, min(y+0.5*h[1], PUNCH_MAX[1])
                            - max(y-0.5*h[1], PUNCH_MIN[1]))
        A_I[node] = patch_width_x*patch_width_y
        t_I[node, 2] = -1.0
    loaded_nodes = np.flatnonzero(A_I > 0.0)
    match application:
        case "direct":
            f_unit = assemble_direct_vector_load(
                model.number_of_nodes, 3, A_I, t_I, loaded_nodes)
        case "rkpm":
            f_unit = assemble_vector_load(
                model.number_of_nodes, 3,
                approx_node.supports, approx_node.values,
                A_I, t_I, loaded_nodes)
        case value:
            raise ValueError(f"unknown external load application: {value}")
    return f_unit, loaded_nodes, float(np.sum(A_I))


def build_constraints(
        config: CaseConfig,
        model: ComputationalModel,
        approx_node,
        h: float,
        ) -> tuple[NonlinearConstraintHandler, float]:
    """Create direct or reconstructed-field penalty constraints from the model."""
    n_dof = 3*model.number_of_nodes
    match config.boundary_enforcement:
        case "direct":
            fixed = build_direct_dof_constraints(model, field_dimension=3)
            return NonlinearConstraintHandler(
                n_dof, fixed_dofs=fixed.dofs,
                prescribed_values=fixed.values), 0.0
        case "penalty":
            C_bc = build_rkpm_dirichlet_constraints(
                model, approx_node, field_dimension=3)
            alpha_pen = config.penalty_factor*config.κ*h
            penalty = ULPenaltyConstraints(C_bc.matrix, C_bc.values, alpha_pen)
            return NonlinearConstraintHandler(
                n_dof, penalty_constraints=penalty), alpha_pen
        case value:
            raise ValueError(f"unknown boundary enforcement: {value}")


# ============================================================
# NONLINEAR ANALYSIS
# ============================================================


def build_setup(config: CaseConfig) -> PunchSetup:
    """Construct the complete pressure-independent src computation graph."""
    # STEP 1: Discretization and computational model.
    disc, model = build_punch_model(config)

    # STEP 2: RKPM at integration points and nodes.
    approx_ip, approx_node = evaluate_rkpm(model, disc, config)

    # STEP 3: Hyperelastic material.
    material = UpdatedLagrangianPunchNeoHookean(config.μ, config.κ)

    # STEP 4: Updated-Lagrangian assembler.
    stabilization_mode, gamma_stabilization = METHOD_MODES[config.method]
    assembler = UpdatedLagrangianRKPMAssembler(
        model,
        approx_ip,
        material,
        stabilization_mode=stabilization_mode,
        stabilization_scale=gamma_stabilization*config.stabilization_scale,
        higher_tangent_step=config.higher_tangent_step,
        assembly_backend=config.assembly_backend,
        assembly_threads=config.assembly_threads,
        assembly_chunk_size=config.assembly_chunk_size,
    )
    # STEP 5: Essential boundary conditions.
    h = float(np.min(disc.spacing))
    constraints, alpha_pen = build_constraints(config, model, approx_node, h)

    # STEP 6: Unit pressure load.
    f_unit, loaded_nodes, loaded_area = build_unit_pressure_load(
        model, approx_node, disc, config.external_load_application)
    return PunchSetup(
        config=config,
        disc=disc,
        model=model,
        approx_ip=approx_ip,
        approx_node=approx_node,
        material=material,
        assembler=assembler,
        constraints=constraints,
        f_unit=f_unit,
        loaded_nodes=loaded_nodes,
        loaded_area=loaded_area,
        alpha_pen=alpha_pen,
    )


def build_newton_options(config: CaseConfig) -> ULNewtonOptions:
    """Translate case-level controls into the solver's explicit options."""
    return ULNewtonOptions(
        load_steps=1,
        maximum_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
        line_search_reduction=config.line_search_reduction,
        minimum_step_length=config.minimum_step_length,
        armijo_coefficient=config.armijo_coefficient,
    )


def build_arc_length_options(config: CaseConfig) -> ULArcLengthOptions:
    """Translate case controls into one spherical arc-length step."""
    return ULArcLengthOptions(
        arc_steps=1,
        arc_length=config.arc_length,
        load_scale=config.arc_load_scale,
        maximum_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
        constraint_tolerance=config.arc_constraint_tolerance,
    )


def terminal_log(message: str) -> None:
    """Write directly to the terminal, bypassing IDE stream wrappers."""
    os.write(2, (message+"\n").encode("utf-8"))


def format_newton_residual(
        method: str,
        reference_pressure: float,
        item: ULNewtonResidual,
        ) -> str:
    """Format a residual before the potentially expensive tangent assembly."""
    pressure = reference_pressure*item.load_factor
    status = "converged" if item.converged else "assembling tangent"
    return (
        f"[{method}] p={pressure:.6f} MPa iter={item.iteration:02d} "
        f"|R|={item.residual_norm:.6e} "
        f"rel={item.relative_residual:.6e} "
        f"J_min={item.minimum_jacobian:.8f} {status}")


def print_newton_residual(
        method: str,
        reference_pressure: float,
        item: ULNewtonResidual,
        ) -> None:
    """Write the current Newton residual directly to the terminal."""
    terminal_log(format_newton_residual(method, reference_pressure, item))


def print_arc_length_iteration(
        method: str,
        reference_pressure: float,
        item: ULArcLengthIteration,
        ) -> None:
    """Write one arc-length equilibrium/constraint residual pair."""
    terminal_log(
        f"[{method}:arc] p={reference_pressure*item.load_factor:.6f} MPa "
        f"iter={item.iteration:02d} |R|={item.residual_norm:.6e} "
        f"rel={item.relative_residual:.6e} "
        f"|g|/ds2={item.relative_arc_constraint:.6e} "
        f"J_min={item.minimum_jacobian:.8f}")


def solve_load_segment(
        setup: PunchSetup,
        displacement: np.ndarray,
        p_ref: float,
        λ_start: float,
        λ_stop: float,
        ):
    """Solve one fixed load segment ``(u_n, λ_n) -> (u_{n+1}, λ_{n+1})``."""
    force_reference = p_ref*setup.f_unit
    linear_solver = PardisoLinearSystemSolver()
    newton_solver = UpdatedLagrangianNewtonSolver(
        setup.assembler,
        force_reference,
        constraints=setup.constraints,
        linear_solver=linear_solver,
        options=build_newton_options(setup.config),
        residual_callback=lambda item: print_newton_residual(
            setup.config.method, p_ref, item),
    )
    if setup.config.iteration_method == "newton":
        return newton_solver.solve(
            displacement,
            initial_load_factor=λ_start,
            final_load_factor=λ_stop)

    arc_solver = UpdatedLagrangianArcLengthSolver(
        setup.assembler,
        force_reference,
        constraints=setup.constraints,
        linear_solver=linear_solver,
        options=build_arc_length_options(setup.config),
        iteration_callback=lambda item: print_arc_length_iteration(
            setup.config.method, p_ref, item),
    )
    radius = min(
        setup.config.arc_length,
        arc_solver.arc_length_for_load_increment(
            displacement, λ_start, λ_stop-λ_start),
    )
    arc_solver.options = replace(arc_solver.options, arc_length=radius)
    arc_result = arc_solver.solve(
        displacement,
        initial_load_factor=λ_start,
        initial_direction=np.sign(λ_stop-λ_start))

    arc_history = [ULNewtonIteration(
        load_step=item.arc_step,
        load_factor=item.load_factor,
        iteration=item.iteration,
        residual_norm=item.residual_norm,
        relative_residual=item.relative_residual,
        increment_norm=item.correction_norm,
        step_length=1.0,
        minimum_jacobian=item.minimum_jacobian,
    ) for item in arc_result.iterations]
    endpoint_history: list[ULNewtonIteration] = []
    endpoint = newton_solver._solve_load_factor(
        arc_result.displacement_coefficients,
        λ_stop,
        1,
        endpoint_history,
    )
    return ULNewtonResult(endpoint, tuple(arc_history+endpoint_history))


def write_load_step_vtu(
        setup: PunchSetup,
        displacement: np.ndarray,
        pressure_mpa: float,
        output: Path,
        name: str,
        ) -> None:
    """Export one accepted continuation state for ParaView animation."""
    u_node, u_ip, J, stress, pressure = recover_state(setup, displacement)
    stress_voigt = np.column_stack((
        stress[:, 0, 0], stress[:, 1, 1], stress[:, 2, 2],
        stress[:, 0, 1], stress[:, 1, 2], stress[:, 0, 2]))
    pressure_node = project_ip_field(
        CaseResult(
            config=setup.config, setup=setup, u=displacement,
            u_node=u_node, u_ip=u_ip, J=J, σ=stress, pressure=pressure,
            history=(), accepted_steps=0, rejected_steps=0),
        pressure)
    stress_node = project_ip_field(
        CaseResult(
            config=setup.config, setup=setup, u=displacement,
            u_node=u_node, u_ip=u_ip, J=J, σ=stress, pressure=pressure,
            history=(), accepted_steps=0, rejected_steps=0),
        stress_voigt)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_point_data_vtu_3d(
        output, setup.model.nodes, u_node, pressure_node, stress_node,
        f"punch full load step: {name}; p={pressure_mpa:g} MPa")
    validate_vtu(output)


def write_load_step_pvd(folder: Path) -> None:
    """Create a ParaView time-series collection for accepted load steps."""
    files = sorted(folder.glob("step_*.vtu"))
    if not files:
        return
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for index, path in enumerate(files):
        lines.append(
            f'    <DataSet timestep="{index}" group="" part="0" '
            f'file="{path.name}"/>')
    lines.extend(["  </Collection>", "</VTKFile>", ""])
    (folder/"load_steps.pvd").write_text("\n".join(lines), encoding="ascii")


def continue_load(
        setup: PunchSetup,
        p_ref: float,
        λ_start: float,
        λ_stop: float,
        u_start: np.ndarray | None = None,
        load_step_callback=None,
        output_load_factors=(),
        ) -> tuple[np.ndarray, tuple[ULNewtonIteration, ...], int, int]:
    """Advance one load segment using adaptive calls to the src Newton solver."""
    config = setup.config
    u = (np.zeros((setup.model.number_of_nodes, 3))
         if u_start is None else np.asarray(u_start, dtype=float).copy())
    λ = float(λ_start)
    if config.initial_load_increment is None:
        # Initial increment:
        # Δλ_0 = min((λ_stop - λ) / N_load, 0.05 μ / κ).
        # The second term limits nearly incompressible material increments.
        Δλ = min(
            (λ_stop-λ)/config.load_steps,
            0.05*config.μ/config.κ)
    else:
        Δλ = min(float(config.initial_load_increment), λ_stop-λ)
    history: list[ULNewtonIteration] = []
    accepted_steps = 0
    rejected_steps = 0
    failed_increment = None
    previous_u = None
    previous_increment = None
    milestones = sorted(
        factor for factor in output_load_factors
        if λ < factor < λ_stop-1.0e-14)
    while λ < λ_stop-1.0e-14:
        # 1. Construct trial load step.
        λ_trial = min(λ+Δλ, λ_stop)
        if milestones:
            λ_trial = min(λ_trial, milestones[0])

        attempted_increment = λ_trial-λ

        # 2. Displacement predictor.
        trial_u = u
        if (config.iteration_method == "newton"
                and previous_u is not None
                and previous_increment is not None):
            ratio = attempted_increment/previous_increment
            trial_u = u + ratio*(u-previous_u)

        # 3. Trial Newton solve.
        try:
            solution = solve_load_segment(
                setup, trial_u, p_ref, λ, λ_trial)
        except RuntimeError:
            # Record and reduce the load increment that actually failed.
            failed_increment = attempted_increment
            Δλ = attempted_increment*config.load_failure_reduction
            rejected_steps += 1
            if Δλ < config.minimum_load_increment:
                raise
            continue

        # 4. Accept converged load step.
        accepted_steps += 1
        previous_u = u
        previous_increment = attempted_increment
        u = solution.displacement_coefficients
        history.extend(replace(item, load_step=accepted_steps)
                       for item in solution.iterations)
        λ = λ_trial
        if milestones and abs(λ-milestones[0]) <= 1.0e-14:
            milestones.pop(0)
        if load_step_callback is not None:
            load_step_callback(u, λ, accepted_steps)

        # 5. Adaptive growth based on Newton convergence.
        newton_iterations = max(1, solution.iterations[-1].iteration)
        growth = np.sqrt(
            config.target_newton_iterations/newton_iterations)
        growth = float(np.clip(
            growth, config.minimum_load_growth,
            config.maximum_load_growth))
        proposed_increment = growth*attempted_increment

        # 6. One-shot protection after a failed step.
        if failed_increment is not None:
            proposed_increment = min(
                proposed_increment,
                0.8*failed_increment)
            failed_increment = None

        # 7. Set increment for next step.
        Δλ = min(config.maximum_load_increment, proposed_increment)
    return u, tuple(history), accepted_steps, rejected_steps


def run_case(
        config: CaseConfig,
        setup: PunchSetup | None = None,
        u_start: np.ndarray | None = None,
        initial_pressure: float = 0.0,
        reference_pressure: float | None = None,
        output_pressures=(),
        ) -> CaseResult:
    """Execute setup, nonlinear solve, field recovery and result packaging."""
    # STEP 1: Build the pressure-independent calculation graph.
    setup = build_setup(config) if setup is None else setup
    pressure_reference = (
        config.pressure
        if reference_pressure is None
        else reference_pressure)

    nx, ny, nz = setup.disc.grid_shape
    animation_root = OUTPUT_ROOT / (
        f"{config.method}-{config.mesh_path.stem}-{nx}x{ny}x{nz}-"
        f"p{config.pressure:g}MPa-{config.boundary_enforcement}-"
        f"{config.external_load_application}-load") / "load_steps"

    def export_accepted_step(state_u, load_factor, step):
        pressure_mpa = pressure_reference*load_factor
        filename = (
            f"step_{step:04d}_p{pressure_mpa:012.6f}MPa.vtu")
        write_load_step_vtu(
            setup, state_u, pressure_mpa,
            animation_root/filename, filename[:-4])

    # STEP 2: Solve equilibrium with adaptive load continuation.
    u, history, accepted_steps, rejected_steps = continue_load(
        setup,
        pressure_reference,
        initial_pressure/pressure_reference,
        config.pressure/pressure_reference,
        u_start,
        load_step_callback=export_accepted_step,
        output_load_factors=(
            float(pressure)/pressure_reference
            for pressure in output_pressures),
    )
    write_load_step_pvd(animation_root)

    # STEP 3: Recover displacement, deformation gradient, J, stress and pressure.
    u_node, u_ip, J, σ, pressure = recover_state(setup, u)

    # STEP 4: Package the converged state.
    return CaseResult(
        config=config,
        setup=setup,
        u=u,
        u_node=u_node,
        u_ip=u_ip,
        J=J,
        σ=σ,
        pressure=pressure,
        history=history,
        accepted_steps=accepted_steps,
        rejected_steps=rejected_steps,
        continued_from_pressure_mpa=initial_pressure,
    )


# ============================================================
# FIELD RECOVERY
# ============================================================


def recover_state(
        setup: PunchSetup,
        u: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Recover ``u(x_I)``, ``F=I+Σ_I u_I⊗gradφ_I``, ``J`` and ``σ``."""
    u_node = recover_field(
        setup.approx_node.supports, setup.approx_node.values, u)
    u_ip = recover_field(
        setup.approx_ip.supports, setup.approx_ip.values, u)
    n_ip = len(setup.approx_ip.supports)
    J = np.empty(n_ip)
    σ = np.empty((n_ip, 3, 3))
    I = np.eye(3)
    for ip, (support, grad_φ_I) in enumerate(zip(
            setup.approx_ip.supports,
            setup.approx_ip.gradients)):
        F = I+u[support].T @ grad_φ_I
        response = setup.material.evaluate(F)
        J[ip] = response.jacobian
        σ[ip] = response.cauchy
    p = -np.trace(σ, axis1=1, axis2=2)/3.0
    return u_node, u_ip, J, σ, p


# ============================================================
# POSTPROCESSING AND OUTPUT
# ============================================================


def project_ip_field(result: CaseResult, q_ip: np.ndarray) -> np.ndarray:
    """Project a structured integration field to nodes by clipped interpolation."""
    shape = result.setup.disc.grid_shape
    axes = result.setup.disc.integration_axes
    q_ip = np.asarray(q_ip, dtype=float)
    q_grid = np.empty(shape+q_ip.shape[1:])
    q_grid[tuple(result.setup.disc.grid_indices.T)] = q_ip
    interp = RegularGridInterpolator(axes, q_grid, bounds_error=True)
    X = result.setup.model.nodes.copy()
    for a, axis in enumerate(axes):
        X[:, a] = np.clip(X[:, a], axis[0], axis[-1])
    return np.asarray(interp(X), dtype=float)


def write_history(path: Path, history: tuple[ULNewtonIteration, ...]) -> None:
    fields = (
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {name: getattr(item, name) for name in fields}
            for item in history)


def save_field_data(
        result: CaseResult,
        folder: Path,
        stress_voigt: np.ndarray,
        ) -> None:
    """Write compact nodal and integration-point fields."""
    np.savez_compressed(
        folder/"fields.npz",
        nodes=result.setup.model.nodes,
        integration_points=result.setup.disc.integration_points,
        displacement_coefficients=result.u,
        displacement=result.u_node,
        integration_displacement=result.u_ip,
        integration_jacobian=result.J,
        integration_pressure=result.pressure,
        integration_cauchy_stress=stress_voigt,
    )


def save_vtk(
        result: CaseResult,
        folder: Path,
        name: str,
        pressure_node: np.ndarray,
        stress_node: np.ndarray,
        ) -> None:
    """Write and validate the common VTK field export."""
    vtk = folder/"displacement_pressure_fields.vtu"
    write_point_data_vtu_3d(
        vtk, result.setup.model.nodes, result.u_node, pressure_node,
        stress_node, f"punch full: {name}")
    validate_vtu(vtk)


def save_summary(result: CaseResult, folder: Path) -> None:
    """Write reproducibility metadata for one pressure state."""
    config = result.config
    nx, ny, nz = result.setup.disc.grid_shape
    summary = {
        "framework": "src-only",
        "formulation": "updated_lagrangian_spatial_3d",
        "model_fraction": "full",
        "method": config.method,
        "stabilization_mode": METHOD_MODES[config.method][0],
        "stabilization_scale": (
            METHOD_MODES[config.method][1]*config.stabilization_scale),
        "mesh": str(config.mesh_path),
        "full_level": nx-1,
        "grid_nx_ny_nz": [nx, ny, nz],
        "nodes": result.setup.model.number_of_nodes,
        "dofs": result.setup.assembler.num_dofs,
        "pressure_mpa": config.pressure,
        "external_load_application": config.external_load_application,
        "iteration_method": config.iteration_method,
        "newton_options": {
            # Adaptive continuation drives one accepted segment per solver call.
            "load_steps": 1,
            "maximum_iterations": config.max_iterations,
            "residual_tolerance": config.residual_tolerance,
            "line_search_reduction": config.line_search_reduction,
            "minimum_step_length": config.minimum_step_length,
            "armijo_coefficient": config.armijo_coefficient,
            "target_newton_iterations": config.target_newton_iterations,
            "minimum_load_growth": config.minimum_load_growth,
            "maximum_load_growth": config.maximum_load_growth,
            "load_failure_reduction": config.load_failure_reduction,
            "displacement_predictor": True,
        },
        "arc_length_options": {
            "maximum_arc_length": config.arc_length,
            "load_scale": config.arc_load_scale,
            "constraint_tolerance": config.arc_constraint_tolerance,
            "fixed_load_endpoint_correction": True,
        } if config.iteration_method == "arc_length" else None,
        "nominal_continuation_load_steps": config.load_steps,
        "continued_from_pressure_mpa": result.continued_from_pressure_mpa,
        "loaded_area_mm2": result.setup.loaded_area,
        "model_resultant_n": config.pressure*result.setup.loaded_area,
        "shear_modulus_mpa": config.μ,
        "bulk_modulus_mpa": config.κ,
        "poisson_ratio": (
            (3.0*config.κ-2.0*config.μ)
            /(2.0*(3.0*config.κ+config.μ))),
        "penalty_parameter_n_per_mm": result.setup.alpha_pen,
        "assembly_backend": result.setup.assembler.assembly_backend_used,
        "compression_percent": result.compression_percent,
        "top_center_uz_mm": result.top_center_uz_mm,
        "figure_28_visual_reference_percent": REFERENCE_COMPRESSION.get(
            config.pressure),
        "minimum_integration_jacobian": float(np.min(result.J)),
        "maximum_integration_jacobian": float(np.max(result.J)),
        "accepted_load_steps": result.accepted_steps,
        "rejected_load_steps": result.rejected_steps,
        "integration_partition_error": result.setup.approx_ip.diagnostics.partition,
        "integration_linear_reproduction_error": (
            result.setup.approx_ip.diagnostics.linear),
        "integration_gradient_reproduction_error": (
            result.setup.approx_ip.diagnostics.gradient),
        "maximum_integration_moment_condition": float(np.max(
            result.setup.approx_ip.moment_condition)),
    }
    (folder/"summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)+"\n",
        encoding="utf-8")


def save_case_result(result: CaseResult, output_root: Path) -> Path:
    """Write fields, history, VTK and summary for one pressure state."""
    config = result.config
    nx, ny, nz = result.setup.disc.grid_shape
    name = (
        f"{config.method}-{config.mesh_path.stem}-{nx}x{ny}x{nz}-"
        f"p{config.pressure:g}MPa-{config.boundary_enforcement}-"
        f"{config.external_load_application}-load")
    folder = output_root/name
    folder.mkdir(parents=True, exist_ok=True)
    stress_voigt = np.column_stack((
        result.σ[:, 0, 0], result.σ[:, 1, 1], result.σ[:, 2, 2],
        result.σ[:, 0, 1], result.σ[:, 1, 2], result.σ[:, 0, 2]))
    pressure_node = project_ip_field(result, result.pressure)
    stress_node = project_ip_field(result, stress_voigt)
    save_field_data(result, folder, stress_voigt)
    write_history(folder/"newton_history.csv", result.history)
    save_vtk(result, folder, name, pressure_node, stress_node)
    save_summary(result, folder)
    return folder


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    target_pressure = max(PRESSURES)
    terminal_log(
        "Starting 3-D updated-Lagrangian punch analysis "
        f"({len(MESH_FILES)} mesh, {len(METHODS)} method, "
        f"load={EXTERNAL_LOAD_APPLICATION}, iteration={ITERATION_METHOD}, "
        "linear_solver=Pardiso)")
    for mesh_path in MESH_FILES:
        for method in METHODS:
            base_config = CaseConfig(
                mesh_path=mesh_path,
                method=method,
                pressure=target_pressure,
                external_load_application=EXTERNAL_LOAD_APPLICATION,
                μ=MU,
                κ=KAPPA,
                horizon_factor=HORIZON_FACTOR,
                stabilization_scale=STABILIZATION_SCALE,
                boundary_enforcement=BOUNDARY_ENFORCEMENT,
                penalty_factor=PENALTY_FACTOR,
                iteration_method=ITERATION_METHOD,
                load_steps=LOAD_STEPS,
                max_iterations=MAX_ITERATIONS,
                residual_tolerance=RESIDUAL_TOLERANCE,
                line_search_reduction=LINE_SEARCH_REDUCTION,
                minimum_step_length=MINIMUM_STEP_LENGTH,
                armijo_coefficient=ARMIJO_COEFFICIENT,
                arc_length=ARC_LENGTH,
                arc_load_scale=ARC_LOAD_SCALE,
                arc_constraint_tolerance=ARC_CONSTRAINT_TOLERANCE,
                initial_load_increment=INITIAL_LOAD_INCREMENT,
                load_increment_growth=LOAD_INCREMENT_GROWTH,
                maximum_load_increment=MAXIMUM_LOAD_INCREMENT,
                minimum_load_increment=MINIMUM_LOAD_INCREMENT,
                target_newton_iterations=TARGET_NEWTON_ITERATIONS,
                minimum_load_growth=MINIMUM_LOAD_GROWTH,
                maximum_load_growth=MAXIMUM_LOAD_GROWTH,
                load_failure_reduction=LOAD_FAILURE_REDUCTION,
                higher_tangent_step=HIGHER_TANGENT_STEP,
                assembly_backend=ASSEMBLY_BACKEND,
                assembly_threads=ASSEMBLY_THREADS,
                assembly_chunk_size=ASSEMBLY_CHUNK_SIZE,
            )
            started = time.perf_counter()
            terminal_log(
                f"[{method}] reading mesh and building RKPM data: "
                f"{base_config.mesh_path}")
            setup = build_setup(base_config)
            nx, ny, nz = setup.disc.grid_shape
            terminal_log(
                f"[{method}] setup ready: nodes={setup.model.number_of_nodes}, "
                f"grid={nx}x{ny}x{nz}, "
                f"backend={setup.assembler.assembly_backend_used}")
            terminal_log(
                f"[{method}] solving one continuous pressure path: "
                f"0 -> {target_pressure:g} MPa")
            result = run_case(
                base_config,
                setup=setup,
                reference_pressure=target_pressure,
                output_pressures=PRESSURES,
            )
            folder = save_case_result(result, OUTPUT_ROOT)
            terminal_log(
                f"{method} {mesh_path.name} p={target_pressure:g} MPa: "
                f"compression={result.compression_percent:.6f}% "
                f"J_min={np.min(result.J):.8f} -> {folder}; "
                f"all accepted load states are in {folder/'load_steps'}")
            terminal_log(
                f"completed {method} {mesh_path.name} in "
                f"{time.perf_counter()-started:.3f} s")


if __name__ == "__main__":
    main()
