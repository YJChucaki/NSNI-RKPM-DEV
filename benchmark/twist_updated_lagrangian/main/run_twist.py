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
import csv
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/nsni-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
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
from preprocessing.readers import read_msh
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


# ============================================================
# CASE DEFINITION
# Modify the active geometry, loading, approximation, boundary, and solver
# choices here. Command-line options can override these values for single runs.
# ============================================================

# Geometry
LOWER = np.array([-0.5, -0.5, 0.0])
UPPER = np.array([0.5, 0.5, 6.0])

# Meshes and methods
MESH_FILES = (
    # CASE_ROOT / "msh" / "twist_tet4_uniform_3x3x5.msh",
    CASE_ROOT / "msh" / "twist_tet4_uniform_10x10x60.msh",
    # CASE_ROOT / "msh" / "twist_tet4_uniform_5x5x30.msh",
    # CASE_ROOT / "msh" / "twist_tet4_nonuniform_5x5x30.msh",
    # CASE_ROOT / "msh" / "twist_tet4_uniform_9x9x41.msh",
    # CASE_ROOT / "msh" / "twist_tet4_nonuniform_9x9x41.msh",
)
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
# METHODS = ("NSRKPMDEV",)
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}

# Prescribed rotation path
TWIST_DEGREES = 360.0
TWIST_RADIANS = np.radians(TWIST_DEGREES)

# Material (MPa)
SHEAR_MODULUS = 80.194
BULK_MODULUS = 400889.806
# SHEAR_MODULUS = 5704.7
# BULK_MODULUS = 283333.0

# RKPM and stabilization
HORIZON_FACTOR = 1.5
STABILIZATION_SCALE = 1.0

# Boundary enforcement
BOUNDARY_ENFORCEMENT = "direct"  # "direct" or "penalty"
PENALTY_FACTOR = 100000.0

# Newton iteration
MAX_ITERATIONS = 40
RESIDUAL_TOLERANCE = 1.0e-8
LINEAR_RESIDUAL_TOLERANCE = 1.0e-8
LINE_SEARCH_REDUCTION = 0.5
MINIMUM_STEP_LENGTH = 1.0e-7
ARMIJO_COEFFICIENT = 1.0e-4

# Adaptive rotation continuation
LOAD_STEPS = 100
INITIAL_LOAD_INCREMENT = None
MAXIMUM_LOAD_INCREMENT = 0.025
MINIMUM_LOAD_INCREMENT = 1.0e-7
TARGET_NEWTON_ITERATIONS = 8
MINIMUM_LOAD_GROWTH = 0.75
MAXIMUM_LOAD_GROWTH = 1.50
LOAD_FAILURE_REDUCTION = 0.5
# Deprecated compatibility value; the controller uses the iteration-based
# growth parameters above.
LOAD_INCREMENT_GROWTH = 1.4

# Assembly backend
HIGHER_TANGENT_STEP = 1.0e-6
ASSEMBLY_BACKEND = "taichi_cpu"
ASSEMBLY_THREADS = 50  # 0 selects every CPU available to the process
ASSEMBLY_CHUNK_SIZE = 64

# Output
OUTPUT_ROOT = CASE_ROOT / "result"
BOUNDARY_ENFORCEMENTS = ("direct", "penalty")


@dataclass(frozen=True)
class CaseConfig:
    """Inputs that define one torsion calculation."""

    # Discretization
    mesh_path: Path = MESH_FILES[0]
    method: str = METHODS[0]
    horizon_factor: float = HORIZON_FACTOR
    stabilization_scale: float = STABILIZATION_SCALE

    # Loading and material
    twist_radians: float = TWIST_RADIANS
    shear_modulus: float = SHEAR_MODULUS
    bulk_modulus: float = BULK_MODULUS

    # Boundary conditions
    boundary_enforcement: str = BOUNDARY_ENFORCEMENT
    penalty_factor: float = PENALTY_FACTOR

    # Newton iteration and line search
    load_steps: int = LOAD_STEPS
    max_iterations: int = MAX_ITERATIONS
    residual_tolerance: float = RESIDUAL_TOLERANCE
    linear_residual_tolerance: float = LINEAR_RESIDUAL_TOLERANCE
    line_search_reduction: float = LINE_SEARCH_REDUCTION
    minimum_step_length: float = MINIMUM_STEP_LENGTH
    armijo_coefficient: float = ARMIJO_COEFFICIENT

    # Rotation continuation
    initial_load_increment: float | None = INITIAL_LOAD_INCREMENT
    # Retained for compatibility with older callers.
    load_increment_growth: float = LOAD_INCREMENT_GROWTH
    maximum_load_increment: float = MAXIMUM_LOAD_INCREMENT
    minimum_load_increment: float = MINIMUM_LOAD_INCREMENT
    target_newton_iterations: int = TARGET_NEWTON_ITERATIONS
    minimum_load_growth: float = MINIMUM_LOAD_GROWTH
    maximum_load_growth: float = MAXIMUM_LOAD_GROWTH
    load_failure_reduction: float = LOAD_FAILURE_REDUCTION

    # Numerical implementation and output
    higher_tangent_step: float = HIGHER_TANGENT_STEP
    assembly_backend: str = ASSEMBLY_BACKEND
    assembly_threads: int = ASSEMBLY_THREADS
    assembly_chunk_size: int = ASSEMBLY_CHUNK_SIZE
    write_load_step_vtk: bool = True
    output_root: Path = OUTPUT_ROOT

    def __post_init__(self) -> None:
        mesh_path = Path(self.mesh_path).expanduser().resolve()
        object.__setattr__(self, "mesh_path", mesh_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        if self.method not in METHOD_MODES:
            raise ValueError(f"unknown RKPM method: {self.method}")
        if self.boundary_enforcement not in BOUNDARY_ENFORCEMENTS:
            raise ValueError(
                f"unknown boundary enforcement: {self.boundary_enforcement}")
        if self.assembly_backend not in ("taichi_cpu", "taichi_cuda"):
            raise ValueError("the torsion benchmark requires a Taichi backend")
        positive = (
            self.twist_radians,
            self.shear_modulus,
            self.bulk_modulus,
            self.horizon_factor,
            self.penalty_factor,
            self.load_increment_growth,
            self.maximum_load_increment,
            self.minimum_load_increment,
            self.minimum_load_growth,
            self.maximum_load_growth,
            self.load_failure_reduction,
            self.residual_tolerance,
            self.line_search_reduction,
            self.minimum_step_length,
            self.armijo_coefficient,
            self.higher_tangent_step,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("physical and solver parameters must be positive and finite")
        if self.load_steps < 1 or self.max_iterations < 1:
            raise ValueError("load_steps and max_iterations must be positive")
        if self.target_newton_iterations < 1:
            raise ValueError("target_newton_iterations must be positive")
        if self.minimum_load_growth > self.maximum_load_growth:
            raise ValueError(
                "minimum_load_growth must not exceed maximum_load_growth")
        if not 0.0 < self.load_failure_reduction < 1.0:
            raise ValueError("load_failure_reduction must lie in (0,1)")
        if self.minimum_load_increment > self.maximum_load_increment:
            raise ValueError(
                "minimum_load_increment must not exceed maximum_load_increment")
        if not 0.0 < self.line_search_reduction < 1.0:
            raise ValueError("line_search_reduction must lie in (0,1)")
        if not 0.0 < self.minimum_step_length <= 1.0:
            raise ValueError("minimum_step_length must lie in (0,1]")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0,1)")
        if self.initial_load_increment is not None:
            if (not np.isfinite(self.initial_load_increment)
                    or self.initial_load_increment <= 0.0):
                raise ValueError("initial_load_increment must be positive and finite")
        if self.assembly_threads < 0 or self.assembly_chunk_size < 1:
            raise ValueError(
                "assembly_threads must be non-negative (0 selects all "
                "available CPUs) and assembly_chunk_size must be positive")
        object.__setattr__(self, "output_root", Path(self.output_root).resolve())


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
    source = read_msh(mesh_path, dimension=3)
    # Gmsh may emit the same transfinite coordinate with tiny round-off
    # differences on opposite faces. Use one canonical array consistently.
    X = np.round(source.points, decimals=12)
    axes = tuple(np.unique(np.round(X[:, axis], decimals=12)) for axis in range(3))
    differences = tuple(np.diff(axis) for axis in axes)
    is_structured = (
        np.prod([len(axis) for axis in axes]) == len(X)
        and all(len(delta) > 0 and np.all(delta > 0.0)
                for delta in differences)
    )
    if not (np.allclose(np.min(X, axis=0), LOWER)
            and np.allclose(np.max(X, axis=0), UPPER)):
        raise ValueError("twist mesh must cover the configured bar domain")

    geometry = MeshData(
        points=X, cells=source.cells,
        point_sets=source.point_sets, cell_sets=source.cell_sets)
    grid_indices = None
    integration_axes = None
    if is_structured:
        spacing = np.array([np.max(delta) for delta in differences])
        grid_indices = np.column_stack([
            np.searchsorted(axis, X[:, component])
            for component, axis in enumerate(axes)
        ])
        flat_indices = np.ravel_multi_index(
            grid_indices.T, tuple(map(len, axes)))
        if np.unique(flat_indices).size != len(X):
            raise ValueError("twist mesh contains duplicate Cartesian grid nodes")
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

    point_sets = dict(geometry.point_sets)
    boundary_sets = {}
    tolerance = 1.0e-10*float(np.max(UPPER-LOWER))
    for component, name in enumerate("xyz"):
        boundary_sets[f"{name}_min"] = np.flatnonzero(
            np.abs(X[:, component]-LOWER[component]) <= tolerance)
        boundary_sets[f"{name}_max"] = np.flatnonzero(
            np.abs(X[:, component]-UPPER[component]) <= tolerance)
    point_sets.update(boundary_sets)
    point_sets["boundary"] = np.unique(
        np.concatenate(tuple(boundary_sets.values())))
    geometry = MeshData(
        points=X,
        cells=source.cells,
        point_sets=point_sets,
        cell_sets=source.cell_sets,
    )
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


def top_target_displacement(
        model: ComputationalModel,
        load_factor: float,
        twist_radians: float = TWIST_RADIANS,
        ) -> np.ndarray:
    """Return the exact finite-rotation displacement of the top-face nodes."""
    theta = float(load_factor) * float(twist_radians)
    top = model.node_sets["z_max"]
    x = model.nodes[top, 0]
    y = model.nodes[top, 1]
    result = np.zeros((top.size, 3))
    result[:, 0] = x * (np.cos(theta) - 1.0) - y * np.sin(theta)
    result[:, 1] = x * np.sin(theta) + y * (np.cos(theta) - 1.0)
    return result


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
            if config is None else config.linear_residual_tolerance))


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
    ) -> np.ndarray:
    """Return physical boundary reactions in constraint-row order."""
    penalty = setup.constraints.penalty_constraints
    if penalty is None:
        state = setup.assembler.assemble(
            coefficients, need_tangent=False)
        return -np.asarray(
            state.residual[setup.constraints.fixed_dofs], dtype=float)
    error = penalty.matrix @ coefficients.ravel() - penalty.target(load_factor)
    return setup.alpha_pen * np.asarray(error).reshape(-1)


def reaction_torque(
        setup: TwistSetup,
        coefficients: np.ndarray,
        load_factor: float,
        u_node: np.ndarray | None = None,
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
        setup, coefficients, load_factor)[setup.bottom_row_count:].reshape(-1, 3)
    return float(np.sum(
        current[:, 0] * reaction[:, 1]
        - current[:, 1] * reaction[:, 0]
    ))


def stress_to_voigt(stress: np.ndarray) -> np.ndarray:
    return np.column_stack((
        stress[:, 0, 0], stress[:, 1, 1], stress[:, 2, 2],
        stress[:, 0, 1], stress[:, 1, 2], stress[:, 0, 2],
    ))


def write_history(path: Path, history: tuple[ULNewtonIteration, ...]) -> None:
    fields = (
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {name: getattr(item, name) for name in fields} for item in history)


def plot_surface_cloud(
        coordinates: np.ndarray,
        values: np.ndarray,
        shape: tuple[int, int, int] | None,
        grid_indices: np.ndarray | None,
        label: str,
        path: Path,
        cmap: str,
        cells: tuple[object, ...] = (),
        ) -> None:
    lower = float(np.min(values))
    upper = float(np.max(values))
    if np.isclose(lower, upper):
        padding = max(1.0, abs(lower)) * 1.0e-12
        lower, upper = lower - padding, upper + padding
    norm = Normalize(vmin=lower, vmax=upper)
    color_map = plt.get_cmap(cmap)
    figure = plt.figure(figsize=(8.2, 5.4), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    if shape is not None:
        if grid_indices is None:
            raise RuntimeError("structured grid indices are missing")
        coordinate_grid = np.empty(shape + (3,))
        value_grid = np.empty(shape)
        coordinate_grid[tuple(grid_indices.T)] = np.asarray(coordinates)
        value_grid[tuple(grid_indices.T)] = np.asarray(values)
        faces = (
            (coordinate_grid[0], value_grid[0]),
            (coordinate_grid[-1], value_grid[-1]),
            (coordinate_grid[:, 0], value_grid[:, 0]),
            (coordinate_grid[:, -1], value_grid[:, -1]),
            (coordinate_grid[:, :, 0], value_grid[:, :, 0]),
            (coordinate_grid[:, :, -1], value_grid[:, :, -1]),
        )
        for points, face_values in faces:
            axis.plot_surface(
                points[..., 0], points[..., 1], points[..., 2],
                facecolors=color_map(norm(face_values)), linewidth=0.0,
                antialiased=True, shade=False)
    else:
        face_templates = {
            "tetra": ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)),
            "hexahedron": (
                (0, 1, 2, 3), (4, 7, 6, 5),
                (0, 4, 5, 1), (1, 5, 6, 2),
                (2, 6, 7, 3), (3, 7, 4, 0),
            ),
        }
        face_counts: dict[tuple[int, ...], tuple[int, np.ndarray]] = {}
        for block in cells:
            templates = face_templates.get(block.cell_type)
            if templates is None:
                continue
            for connectivity in block.connectivity:
                for template in templates:
                    face = np.asarray(connectivity[list(template)], dtype=int)
                    key = tuple(sorted(int(node) for node in face))
                    count, _ = face_counts.get(key, (0, face))
                    face_counts[key] = (count+1, face)
        triangles = []
        for count, face in face_counts.values():
            if count != 1:
                continue
            if len(face) == 3:
                triangles.append(face)
            else:
                triangles.extend((face[[0, 1, 2]], face[[0, 2, 3]]))
        if not triangles:
            raise ValueError("mesh has no supported exterior surface faces")
        triangles = np.asarray(triangles, dtype=int)
        face_values = np.mean(np.asarray(values)[triangles], axis=1)
        collection = Poly3DCollection(
            np.asarray(coordinates)[triangles],
            facecolors=color_map(norm(face_values)),
            linewidths=0.0, antialiased=True)
        axis.add_collection3d(collection)
        coordinate_array = np.asarray(coordinates)
        axis.auto_scale_xyz(
            coordinate_array[:, 0], coordinate_array[:, 1],
            coordinate_array[:, 2])
    axis.set_box_aspect((1, 1, 6), zoom=1.0)
    axis.view_init(elev=18.0, azim=34.0)
    axis.set_axis_off()
    scalar_map = ScalarMappable(norm=norm, cmap=color_map)
    scalar_map.set_array(values)
    figure.colorbar(scalar_map, ax=axis, shrink=0.72, pad=0.01, label=label)
    figure.savefig(path, dpi=220, transparent=True)
    plt.close(figure)


def save_case_result(result: CaseResult, output_root: Path | None = None) -> Path:
    """Write compact fields, histories, VTK, plots, and reproducibility data."""
    config = result.config
    root = config.output_root if output_root is None else Path(output_root)
    angle_degrees = np.degrees(config.twist_radians)
    folder = root / (
        f"{config.method}-UL-{config.mesh_path.stem}-"
        f"{result.setup.discretization.resolution_label}-"
        f"{angle_degrees:g}deg-{config.boundary_enforcement}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    stress_ip = stress_to_voigt(result.sigma)
    pressure_node = project_ip_field(result.setup, result.pressure)
    stress_node = project_ip_field(result.setup, stress_ip)
    np.savez_compressed(
        folder / "fields.npz",
        nodes=result.setup.model.nodes,
        integration_points=result.setup.discretization.integration_points,
        displacement_coefficients=result.u,
        displacement=result.u_node,
        integration_displacement=result.u_ip,
        integration_jacobian=result.J,
        integration_pressure=result.pressure,
        integration_cauchy_stress=stress_ip,
    )
    np.savetxt(folder / "nodes_mm.txt", result.setup.model.nodes)
    write_history(folder / "newton_history.csv", result.history)
    vtk = folder / "displacement_pressure_fields.vtu"
    write_point_data_vtu_3d(
        vtk,
        result.setup.model.nodes,
        result.u_node,
        pressure_node,
        stress_node,
        f"square bar finite torsion: {folder.name}",
        cells=result.setup.discretization.geometry.cells,
    )
    validate_vtu(vtk)

    factors = [0.0]
    displacements = [np.zeros_like(result.setup.model.nodes)]
    pressures = [np.zeros(result.setup.model.number_of_nodes)]
    stresses = [np.zeros((result.setup.model.number_of_nodes, 6))]
    load_rows = []
    for state in result.load_states:
        u_node, _, jacobian, sigma, pressure, energy = recover_state(
            result.setup, state.coefficients)
        factors.append(state.load_factor)
        displacements.append(u_node)
        pressures.append(project_ip_field(result.setup, pressure))
        stresses.append(project_ip_field(result.setup, stress_to_voigt(sigma)))
        load_rows.append({
            "load_factor": state.load_factor,
            "twist_angle_degrees": angle_degrees * state.load_factor,
            "reaction_torque_n_mm": reaction_torque(
                result.setup, state.coefficients, state.load_factor, u_node),
            "strain_energy_n_mm": float(np.dot(
                result.setup.discretization.integration.volumes, energy)),
            "minimum_jacobian": float(np.min(jacobian)),
            "maximum_jacobian": float(np.max(jacobian)),
        })
    save_load_step_fields(
        folder,
        np.asarray(factors),
        np.asarray(displacements),
        np.asarray(pressures),
        np.asarray(stresses),
        cells=result.setup.discretization.geometry.cells,
    )
    with (folder / "torque_twist_history.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        fields = (
            "load_factor", "twist_angle_degrees", "reaction_torque_n_mm",
            "strain_energy_n_mm", "minimum_jacobian", "maximum_jacobian",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(load_rows)
    if config.write_load_step_vtk:
        export_vtk_series(folder, angle_degrees)

    current = result.setup.model.nodes + result.u_node
    plot_surface_cloud(
        current, result.u_node[:, 2], result.setup.discretization.grid_shape,
        result.setup.discretization.grid_indices,
        "$u_z$ [mm]", folder / "axial_displacement_cloud.png", "viridis",
        cells=result.setup.discretization.geometry.cells)
    plot_surface_cloud(
        current, pressure_node, result.setup.discretization.grid_shape,
        result.setup.discretization.grid_indices,
        "pressure [MPa]", folder / "pressure_cloud.png", "coolwarm",
        cells=result.setup.discretization.geometry.cells)

    torque = reaction_torque(result.setup, result.u, 1.0, result.u_node)
    top = result.setup.model.node_sets["z_max"]
    bottom = result.setup.model.node_sets["z_min"]
    target = top_target_displacement(
        result.setup.model, 1.0, config.twist_radians)
    summary = {
        "framework": "src-only",
        "formulation": "updated_lagrangian_spatial_3d",
        "benchmark": "square_bar_finite_torsion",
        "method": config.method,
        "stabilization_mode": METHOD_MODES[config.method][0],
        "stabilization_scale": (
            METHOD_MODES[config.method][1] * config.stabilization_scale),
        "boundary_enforcement": config.boundary_enforcement,
        "linear_solver": "PardisoLinearSystemSolver",
        "assembly_backend": result.setup.assembler.assembly_backend_used,
        "mesh": str(config.mesh_path),
        "mesh_layout": ("structured" if result.setup.discretization.is_structured
                        else "unstructured"),
        "grid_nx_ny_nz": (None if result.setup.discretization.grid_shape is None
                           else list(result.setup.discretization.grid_shape)),
        "nodes": result.setup.model.number_of_nodes,
        "dofs": result.setup.assembler.num_dofs,
        "length_mm": 6.0,
        "cross_section_mm": [1.0, 1.0],
        "twist_angle_degrees": angle_degrees,
        "twist_angle_radians": config.twist_radians,
        "shear_modulus_mpa": config.shear_modulus,
        "bulk_modulus_mpa": config.bulk_modulus,
        "poisson_ratio": (
            (3.0 * config.bulk_modulus - 2.0 * config.shear_modulus)
            / (2.0 * (3.0 * config.bulk_modulus + config.shear_modulus))),
        "penalty_parameter_n_per_mm": result.setup.alpha_pen,
        "reaction_torque_n_mm": torque,
        "strain_energy_n_mm": float(np.dot(
            result.setup.discretization.integration.volumes,
            result.energy_density)),
        "minimum_integration_jacobian": float(np.min(result.J)),
        "maximum_integration_jacobian": float(np.max(result.J)),
        "mean_integration_jacobian": float(np.average(
            result.J,
            weights=result.setup.discretization.integration.volumes)),
        "minimum_integration_pressure_mpa": float(np.min(result.pressure)),
        "maximum_integration_pressure_mpa": float(np.max(result.pressure)),
        "maximum_bottom_displacement_error_mm": float(np.max(
            np.abs(result.u_node[bottom]))),
        "maximum_top_prescribed_displacement_error_mm": float(np.max(
            np.abs(result.u_node[top] - target))),
        "accepted_load_steps": result.accepted_steps,
        "rejected_load_steps": result.rejected_steps,
        "nominal_load_steps": config.load_steps,
        "initial_load_increment": config.initial_load_increment,
        "minimum_load_increment": config.minimum_load_increment,
        "maximum_load_increment": config.maximum_load_increment,
        "target_newton_iterations": config.target_newton_iterations,
        "minimum_load_growth": config.minimum_load_growth,
        "maximum_load_growth": config.maximum_load_growth,
        "load_failure_reduction": config.load_failure_reduction,
        "newton_records": len(result.history),
        "integration_partition_error": result.setup.approx_ip.diagnostics.partition,
        "integration_linear_reproduction_error": result.setup.approx_ip.diagnostics.linear,
        "integration_gradient_reproduction_error": result.setup.approx_ip.diagnostics.gradient,
        "maximum_integration_moment_condition": float(np.max(
            result.setup.approx_ip.moment_condition)),
    }
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return folder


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


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=("all", *METHOD_MODES), default=None,
        help="override METHODS with one method; 'all' uses METHODS")
    parser.add_argument(
        "--mesh", type=Path, default=None,
        help="override MESH_FILES with one mesh")
    parser.add_argument(
        "--twist-degrees", type=float, default=TWIST_DEGREES)
    parser.add_argument("--horizon-factor", type=float, default=HORIZON_FACTOR)
    parser.add_argument("--stabilization-scale", type=float, default=STABILIZATION_SCALE)
    parser.add_argument(
        "--boundary-enforcement", choices=BOUNDARY_ENFORCEMENTS,
        default=BOUNDARY_ENFORCEMENT)
    parser.add_argument("--penalty-factor", type=float, default=PENALTY_FACTOR)
    parser.add_argument("--load-steps", type=int, default=LOAD_STEPS)
    parser.add_argument(
        "--initial-load-increment", type=float,
        default=INITIAL_LOAD_INCREMENT)
    parser.add_argument("--load-increment-growth", type=float, default=LOAD_INCREMENT_GROWTH)
    parser.add_argument("--maximum-load-increment", type=float, default=MAXIMUM_LOAD_INCREMENT)
    parser.add_argument("--minimum-load-increment", type=float, default=MINIMUM_LOAD_INCREMENT)
    parser.add_argument(
        "--target-newton-iterations", type=int,
        default=TARGET_NEWTON_ITERATIONS)
    parser.add_argument(
        "--minimum-load-growth", type=float, default=MINIMUM_LOAD_GROWTH)
    parser.add_argument(
        "--maximum-load-growth", type=float, default=MAXIMUM_LOAD_GROWTH)
    parser.add_argument(
        "--load-failure-reduction", type=float,
        default=LOAD_FAILURE_REDUCTION)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--residual-tolerance", type=float, default=RESIDUAL_TOLERANCE)
    parser.add_argument(
        "--linear-residual-tolerance", type=float,
        default=LINEAR_RESIDUAL_TOLERANCE)
    parser.add_argument("--line-search-reduction", type=float, default=LINE_SEARCH_REDUCTION)
    parser.add_argument("--minimum-step-length", type=float, default=MINIMUM_STEP_LENGTH)
    parser.add_argument("--armijo-coefficient", type=float, default=ARMIJO_COEFFICIENT)
    parser.add_argument("--higher-tangent-step", type=float, default=HIGHER_TANGENT_STEP)
    parser.add_argument(
        "--assembly-backend",
        choices=("taichi_cpu", "taichi_cuda"),
        default=ASSEMBLY_BACKEND,
    )
    parser.add_argument(
        "--assembly-threads", type=int, default=ASSEMBLY_THREADS,
        help="assembly worker threads; 0 selects every available CPU")
    parser.add_argument("--assembly-chunk-size", type=int, default=ASSEMBLY_CHUNK_SIZE)
    parser.add_argument(
        "--write-load-step-vtk",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser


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
    return CaseConfig(
        mesh_path=selected_mesh,
        method=selected_method,
        twist_radians=np.radians(arguments.twist_degrees),
        horizon_factor=arguments.horizon_factor,
        stabilization_scale=arguments.stabilization_scale,
        boundary_enforcement=arguments.boundary_enforcement,
        penalty_factor=arguments.penalty_factor,
        load_steps=arguments.load_steps,
        initial_load_increment=arguments.initial_load_increment,
        load_increment_growth=arguments.load_increment_growth,
        maximum_load_increment=arguments.maximum_load_increment,
        minimum_load_increment=arguments.minimum_load_increment,
        target_newton_iterations=arguments.target_newton_iterations,
        minimum_load_growth=arguments.minimum_load_growth,
        maximum_load_growth=arguments.maximum_load_growth,
        load_failure_reduction=arguments.load_failure_reduction,
        max_iterations=arguments.max_iterations,
        residual_tolerance=arguments.residual_tolerance,
        linear_residual_tolerance=arguments.linear_residual_tolerance,
        line_search_reduction=arguments.line_search_reduction,
        minimum_step_length=arguments.minimum_step_length,
        armijo_coefficient=arguments.armijo_coefficient,
        higher_tangent_step=arguments.higher_tangent_step,
        assembly_backend=arguments.assembly_backend,
        assembly_threads=arguments.assembly_threads,
        assembly_chunk_size=arguments.assembly_chunk_size,
        write_load_step_vtk=arguments.write_load_step_vtk,
        output_root=arguments.output_root,
    )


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
                f"{config.mesh_path}")
            try:
                setup = build_setup(config)
                terminal_log(
                    f"[{method}] setup ready: "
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
