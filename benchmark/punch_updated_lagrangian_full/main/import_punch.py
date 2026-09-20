"""Import, preprocess, and shared data types for the full 3-D punch benchmark.

This module reads the mesh, identifies named boundary groups, constructs the
boundary-free discretization, and defines the shared workflow data types.
Boundary conditions and external loads are declared and applied in
``run_punch.py``.  Internal units are mm, N, and MPa.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np


from approximation.meshfree import RKPM3D, RKPM3DOptions
from approximation.meshfree.geometry import RkpmApproximationData
from core import ComputationalModel, DirichletCondition
from integration import NodalIntegrationData
from materials import UpdatedLagrangianPunchNeoHookean
from preprocessing import MeshData, build_model
from preprocessing.readers import read_msh

if TYPE_CHECKING:
    from assemble import UpdatedLagrangianRKPMAssembler
    from solvers import NonlinearConstraintHandler, ULNewtonIteration


METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}


# ============================================================
# CASE DATA: INPUT -> DISCRETIZATION -> IMPORTED MODEL
# ============================================================


@dataclass(frozen=True)
class PunchInput:
    """Parameters required to build a pressure-independent punch model."""

    mesh_path: Path
    method: str
    μ: float
    κ: float
    horizon_factor: float
    stabilization_scale: float
    higher_tangent_step: float
    assembly_backend: str
    assembly_threads: int
    assembly_chunk_size: int

    def __post_init__(self) -> None:
        mesh_path = Path(self.mesh_path).expanduser().resolve()
        object.__setattr__(self, "mesh_path", mesh_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        if self.method not in METHOD_MODES:
            raise ValueError(f"unknown RKPM method: {self.method}")


@dataclass(frozen=True)
class PunchDiscretization:
    """Gmsh geometry and centered Cartesian nodal integration data."""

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
class PunchImportedModel:
    """Imported geometry, approximations, and material without applied BCs."""

    case: PunchInput
    disc: PunchDiscretization
    model: ComputationalModel
    approx_ip: RkpmApproximationData
    approx_node: RkpmApproximationData
    material: UpdatedLagrangianPunchNeoHookean
    stabilization_mode: str
    stabilization_scale: float


# ============================================================
# SHARED WORKFLOW TYPES: BOUNDARIES, SETUP, CONTROL, RESULT
# ============================================================


@dataclass(frozen=True)
class PunchBoundaryConditions:
    """Researcher-declared essential constraints and pressure boundary."""

    displacement: tuple[DirichletCondition, ...]
    enforcement: str
    penalty_factor: float
    pressure_node_set: str
    pressure_direction: tuple[float, float, float]
    pressure_patch_min: tuple[float, float]
    pressure_patch_max: tuple[float, float]
    load_application: str

    def __post_init__(self) -> None:
        displacement = tuple(self.displacement)
        if not displacement or not all(
                isinstance(condition, DirichletCondition)
                for condition in displacement):
            raise TypeError(
                "displacement must contain DirichletCondition objects")
        object.__setattr__(self, "displacement", displacement)
        if self.enforcement not in ("direct", "penalty"):
            raise ValueError("enforcement must be 'direct' or 'penalty'")
        if not np.isfinite(self.penalty_factor) or self.penalty_factor <= 0.0:
            raise ValueError("penalty_factor must be positive and finite")
        pressure_node_set = str(self.pressure_node_set)
        if not pressure_node_set:
            raise ValueError("pressure_node_set must be a non-empty name")
        object.__setattr__(self, "pressure_node_set", pressure_node_set)
        pressure_direction = np.asarray(self.pressure_direction, dtype=float)
        if (pressure_direction.shape != (3,)
                or not np.all(np.isfinite(pressure_direction))
                or not np.isclose(np.linalg.norm(pressure_direction), 1.0)):
            raise ValueError(
                "pressure_direction must be a finite unit 3-vector")
        object.__setattr__(
            self, "pressure_direction", tuple(map(float, pressure_direction)))
        patch_min = np.asarray(self.pressure_patch_min, dtype=float)
        patch_max = np.asarray(self.pressure_patch_max, dtype=float)
        if (patch_min.shape != (2,) or patch_max.shape != (2,)
                or not np.all(np.isfinite(patch_min))
                or not np.all(np.isfinite(patch_max))
                or np.any(patch_min >= patch_max)):
            raise ValueError(
                "pressure patch bounds must be finite 2-vectors with min < max")
        object.__setattr__(
            self, "pressure_patch_min", tuple(map(float, patch_min)))
        object.__setattr__(
            self, "pressure_patch_max", tuple(map(float, patch_max)))
        if self.load_application not in ("direct", "rkpm"):
            raise ValueError("load_application must be 'direct' or 'rkpm'")


@dataclass(frozen=True)
class PunchSetup:
    """Solver-ready punch problem after run applies boundaries and loads."""

    case: PunchInput
    boundary: PunchBoundaryConditions
    disc: PunchDiscretization
    model: ComputationalModel
    approx_ip: RkpmApproximationData
    approx_node: RkpmApproximationData
    material: UpdatedLagrangianPunchNeoHookean
    assembler: UpdatedLagrangianRKPMAssembler
    constraints: NonlinearConstraintHandler
    f_unit: np.ndarray
    loaded_nodes: np.ndarray
    loaded_area: float
    alpha_pen: float
    stabilization_mode: str
    stabilization_scale: float


@dataclass(frozen=True)
class NewtonControl:
    """Newton, line-search, and adaptive-continuation controls."""

    maximum_iterations: int
    residual_tolerance: float
    linear_residual_tolerance: float
    line_search_reduction: float
    minimum_step_length: float
    armijo_coefficient: float
    nominal_load_steps: int
    initial_load_increment: float | None
    maximum_load_increment: float
    minimum_load_increment: float
    target_newton_iterations: int
    minimum_load_growth: float
    maximum_load_growth: float
    load_failure_reduction: float

    def __post_init__(self) -> None:
        if self.maximum_iterations < 1 or self.nominal_load_steps < 1:
            raise ValueError(
                "maximum_iterations and nominal_load_steps must be positive")
        if self.target_newton_iterations < 1:
            raise ValueError("target_newton_iterations must be positive")
        positive = {
            "residual_tolerance": self.residual_tolerance,
            "linear_residual_tolerance": self.linear_residual_tolerance,
            "maximum_load_increment": self.maximum_load_increment,
            "minimum_load_increment": self.minimum_load_increment,
            "minimum_load_growth": self.minimum_load_growth,
            "maximum_load_growth": self.maximum_load_growth,
        }
        for name, value in positive.items():
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        if (self.initial_load_increment is not None
                and (not np.isfinite(self.initial_load_increment)
                     or self.initial_load_increment <= 0.0)):
            raise ValueError(
                "initial_load_increment must be positive and finite")
        if self.minimum_load_increment > self.maximum_load_increment:
            raise ValueError(
                "minimum_load_increment cannot exceed maximum_load_increment")
        if self.minimum_load_growth > self.maximum_load_growth:
            raise ValueError(
                "minimum_load_growth cannot exceed maximum_load_growth")
        if not 0.0 < self.line_search_reduction < 1.0:
            raise ValueError("line_search_reduction must lie in (0,1)")
        if not 0.0 < self.minimum_step_length <= 1.0:
            raise ValueError("minimum_step_length must lie in (0,1]")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0,1)")
        if not 0.0 < self.load_failure_reduction < 1.0:
            raise ValueError("load_failure_reduction must lie in (0,1)")


@dataclass(frozen=True)
class SolveResult:
    """Equilibrium unknowns and load-path history, without recovered fields."""

    displacement: np.ndarray
    history: tuple[ULNewtonIteration, ...]
    accepted_steps: int
    rejected_steps: int
    reference_pressure_mpa: float
    initial_load_factor: float
    final_load_factor: float
    control: NewtonControl


# ============================================================
# MESH, NODAL INTEGRATION, AND RKPM APPROXIMATIONS
# ============================================================


def import_mesh(mesh_path: Path) -> PunchDiscretization:
    """Read a Cartesian Gmsh mesh and derive centered nodal cells."""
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
        axis[:1], 0.5 * (axis[:-1] + axis[1:]), axis[-1:],
    )) for axis in axes)
    integration_axes = tuple(
        0.5 * (edges[:-1] + edges[1:]) for edges in cell_edges)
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
            widths[:, component] ** 2 / 12.0)
    integration = NodalIntegrationData(
        indices=np.arange(len(X)),
        volumes=np.prod(widths, axis=1),
        first_moments=np.zeros_like(X),
        second_moments=second_moments,
        points=integration_points,
    )

    point_sets = dict(geometry.point_sets)
    boundary_sets = {}
    for component, name in enumerate("xyz"):
        boundary_sets[f"{name}_min"] = np.flatnonzero(
            grid_indices[:, component] == 0)
        boundary_sets[f"{name}_max"] = np.flatnonzero(
            grid_indices[:, component] == len(axes[component]) - 1)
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


def build_model_and_rkpm(
        case: PunchInput,
        ) -> tuple[PunchDiscretization, ComputationalModel,
                   RkpmApproximationData, RkpmApproximationData]:
    """Build the boundary-free model and evaluate RKPM at cells and nodes."""
    disc = import_mesh(case.mesh_path)
    model = build_model(
        disc.geometry,
        nodal_weights=disc.particle_weights,
        integration_data=disc.integration,
        metadata={"case": "punch_updated_lagrangian_full"},
    )
    h = float(np.min(disc.spacing))
    rkpm = RKPM3D(RKPM3DOptions(horizon=case.horizon_factor * h))
    approx_ip = rkpm.evaluate(model, disc.integration_points)
    approx_node = rkpm.evaluate(model)
    return disc, model, approx_ip, approx_node


# ============================================================
# IMPORTED PRESSURE-INDEPENDENT MODEL (NO BOUNDARY CONDITIONS)
# ============================================================


def import_punch(case: PunchInput) -> PunchImportedModel:
    """Import the discretization and material without applying boundaries."""
    # 1. Mesh + nodal integration + RKPM.
    disc, model, approx_ip, approx_node = build_model_and_rkpm(case)

    # 2. Material.
    material = UpdatedLagrangianPunchNeoHookean(case.μ, case.κ)

    # 3. Method-specific stabilization definition.
    stabilization_mode, method_scale = METHOD_MODES[case.method]
    stabilization_scale = method_scale * case.stabilization_scale

    return PunchImportedModel(
        case=case,
        disc=disc,
        model=model,
        approx_ip=approx_ip,
        approx_node=approx_node,
        material=material,
        stabilization_mode=stabilization_mode,
        stabilization_scale=stabilization_scale,
    )
