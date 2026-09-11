"""2-D Cook membrane benchmark using only the solver-independent ``src`` API.

Internal units are mm, N, and MPa. The reference quadrilateral has corners
``A=(0,0)``, ``B=(48,44)``, ``C=(48,60)`` and ``D=(0,44)``. A uniform upward
dead traction acts on ``BC`` and ``AD`` is clamped.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT/"src"))

from approximation.meshfree import RKPM2D, RKPMOptions  # noqa: E402
from assemble import (  # noqa: E402
    UpdatedLagrangianRKPMAssembler,
    assemble_vector_load,
    build_structured_fbar_domains,
)
from core import ComputationalModel, DirichletCondition  # noqa: E402
from data_io.vtk import validate_vtk, write_point_data_vtk  # noqa: E402
from integration import NodalIntegrationData  # noqa: E402
from materials import UpdatedLagrangianNeoHookean  # noqa: E402
from postprocessing import recover_field  # noqa: E402
from preprocessing import MeshData, build_model  # noqa: E402
from preprocessing.readers import read_msh  # noqa: E402
from solvers import (  # noqa: E402
    LinearSystemSolver,
    NonlinearConstraintHandler,
    ULNewtonIteration,
    ULNewtonOptions,
    ULPenaltyConstraints,
    UpdatedLagrangianNewtonSolver,
    build_direct_dof_constraints,
    build_rkpm_dirichlet_constraints,
)


# ============================================================
# CASE DEFINITION
# Modify the active meshes, methods, loading and solver parameters here.
# ============================================================

MESH_FILES = (
    CASE_ROOT/"msh"/"cook_quad4_uniform_5.msh",
    CASE_ROOT/"msh"/"cook_quad4_uniform_9.msh",
    CASE_ROOT/"msh"/"cook_quad4_uniform_13.msh",
    CASE_ROOT/"msh"/"cook_quad4_uniform_17.msh",
)
METHODS = (
    "NIRKPM", "NSRKPM", "NSRKPMDEV", "NSRKPMDEV_FBAR")
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
    "NSRKPMDEV_FBAR": ("isochoric", 1.0),
}
FBAR_METHODS = frozenset(("NSRKPMDEV_FBAR",))

TRACTION = 6.25
MU = 80.1938
KAPPA = 400942.0
BASIS_ORDER = 2
HORIZON_FACTOR = 3.0
STABILIZATION_SCALE = 1.0
BOUNDARY_ENFORCEMENT = "direct"
PENALTY_FACTOR = 1.0e4

LOAD_STEPS = 20
MAX_ITERATIONS = 50
RESIDUAL_TOLERANCE = 1.0e-8
LINEAR_RESIDUAL_TOLERANCE = 1.0e-9
LINE_SEARCH_REDUCTION = 0.5
MINIMUM_STEP_LENGTH = 1.0e-7
ARMIJO_COEFFICIENT = 1.0e-4
HIGHER_TANGENT_STEP = 1.0e-6
ASSEMBLY_BACKEND = "python"
FBAR_DILATATIONAL_RING = 1

OUTPUT_ROOT = CASE_ROOT/"result"
REFERENCE_TIP_DISPLACEMENT = 6.9253


def map_reference_coordinates(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Map the unit square to the Cook membrane reference quadrilateral."""
    xi = np.asarray(xi, dtype=float)
    eta = np.asarray(eta, dtype=float)
    return np.column_stack((48.0*xi, 44.0*xi+44.0*eta-28.0*xi*eta))


def polygon_moments(
        polygon: np.ndarray, center: np.ndarray,
        ) -> tuple[float, np.ndarray, np.ndarray]:
    """Return area and normalized first/second moments about ``center``."""
    polygon = np.asarray(polygon, dtype=float)
    x, y = polygon.T
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x*yn-xn*y
    area = 0.5*float(np.sum(cross))
    if abs(area) < 1.0e-20:
        return 0.0, np.zeros(2), np.zeros((2, 2))
    if area < 0.0:
        area = -area
        cross = -cross
    mean_x = np.sum((x+xn)*cross)/(6.0*area)
    mean_y = np.sum((y+yn)*cross)/(6.0*area)
    mean_xx = np.sum((x*x+x*xn+xn*xn)*cross)/(12.0*area)
    mean_yy = np.sum((y*y+y*yn+yn*yn)*cross)/(12.0*area)
    mean_xy = np.sum((2*x*y+x*yn+xn*y+2*xn*yn)*cross)/(24.0*area)
    first = np.array((mean_x-center[0], mean_y-center[1]))
    second = np.array([
        [mean_xx-2.0*center[0]*mean_x+center[0]**2,
         mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1]],
        [mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1],
         mean_yy-2.0*center[1]*mean_y+center[1]**2],
    ])
    return area, first, second


@dataclass(frozen=True)
class CaseConfig:
    """Inputs defining one method/mesh/traction calculation."""

    mesh_path: Path = MESH_FILES[0]
    method: str = METHODS[2]
    basis_order: int = BASIS_ORDER
    horizon_factor: float = HORIZON_FACTOR
    stabilization_scale: float = STABILIZATION_SCALE
    traction: float = TRACTION
    shear_modulus: float = MU
    bulk_modulus: float = KAPPA
    poisson_ratio: float | None = None
    boundary_enforcement: str = BOUNDARY_ENFORCEMENT
    penalty_factor: float = PENALTY_FACTOR
    load_steps: int = LOAD_STEPS
    max_iterations: int = MAX_ITERATIONS
    residual_tolerance: float = RESIDUAL_TOLERANCE
    linear_residual_tolerance: float = LINEAR_RESIDUAL_TOLERANCE
    line_search_reduction: float = LINE_SEARCH_REDUCTION
    minimum_step_length: float = MINIMUM_STEP_LENGTH
    armijo_coefficient: float = ARMIJO_COEFFICIENT
    higher_tangent_step: float = HIGHER_TANGENT_STEP
    assembly_backend: str = ASSEMBLY_BACKEND
    fbar_dilatational_ring: int = FBAR_DILATATIONAL_RING

    def __post_init__(self) -> None:
        mesh_path = Path(self.mesh_path).expanduser().resolve()
        object.__setattr__(self, "mesh_path", mesh_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        if self.method not in METHOD_MODES:
            raise ValueError(f"unknown RKPM method: {self.method}")
        if self.basis_order not in (1, 2):
            raise ValueError("basis_order must be 1 or 2")
        if self.boundary_enforcement not in ("direct", "penalty"):
            raise ValueError("boundary_enforcement must be direct or penalty")
        if self.horizon_factor <= 0.0:
            raise ValueError("horizon_factor must be positive")
        if self.shear_modulus <= 0.0 or self.bulk_modulus <= 0.0:
            raise ValueError("material moduli must be positive")
        if self.poisson_ratio is not None and not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in (-1, 0.5)")
        if self.load_steps < 1 or self.max_iterations < 1:
            raise ValueError("iteration counts must be positive")
        if self.linear_residual_tolerance <= 0.0:
            raise ValueError("linear_residual_tolerance must be positive")
        if self.fbar_dilatational_ring < 1:
            raise ValueError("fbar_dilatational_ring must be at least one")

    @property
    def effective_bulk_modulus(self) -> float:
        if self.poisson_ratio is None:
            return self.bulk_modulus
        return (2.0*self.shear_modulus*(1.0+self.poisson_ratio)
                /(3.0*(1.0-2.0*self.poisson_ratio)))


@dataclass(frozen=True)
class CookDiscretization:
    """Gmsh geometry and centered nodal integration for one Cook grid."""

    geometry: MeshData
    integration_points: np.ndarray
    integration: NodalIntegrationData
    particle_weights: np.ndarray
    parametric_nodes: np.ndarray
    grid_indices: np.ndarray
    nx: int
    ny: int
    spacing: np.ndarray

    def grid_node(self, i: int, j: int) -> int:
        matches = np.flatnonzero(
            (self.grid_indices[:, 0] == i) & (self.grid_indices[:, 1] == j))
        if matches.size != 1:
            raise ValueError(f"missing structured node ({i}, {j})")
        return int(matches[0])


@dataclass(frozen=True)
class CookSetup:
    """Traction-independent objects reused by the nonlinear solve."""

    config: CaseConfig
    disc: CookDiscretization
    model: ComputationalModel
    approx_ip: object
    approx_node: object
    material: UpdatedLagrangianNeoHookean
    assembler: UpdatedLagrangianRKPMAssembler
    constraints: NonlinearConstraintHandler
    f_unit: np.ndarray
    loaded_nodes: np.ndarray
    loaded_length: float
    penalty_parameter: float


@dataclass(frozen=True)
class CaseResult:
    """Recovered fields and continuation history for a converged case."""

    config: CaseConfig
    setup: CookSetup
    u: np.ndarray
    u_node: np.ndarray
    u_ip: np.ndarray
    J: np.ndarray
    stress: np.ndarray
    pressure: np.ndarray
    history: tuple[ULNewtonIteration, ...]
    elapsed_seconds: float = 0.0
    raw_pressure: np.ndarray | None = None
    raw_stress: np.ndarray | None = None
    J_bar: np.ndarray | None = None
    p_raw: np.ndarray | None = None
    p_bar: np.ndarray | None = None
    p_eff: np.ndarray | None = None
    fbar_domain_size: np.ndarray | None = None
    fbar_domain_volume: np.ndarray | None = None
    fbar_determinant_error: float = 0.0

    @property
    def tip_vertical_displacement(self) -> float:
        tip = self.setup.disc.grid_node(self.setup.disc.nx, self.setup.disc.ny)
        return float(self.u_node[tip, 1])


def _centered_integration(
        nodes: np.ndarray, parametric: np.ndarray, nx: int, ny: int,
        ) -> tuple[np.ndarray, NodalIntegrationData]:
    count = len(nodes)
    points = np.zeros_like(nodes)
    volume = np.zeros(count)
    first = np.zeros_like(nodes)
    second = np.zeros((count, 2, 2))
    for node, (xi, eta) in enumerate(parametric):
        xi0, xi1 = max(0.0, xi-0.5/nx), min(1.0, xi+0.5/nx)
        eta0, eta1 = max(0.0, eta-0.5/ny), min(1.0, eta+0.5/ny)
        corners = np.array(((xi0, eta0), (xi1, eta0),
                            (xi1, eta1), (xi0, eta1)))
        polygon = map_reference_coordinates(corners[:, 0], corners[:, 1])
        area, offset, _ = polygon_moments(polygon, nodes[node])
        centroid = nodes[node]+offset
        _, centered_first, centered_second = polygon_moments(polygon, centroid)
        volume[node] = area
        points[node] = centroid
        first[node] = centered_first
        second[node] = 0.5*(centered_second+centered_second.T)
    integration = NodalIntegrationData(
        np.arange(count), volume, first, second)
    return points, integration


def import_mesh(mesh_path: Path) -> CookDiscretization:
    """Read a generated Cook mesh and derive centered physical nodal cells."""
    source = read_msh(mesh_path, dimension=2)
    nodes = source.points
    xi = nodes[:, 0]/48.0
    denominator = 44.0-28.0*xi
    eta = (nodes[:, 1]-44.0*xi)/denominator
    xi_levels = np.unique(np.round(xi, 12))
    nx = len(xi_levels)-1
    if nx < 2 or len(nodes) % (nx+1):
        raise ValueError("Cook mesh does not form a structured parametric grid")
    ny = len(nodes)//(nx+1)-1
    grid_indices = np.column_stack((
        np.rint(xi*nx).astype(int), np.rint(eta*ny).astype(int)))
    if (ny < 2 or np.any(np.abs(xi-grid_indices[:, 0]/nx) > 1.0e-10)
            or np.any(np.abs(eta-grid_indices[:, 1]/ny) > 1.0e-10)):
        raise ValueError("Cook mesh nodes are not on the expected mapped grid")
    flat = np.ravel_multi_index(grid_indices.T, (nx+1, ny+1))
    if np.unique(flat).size != len(nodes):
        raise ValueError("Cook mesh contains duplicate parametric grid nodes")
    point_sets = dict(source.point_sets)
    point_sets["left"] = np.flatnonzero(grid_indices[:, 0] == 0)
    point_sets["right"] = np.flatnonzero(grid_indices[:, 0] == nx)
    point_sets["boundary"] = np.unique(np.concatenate((
        np.flatnonzero(grid_indices[:, 0] == 0),
        np.flatnonzero(grid_indices[:, 0] == nx),
        np.flatnonzero(grid_indices[:, 1] == 0),
        np.flatnonzero(grid_indices[:, 1] == ny))))
    geometry = MeshData(
        points=nodes, cells=source.cells,
        point_sets=point_sets, cell_sets=source.cell_sets)
    parametric = np.column_stack((xi, eta))
    integration_points, integration = _centered_integration(
        nodes, parametric, nx, ny)
    spacing = np.array((48.0/nx, 44.0/ny))
    return CookDiscretization(
        geometry=geometry,
        integration_points=integration_points,
        integration=integration,
        particle_weights=integration.volumes.copy(),
        parametric_nodes=parametric,
        grid_indices=grid_indices,
        nx=nx,
        ny=ny,
        spacing=spacing,
    )


def build_model_and_discretization(
        config: CaseConfig,
        ) -> tuple[CookDiscretization, ComputationalModel]:
    disc = import_mesh(config.mesh_path)
    model = build_model(
        disc.geometry,
        nodal_weights=disc.particle_weights,
        integration_data=disc.integration,
        boundary_conditions=(DirichletCondition("left", (0, 1), 0.0),),
        metadata={"case": "cook_membrane_updated_lagrangian"},
    )
    return disc, model


def evaluate_rkpm(model: ComputationalModel, disc: CookDiscretization,
                  config: CaseConfig):
    horizon = config.horizon_factor*float(np.max(disc.spacing))
    rkpm = RKPM2D(RKPMOptions(
        horizon=horizon, order=config.basis_order))
    return rkpm.evaluate(model, disc.integration_points), rkpm.evaluate(model)


def build_unit_traction_load(
        model: ComputationalModel, approx_node, disc: CookDiscretization,
        ) -> tuple[np.ndarray, np.ndarray, float]:
    loaded = np.asarray(model.node_sets["right"], dtype=int)
    loaded = loaded[np.argsort(model.nodes[loaded, 1])]
    coordinates = model.nodes[loaded, 1]
    faces = np.empty(loaded.size+1)
    faces[0], faces[-1] = 44.0, 60.0
    faces[1:-1] = 0.5*(coordinates[:-1]+coordinates[1:])
    weights = np.zeros(model.number_of_nodes)
    traction = np.zeros((model.number_of_nodes, 2))
    weights[loaded] = np.diff(faces)
    traction[loaded, 1] = 1.0
    f_unit = assemble_vector_load(
        model.number_of_nodes, 2,
        approx_node.supports, approx_node.values,
        weights, traction, loaded)
    return f_unit, loaded, float(np.sum(weights))


def build_constraints(config: CaseConfig, model: ComputationalModel,
                      approx_node) -> tuple[NonlinearConstraintHandler, float]:
    size = 2*model.number_of_nodes
    if config.boundary_enforcement == "direct":
        fixed = build_direct_dof_constraints(model, field_dimension=2)
        return NonlinearConstraintHandler(
            size, fixed_dofs=fixed.dofs,
            prescribed_values=fixed.values), 0.0
    linear = build_rkpm_dirichlet_constraints(
        model, approx_node, field_dimension=2)
    penalty_parameter = config.penalty_factor*config.effective_bulk_modulus
    penalty = ULPenaltyConstraints(
        linear.matrix, linear.values, penalty_parameter)
    return NonlinearConstraintHandler(
        size, penalty_constraints=penalty), penalty_parameter


def build_setup(config: CaseConfig) -> CookSetup:
    """Construct the complete traction-independent src computation graph."""
    disc, model = build_model_and_discretization(config)
    approx_ip, approx_node = evaluate_rkpm(model, disc, config)
    material = UpdatedLagrangianNeoHookean(
        config.shear_modulus, config.effective_bulk_modulus)
    mode, method_scale = METHOD_MODES[config.method]
    fbar_domains = None
    if config.method in FBAR_METHODS:
        fbar_domains = build_structured_fbar_domains(
            disc.grid_indices,
            disc.integration.volumes,
            ring_depth=config.fbar_dilatational_ring)
    assembler = UpdatedLagrangianRKPMAssembler(
        model, approx_ip, material,
        stabilization_mode=mode,
        stabilization_scale=method_scale*config.stabilization_scale,
        higher_tangent_step=config.higher_tangent_step,
        fbar_domains=fbar_domains,
        assembly_backend=config.assembly_backend,
    )
    constraints, penalty_parameter = build_constraints(
        config, model, approx_node)
    f_unit, loaded_nodes, loaded_length = build_unit_traction_load(
        model, approx_node, disc)
    return CookSetup(
        config, disc, model, approx_ip, approx_node, material, assembler,
        constraints, f_unit, loaded_nodes, loaded_length, penalty_parameter)


def build_newton_options(config: CaseConfig) -> ULNewtonOptions:
    return ULNewtonOptions(
        load_steps=1,
        maximum_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
        line_search_reduction=config.line_search_reduction,
        minimum_step_length=config.minimum_step_length,
        armijo_coefficient=config.armijo_coefficient,
    )


def terminal_log(message: str) -> None:
    os.write(2, (message+"\n").encode("utf-8"))


def log_fbar_domain_summary(setup: CookSetup) -> None:
    domains = setup.assembler.fbar_domains
    if domains is None:
        return
    sizes = domains.domain_sizes
    terminal_log(
        f"[{setup.config.method}] F-bar domains: ring={domains.ring_depth}, "
        f"count={domains.number_of_domains}, size="
        f"{np.min(sizes)}/{np.mean(sizes):.2f}/{np.max(sizes)} "
        "(min/mean/max)")


def continue_load(
        setup: CookSetup, u_start: np.ndarray | None = None,
        proportional_predictor: bool = False,
        ) -> tuple[np.ndarray, tuple[ULNewtonIteration, ...]]:
    """Advance to full traction using fixed load increments.

    ``u_start`` may provide a first-load-point predictor.  When
    ``proportional_predictor`` is enabled, each later fixed load point uses a
    secant extrapolation from the two preceding equilibria.  This changes only
    Newton's initial guess, not the prescribed load points.
    """
    config = setup.config
    u = (np.zeros((setup.model.number_of_nodes, 2))
         if u_start is None else np.asarray(u_start, dtype=float).copy())
    previous_converged = np.zeros_like(u)
    history: list[ULNewtonIteration] = []
    external = config.traction*setup.f_unit
    load_increment = 1.0/config.load_steps
    solver = UpdatedLagrangianNewtonSolver(
        setup.assembler,
        external,
        constraints=setup.constraints,
        linear_solver=LinearSystemSolver(
            residual_tolerance=config.linear_residual_tolerance,
            equilibrate=True),
        options=build_newton_options(config),
    )
    for load_step in range(1, config.load_steps+1):
        previous_factor = (load_step-1)*load_increment
        target_factor = load_step*load_increment
        trial = u
        if proportional_predictor and load_step > 1:
            trial = u+(u-previous_converged)
        current_converged = u
        solution = solver.solve(
            trial, initial_load_factor=previous_factor,
            final_load_factor=target_factor)
        previous_converged = current_converged
        u = solution.displacement_coefficients
        history.extend(replace(item, load_step=load_step)
                       for item in solution.iterations)
        iterations = solution.iterations[-1].iteration
        terminal_log(
            f"[{config.method}] step={load_step:03d}/{config.load_steps:03d} "
            f"lambda={target_factor:.6f} iterations={iterations}")
    return u, tuple(history)


def recover_state(
        setup: CookSetup, u: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recover displacement, plane-strain ``J``, Cauchy stress and pressure."""
    u_node = recover_field(
        setup.approx_node.supports, setup.approx_node.values, u)
    u_ip = recover_field(
        setup.approx_ip.supports, setup.approx_ip.values, u)
    count = len(setup.approx_ip.supports)
    jacobian = np.empty(count)
    stress = np.empty((count, 3, 3))
    for point, (support, gradient) in enumerate(zip(
            setup.approx_ip.supports, setup.approx_ip.gradients)):
        deformation = np.eye(3)
        deformation[:2, :2] += u[support].T @ gradient
        response = setup.material.evaluate(deformation)
        jacobian[point] = response.jacobian
        stress[point] = response.cauchy
    pressure = -np.trace(stress, axis1=1, axis2=2)/3.0
    return u_node, u_ip, jacobian, stress, pressure


def run_case(
        config: CaseConfig, setup: CookSetup | None = None,
        u_start: np.ndarray | None = None,
        proportional_predictor: bool = False,
        ) -> CaseResult:
    started = time.perf_counter()
    setup = build_setup(config) if setup is None else setup
    u, history = continue_load(
        setup, u_start=u_start,
        proportional_predictor=proportional_predictor)
    u_node, u_ip, jacobian, raw_stress, raw_pressure = recover_state(setup, u)
    stress = raw_stress.copy()
    pressure = raw_pressure.copy()
    J_bar = jacobian.copy()
    p_raw = np.array([
        setup.material.volumetric_response(J).pressure for J in jacobian])
    p_bar = p_raw.copy()
    p_eff = p_raw.copy()
    domain_size = np.ones(jacobian.size, dtype=int)
    domain_volume = setup.disc.integration.volumes.copy()
    determinant_error = 0.0
    if setup.assembler.fbar_domains is not None:
        fbar = setup.assembler.evaluate_fbar_state(u)
        J_bar = fbar.projected_jacobian
        p_raw = fbar.raw_pressure
        p_bar = fbar.projected_pressure
        p_eff = fbar.effective_pressure
        domain_size = fbar.domain_size
        domain_volume = fbar.domain_volume
        determinant_error = fbar.determinant_reconstruction_error
        # p_eff is the source-cell pressure exactly equivalent to the
        # overlapping-domain volume residual.
        stress += (p_eff-p_raw)[:, None, None]*np.eye(3)
        pressure = -np.trace(stress, axis1=1, axis2=2)/3.0
    return CaseResult(
        config=config, setup=setup, u=u, u_node=u_node, u_ip=u_ip,
        J=jacobian, stress=stress, pressure=pressure, history=history,
        elapsed_seconds=time.perf_counter()-started,
        raw_pressure=raw_pressure, raw_stress=raw_stress,
        J_bar=J_bar, p_raw=p_raw, p_bar=p_bar, p_eff=p_eff,
        fbar_domain_size=domain_size,
        fbar_domain_volume=domain_volume,
        fbar_determinant_error=determinant_error)


def write_history(path: Path, history: tuple[ULNewtonIteration, ...]) -> None:
    fields = (
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {name: getattr(item, name) for name in fields} for item in history)


def pressure_oscillation_metric(
        disc: CookDiscretization, pressure: np.ndarray) -> float:
    """Return the normalized nearest-neighbour pressure-jump metric."""
    values = np.asarray(pressure, dtype=float)
    if values.shape != (disc.grid_indices.shape[0],):
        raise ValueError("pressure field has an invalid shape")
    lookup = {tuple(index): point
              for point, index in enumerate(disc.grid_indices)}
    squared_jumps = 0.0
    for point, index in enumerate(disc.grid_indices):
        for axis in range(index.size):
            neighbour = index.copy()
            neighbour[axis] += 1
            other = lookup.get(tuple(neighbour))
            if other is not None:
                squared_jumps += (values[point]-values[other])**2
    return float(np.sqrt(
        squared_jumps/(np.dot(values, values)+np.finfo(float).eps)))


def case_folder_name(config: CaseConfig, disc: CookDiscretization) -> str:
    """Return the result-folder name for one config/discretization pair."""
    material_suffix = ("" if config.poisson_ratio is None
                       else f"-nu{config.poisson_ratio:g}")
    horizon_suffix = (
        "" if np.isclose(config.horizon_factor, HORIZON_FACTOR)
        else f"-horizon{config.horizon_factor:g}")
    fbar_suffix = (
        f"-fbar-ring{config.fbar_dilatational_ring}"
        if config.method in FBAR_METHODS else "")
    return (
        f"{config.method}-UL-Cook-{disc.nx}x{disc.ny}-"
        f"traction{config.traction:g}{material_suffix}-"
        f"{config.boundary_enforcement}-basis-p{config.basis_order}"
        f"{horizon_suffix}{fbar_suffix}")


def result_folder_name(result: CaseResult) -> str:
    return case_folder_name(result.config, result.setup.disc)


def save_case_result(result: CaseResult, output_root: Path = OUTPUT_ROOT) -> Path:
    """Write compact fields, history, common VTK and reproducibility metadata."""
    folder = Path(output_root)/result_folder_name(result)
    folder.mkdir(parents=True, exist_ok=True)
    stress_voigt = np.column_stack((
        result.stress[:, 0, 0], result.stress[:, 1, 1],
        result.stress[:, 2, 2], result.stress[:, 0, 1]))
    raw_stress = result.stress if result.raw_stress is None else result.raw_stress
    raw_stress_voigt = np.column_stack((
        raw_stress[:, 0, 0], raw_stress[:, 1, 1],
        raw_stress[:, 2, 2], raw_stress[:, 0, 1]))
    J_bar = result.J if result.J_bar is None else result.J_bar
    p_raw = (np.array([
        result.setup.material.volumetric_response(J).pressure for J in result.J])
        if result.p_raw is None else result.p_raw)
    p_bar = p_raw if result.p_bar is None else result.p_bar
    p_eff = p_raw if result.p_eff is None else result.p_eff
    domain_size = (np.ones(result.J.size, dtype=int)
                   if result.fbar_domain_size is None
                   else result.fbar_domain_size)
    domain_volume = (result.setup.disc.integration.volumes
                     if result.fbar_domain_volume is None
                     else result.fbar_domain_volume)
    np.savez_compressed(
        folder/"fields.npz",
        nodes=result.setup.model.nodes,
        integration_points=result.setup.disc.integration_points,
        displacement_coefficients=result.u,
        displacement=result.u_node,
        integration_displacement=result.u_ip,
        integration_jacobian=result.J,
        J_raw=result.J,
        J_bar=J_bar,
        p_raw=p_raw,
        p_bar=p_bar,
        p_eff=p_eff,
        fbar_domain_size=domain_size,
        fbar_domain_volume=domain_volume,
        integration_pressure=result.pressure,
        integration_pressure_raw=(result.pressure if result.raw_pressure is None
                                  else result.raw_pressure),
        integration_cauchy_stress=stress_voigt,
        integration_cauchy_stress_raw=raw_stress_voigt,
    )
    write_history(folder/"newton_history.csv", result.history)
    vtk = folder/"displacement_pressure_fields.vtk"
    write_point_data_vtk(
        vtk, result.setup.disc.integration_points, result.u_ip,
        result.pressure, f"Cook membrane: {result_folder_name(result)}")
    validate_vtk(vtk, cell_data=False)
    config, setup, disc = result.config, result.setup, result.setup.disc
    bulk = config.effective_bulk_modulus
    poisson = (3.0*bulk-2.0*config.shear_modulus)/(
        2.0*(3.0*bulk+config.shear_modulus))
    reference_tip = (REFERENCE_TIP_DISPLACEMENT
                     if config.poisson_ratio is None else None)
    tip_error = (None if reference_tip is None else
                 100.0*abs(result.tip_vertical_displacement-reference_tip)
                 /reference_tip)
    summary = {
        "framework": "src-only",
        "formulation": "updated_lagrangian_spatial_2d_plane_strain",
        "method": config.method,
        "basis_order": config.basis_order,
        "horizon_factor": config.horizon_factor,
        "stabilization_mode": METHOD_MODES[config.method][0],
        "stabilization_scale": (
            METHOD_MODES[config.method][1]*config.stabilization_scale),
        "fbar_enabled": setup.assembler.fbar_domains is not None,
        "fbar_formulation": (
            "overlapping_nodal_dilatational_domain"
            if setup.assembler.fbar_domains is not None else None),
        "fbar_dilatational_ring": (
            setup.assembler.fbar_domains.ring_depth
            if setup.assembler.fbar_domains is not None else None),
        "fbar_domain_count": (
            setup.assembler.fbar_domains.number_of_domains
            if setup.assembler.fbar_domains is not None else 0),
        "mesh": str(config.mesh_path),
        "grid_nx_ny": [disc.nx, disc.ny],
        "nodes": setup.model.number_of_nodes,
        "dofs": setup.assembler.num_dofs,
        "traction_n_per_mm": config.traction,
        "loaded_length_mm": setup.loaded_length,
        "integrated_vertical_load_n": config.traction*setup.loaded_length,
        "shear_modulus_mpa": config.shear_modulus,
        "bulk_modulus_mpa": bulk,
        "poisson_ratio": poisson,
        "boundary_enforcement": config.boundary_enforcement,
        "penalty_parameter": setup.penalty_parameter,
        "assembly_backend": setup.assembler.assembly_backend_used,
        "tip_vertical_displacement_mm": result.tip_vertical_displacement,
        "reference_tip_vertical_displacement_mm": reference_tip,
        "tip_relative_error_percent": tip_error,
        "minimum_integration_jacobian": float(np.min(result.J)),
        "maximum_integration_jacobian": float(np.max(result.J)),
        "minimum_fbar_jacobian": float(np.min(J_bar)),
        "maximum_fbar_jacobian": float(np.max(J_bar)),
        "minimum_p_raw_tension_positive_mpa": float(np.min(p_raw)),
        "maximum_p_raw_tension_positive_mpa": float(np.max(p_raw)),
        "minimum_p_bar_tension_positive_mpa": float(np.min(p_bar)),
        "maximum_p_bar_tension_positive_mpa": float(np.max(p_bar)),
        "minimum_p_eff_tension_positive_mpa": float(np.min(p_eff)),
        "maximum_p_eff_tension_positive_mpa": float(np.max(p_eff)),
        "pressure_oscillation_raw": pressure_oscillation_metric(disc, p_raw),
        "pressure_oscillation_target": pressure_oscillation_metric(disc, p_bar),
        "pressure_oscillation_active": pressure_oscillation_metric(disc, p_eff),
        "minimum_projected_pressure_mpa": float(np.min(result.pressure)),
        "maximum_projected_pressure_mpa": float(np.max(result.pressure)),
        "minimum_raw_pressure_mpa": float(np.min(
            result.pressure if result.raw_pressure is None else result.raw_pressure)),
        "maximum_raw_pressure_mpa": float(np.max(
            result.pressure if result.raw_pressure is None else result.raw_pressure)),
        "load_steps": config.load_steps,
        "load_increment": 1.0/config.load_steps,
        "integration_partition_error": setup.approx_ip.diagnostics.partition,
        "integration_linear_reproduction_error": setup.approx_ip.diagnostics.linear,
        "integration_gradient_reproduction_error": setup.approx_ip.diagnostics.gradient,
        "maximum_integration_moment_condition": float(np.max(
            setup.approx_ip.moment_condition)),
        "cell_area_total_mm2": float(np.sum(disc.integration.volumes)),
        "centered_cell_first_moment_max": float(np.max(np.abs(
            disc.integration.first_moments))),
        "elapsed_seconds": result.elapsed_seconds,
        "minimum_fbar_domain_size": int(np.min(domain_size)),
        "maximum_fbar_domain_size": int(np.max(domain_size)),
        "minimum_fbar_domain_volume_mm2": float(np.min(domain_volume)),
        "maximum_fbar_domain_volume_mm2": float(np.max(domain_volume)),
        "maximum_fbar_determinant_reconstruction_error": float(
            result.fbar_determinant_error),
    }
    (folder/"summary.json").write_text(
        json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return folder


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    terminal_log(
        "Starting 2-D updated-Lagrangian Cook analysis "
        f"({len(MESH_FILES)} meshes, {len(METHODS)} methods, "
        f"basis order {BASIS_ORDER})")
    for mesh_path in MESH_FILES:
        for method in METHODS:
            config = CaseConfig(mesh_path=mesh_path, method=method)
            terminal_log(f"[{method}] building src model from {mesh_path.name}")
            setup = build_setup(config)
            log_fbar_domain_summary(setup)
            result = run_case(config, setup)
            folder = save_case_result(result)
            terminal_log(
                f"[{method}] {setup.disc.nx}x{setup.disc.ny}: "
                f"uy(C)={result.tip_vertical_displacement:.8f} mm, "
                f"J_min={np.min(result.J):.8f} -> {folder}")


if __name__ == "__main__":
    main()
