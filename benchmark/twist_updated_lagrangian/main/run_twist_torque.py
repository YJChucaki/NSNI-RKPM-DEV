"""3-D square-bar finite torsion driven by a top-face torque.

Internal units are mm, N, and MPa.

Geometry
--------
The reference bar and its node sets are read from ``mesh_path``.  Its length,
top-face centroid, area weights, and polar moment are derived from that mesh.

Boundary conditions
-------------------
The displacement components selected by ``scheme.fixed_components`` are fixed
to ``scheme.fixed_value`` on ``scheme.fixed_node_set``.  Two enforcement modes
are available:

``direct`` (default)
    The RKPM coefficient DOFs of those nodes are prescribed exactly and
    eliminated from every linearized system, so the case is solved on the
    free coefficients only.
``rkpm_penalty``
    The reconstructed nodal Dirichlet surface is enforced through a quadratic
    penalty stiffness ``alpha_p C^T C``.

The distinct ``scheme.torque_node_set`` remains traction-free apart from the
applied end torque.

Loading
-------
Area-weighted tangential nodal forces have zero resultant force and unit
z-moment about the top centroid.  Scaling by ``torque_n_mm`` and the load
factor gives the external load.  Follower mode evaluates its direction at
every Newton and line-search trial state and supplies its consistent external
tangent; dead mode keeps the reference direction fixed.

Governing equations
-------------------
The updated-Lagrangian equilibrium problem is
``R(c, lambda) = f_int(c) + R_bc(c) - f_ext(c, lambda) = 0`` with
``K_T = K_int + K_bc - partial(f_ext)/partial(c)``, where ``c`` are RKPM
coefficients and ``R_bc`` is empty for ``direct`` enforcement or the penalty
residual ``alpha_p C^T (C c - u_bar)`` for ``rkpm_penalty``.  The external
load tangent vanishes for a dead load.

Computational sequence
----------------------
1. Read the mesh and build the computational model.
2. Evaluate RKPM approximations and construct material and assembler objects.
3. Build the boundary constraints selected by the scheme and the unit torque
   load.
4. Continue equilibrium with the selected Newton or arc-length strategy.
5. Recover nodal/integration fields and torque-equilibrium diagnostics.
6. Export fields, histories, VTK data, plots, and reproducibility metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix


MAIN_DIR = Path(__file__).resolve().parent
CASE_ROOT = MAIN_DIR.parent
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CASE_ROOT))
sys.path.insert(0, str(MAIN_DIR))

from approximation.meshfree import RKPM3D, RKPM3DOptions
from assemble import UpdatedLagrangianRKPMAssembler
from core import ComputationalModel, DirichletCondition
from data_io.vtk import validate_vtu, write_point_data_vtu_3d
from export_twist_vtk_series import (
    load_load_step_fields,
    save_load_step_fields,
)
from materials import UpdatedLagrangianNeoHookean
from postprocessing import recover_field
from preprocessing import build_model
from solvers import (
    KrylovLinearSystemSolver,
    LinearSystemSolver,
    NonlinearConstraintHandler,
    PardisoLinearSystemSolver,
    ULArcLengthIteration,
    ULArcLengthOptions,
    ULExternalLoadState,
    ULNewtonConvergenceError,
    ULNewtonIteration,
    ULNewtonOptions,
    ULNewtonResidual,
    ULPenaltyConstraints,
    UpdatedLagrangianArcLengthSolver,
    UpdatedLagrangianNewtonSolver,
    build_direct_dof_constraints,
    build_rkpm_dirichlet_constraints,
)

# Reuse the validated twist-benchmark framework unchanged.
from run_twist import (  # noqa: E402
    TwistDiscretization,
    constraint_reactions,
    import_mesh,
    plot_surface_cloud,
    project_ip_field,
    recover_state,
    stress_to_voigt,
    terminal_log,
)


# ============================================================
# CASE DEFINITION
# Modify the active geometry, loading, approximation, boundary, and solver
# choices here.  Command-line options can override these values for batch runs.
# ============================================================

# Meshes and methods
MESH_FILES = (
    # CASE_ROOT / "msh" / "twist_tet4_uniform_3x3x5.msh",
    CASE_ROOT / "msh" / "twist_tet4_nonuniform_5x5x30.msh",
    # CASE_ROOT / "msh" / "twist_tet4_uniform_5x5x30.msh",
    # CASE_ROOT / "msh" / "twist_tet4_nonuniform_9x9x41.msh",
)

METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
# METHODS = ("NSRKPM",)

METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}

# Torque path (N*mm)
# The default mesh has a numerical limit near 210 N*mm; use 200 N*mm so the
# standard case completes while remaining close to the limit.
TORQUES_N_MM = (400.0,)
TORQUE_MODE = "follower"

# Material (MPa)
# SHEAR_MODULUS = 80.194
# BULK_MODULUS = 400889.806

SHEAR_MODULUS = 5704.7
BULK_MODULUS = 283333.0

# RKPM and stabilization
# support radius = HORIZON_FACTOR * maximum nodal spacing
HORIZON_FACTOR = 1.8
# 1 = complete linear basis; 2 = complete quadratic basis
BASIS_ORDER = 1
STABILIZATION_SCALE = 1.0

# Boundary conditions and enforcement
FIXED_NODE_SET = "z_min"
FIXED_COMPONENTS = (0, 1, 2)
TORQUE_NODE_SET = "z_max"
# "direct" eliminates the clamped coefficient DOFs exactly; "rkpm_penalty"
# enforces the reconstructed nodal Dirichlet surface through a penalty.
BOUNDARY_ENFORCEMENT = "direct"
PENALTY_FACTOR = 100.0

# Linear and nonlinear iteration
LINEAR_SOLVER = "pardiso"
NONLINEAR_STRATEGY = "newton"
MAX_ITERATIONS = 40
RESIDUAL_TOLERANCE = 1.0e-8
LINEAR_RESIDUAL_TOLERANCE = 1.0e-8
LINE_SEARCH_REDUCTION = 0.5
MINIMUM_STEP_LENGTH = 1.0e-7
ARMIJO_COEFFICIENT = 1.0e-4

# Spherical arc-length continuation
ARC_CONSTRAINT_TOLERANCE = 1.0e-8
ARC_LENGTH_LOAD_SCALE = 1.0

# Adaptive load continuation
TORQUE_LOAD_STEPS = 100
INITIAL_LOAD_INCREMENT = 0.001
TORQUE_MAXIMUM_LOAD_INCREMENT = 0.01
MINIMUM_LOAD_INCREMENT = 1.0e-7
TORQUE_LOAD_INCREMENT_GROWTH = 1.3
TORQUE_LOAD_FAILURE_REDUCTION = 0.5
TORQUE_COMPLETION_TOLERANCE = 1.0e-9
MAX_CONTINUATION_STEPS = 1000

# Assembly backend
HIGHER_TANGENT_STEP = 1.0e-6
ASSEMBLY_BACKEND = "taichi_cpu"
ASSEMBLY_THREADS = 32  # 0 selects every CPU available to the process
ASSEMBLY_CHUNK_SIZE = 64

# Output
WRITE_LOAD_STEP_VTK = True
OUTPUT_ROOT = CASE_ROOT / "result"

TORQUE_MODES = ("follower", "dead")
BASIS_ORDERS = (1, 2)
LINEAR_SOLVERS = ("pardiso", "scipy_direct", "minres")
NONLINEAR_STRATEGIES = ("arc_length", "newton")
BOUNDARY_ENFORCEMENTS = ("direct", "rkpm_penalty")


# ============================================================
# DATA STRUCTURES
# ============================================================


@dataclass(frozen=True)
class TorqueCalculationScheme:
    """High-level choices for the complete torque calculation."""

    fixed_node_set: str = FIXED_NODE_SET
    fixed_components: tuple[int, ...] = FIXED_COMPONENTS
    fixed_value: float = 0.0
    torque_node_set: str = TORQUE_NODE_SET
    boundary_enforcement: str = BOUNDARY_ENFORCEMENT
    linear_solver: str = LINEAR_SOLVER
    linear_residual_tolerance: float = LINEAR_RESIDUAL_TOLERANCE
    scipy_equilibrate: bool = True
    krylov_tolerance: float = 1.0e-10
    krylov_max_iterations: int = 10_000
    nonlinear_strategy: str = NONLINEAR_STRATEGY

    def __post_init__(self) -> None:
        if not self.fixed_node_set or not self.torque_node_set:
            raise ValueError("boundary node-set names must not be empty")
        if not self.fixed_components:
            raise ValueError("fixed_components must not be empty")
        if any(component not in (0, 1, 2) for component in self.fixed_components):
            raise ValueError("fixed_components must contain only 0, 1, or 2")
        if len(set(self.fixed_components)) != len(self.fixed_components):
            raise ValueError("fixed_components must not contain duplicates")
        if not np.isfinite(self.fixed_value):
            raise ValueError("fixed_value must be finite")
        if self.boundary_enforcement not in BOUNDARY_ENFORCEMENTS:
            raise ValueError(
                f"unknown boundary enforcement: {self.boundary_enforcement}")
        if self.linear_solver not in LINEAR_SOLVERS:
            raise ValueError(f"unknown linear solver: {self.linear_solver}")
        if self.nonlinear_strategy not in NONLINEAR_STRATEGIES:
            raise ValueError(
                f"unknown nonlinear strategy: {self.nonlinear_strategy}")
        tolerances = (
            self.linear_residual_tolerance,
            self.krylov_tolerance,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in tolerances):
            raise ValueError("linear solver tolerances must be positive and finite")
        if self.krylov_max_iterations < 1:
            raise ValueError("krylov_max_iterations must be positive")


DEFAULT_CALCULATION_SCHEME = TorqueCalculationScheme()

_CELL_FACES = {
    "tetra": (
        (0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0),
    ),
    "hexahedron": (
        (0, 1, 2, 3), (4, 7, 6, 5),
        (0, 4, 5, 1), (1, 5, 6, 2),
        (2, 6, 7, 3), (3, 7, 4, 0),
    ),
}


@dataclass(frozen=True)
class TorqueCaseConfig:
    """Inputs that define one torque-controlled torsion calculation."""

    scheme: TorqueCalculationScheme = DEFAULT_CALCULATION_SCHEME

    # Case and loading
    mesh_path: Path = MESH_FILES[0]
    method: str = METHODS[0]
    torque_n_mm: float = TORQUES_N_MM[0]
    torque_mode: str = TORQUE_MODE

    # Material
    shear_modulus: float = SHEAR_MODULUS
    bulk_modulus: float = BULK_MODULUS

    # Approximation and boundary enforcement
    horizon_factor: float = HORIZON_FACTOR
    basis_order: int = BASIS_ORDER
    stabilization_scale: float = STABILIZATION_SCALE
    penalty_factor: float = PENALTY_FACTOR

    # Load continuation and nonlinear solution
    load_steps: int = TORQUE_LOAD_STEPS
    initial_load_increment: float | None = INITIAL_LOAD_INCREMENT
    load_increment_growth: float = TORQUE_LOAD_INCREMENT_GROWTH
    load_failure_reduction: float = TORQUE_LOAD_FAILURE_REDUCTION
    maximum_load_increment: float = TORQUE_MAXIMUM_LOAD_INCREMENT
    minimum_load_increment: float = MINIMUM_LOAD_INCREMENT
    completion_tolerance: float = TORQUE_COMPLETION_TOLERANCE
    max_iterations: int = MAX_ITERATIONS
    residual_tolerance: float = RESIDUAL_TOLERANCE
    arc_constraint_tolerance: float = ARC_CONSTRAINT_TOLERANCE
    arc_length_load_scale: float = ARC_LENGTH_LOAD_SCALE
    max_continuation_steps: int = MAX_CONTINUATION_STEPS
    line_search_reduction: float = LINE_SEARCH_REDUCTION
    minimum_step_length: float = MINIMUM_STEP_LENGTH
    armijo_coefficient: float = ARMIJO_COEFFICIENT

    # Numerical implementation and output
    higher_tangent_step: float = HIGHER_TANGENT_STEP
    assembly_backend: str = ASSEMBLY_BACKEND
    assembly_threads: int = ASSEMBLY_THREADS
    assembly_chunk_size: int = ASSEMBLY_CHUNK_SIZE
    write_load_step_vtk: bool = WRITE_LOAD_STEP_VTK
    output_root: Path = OUTPUT_ROOT

    def __post_init__(self) -> None:
        if not isinstance(self.scheme, TorqueCalculationScheme):
            raise TypeError("scheme must be a TorqueCalculationScheme")
        mesh_path = Path(self.mesh_path).expanduser().resolve()
        object.__setattr__(self, "mesh_path", mesh_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        if self.method not in METHOD_MODES:
            raise ValueError(f"unknown RKPM method: {self.method}")
        if self.torque_mode not in TORQUE_MODES:
            raise ValueError(f"unknown torque mode: {self.torque_mode}")
        if (self.torque_mode == "follower"
                and self.scheme.nonlinear_strategy == "arc_length"):
            raise ValueError(
                "consistent follower torque is currently implemented only "
                "with nonlinear_strategy='newton'")
        if (self.torque_mode == "follower"
                and self.scheme.linear_solver == "minres"):
            raise ValueError(
                "MINRES requires a symmetric tangent and cannot be used "
                "with the follower torque tangent")
        if self.assembly_backend not in ("taichi_cpu", "taichi_cuda"):
            raise ValueError("the torsion benchmark requires a Taichi backend")
        if not np.isfinite(self.torque_n_mm) or self.torque_n_mm == 0.0:
            raise ValueError("torque_n_mm must be nonzero and finite")
        if (not np.isfinite(self.stabilization_scale)
                or self.stabilization_scale < 0.0):
            raise ValueError("stabilization_scale must be nonnegative and finite")
        if self.basis_order not in BASIS_ORDERS:
            raise ValueError("basis_order must be 1 (linear) or 2 (quadratic)")
        positive = (
            self.shear_modulus,
            self.bulk_modulus,
            self.horizon_factor,
            self.penalty_factor,
            self.load_increment_growth,
            self.maximum_load_increment,
            self.minimum_load_increment,
            self.residual_tolerance,
            self.arc_constraint_tolerance,
            self.arc_length_load_scale,
            self.line_search_reduction,
            self.minimum_step_length,
            self.armijo_coefficient,
            self.higher_tangent_step,
            self.completion_tolerance,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("physical and solver parameters must be positive and finite")
        if not 0.0 < self.line_search_reduction < 1.0:
            raise ValueError("line_search_reduction must lie in (0,1)")
        if not 0.0 < self.load_failure_reduction < 1.0:
            raise ValueError("load_failure_reduction must lie in (0,1)")
        if not 0.0 < self.minimum_step_length <= 1.0:
            raise ValueError("minimum_step_length must lie in (0,1]")
        if not 0.0 < self.armijo_coefficient < 1.0:
            raise ValueError("armijo_coefficient must lie in (0,1)")
        if self.load_steps < 1 or self.max_iterations < 1:
            raise ValueError("load_steps and max_iterations must be positive")
        if self.max_continuation_steps < 1:
            raise ValueError("max_continuation_steps must be positive")
        if self.minimum_load_increment > self.maximum_load_increment:
            raise ValueError(
                "minimum_load_increment must not exceed maximum_load_increment")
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
class TorqueSetup:
    """Load-independent objects reused throughout the torque path."""

    config: TorqueCaseConfig
    discretization: TwistDiscretization
    model: ComputationalModel
    approx_ip: object
    approx_node: object
    material: UpdatedLagrangianNeoHookean
    assembler: UpdatedLagrangianRKPMAssembler
    constraints: NonlinearConstraintHandler
    # Penalty scale; zero for "direct" enforcement.
    alpha_pen: float
    top_areas: np.ndarray
    top_area: float
    top_centroid_xy: np.ndarray
    polar_moment: float
    unit_torque_net_force_xy: np.ndarray
    unit_reference_torque: float
    length_mm: float


@dataclass(frozen=True)
class TorqueLoadState:
    """One accepted continuation state retained for history export."""

    load_factor: float
    coefficients: np.ndarray
    minimum_jacobian: float
    twist_radians: float
    follower_angle_radians: float
    solver: str
    inner_iterations: int


@dataclass(frozen=True)
class TorqueIterationRecord:
    """One iteration from the selected continuation strategy."""

    load_step: int
    solver: str
    iteration: int
    load_factor: float
    residual_norm: float
    relative_residual: float
    correction_norm: float
    minimum_jacobian: float
    arc_constraint: float | None = None
    relative_arc_constraint: float | None = None
    load_correction: float | None = None
    attempt: int = 1
    step_length: float | None = None
    actual_correction_norm: float | None = None
    accepted: bool = True


@dataclass(frozen=True)
class TorqueLoadStepOutput:
    """Recovered arrays and diagnostic rows for accepted load states."""

    factors: np.ndarray
    displacements: np.ndarray
    pressures: np.ndarray
    stresses: np.ndarray
    twist_angles_degrees: np.ndarray
    rows: tuple[dict, ...]


@dataclass(frozen=True)
class TorqueCaseResult:
    """Primary fields and histories of one converged torque calculation."""

    config: TorqueCaseConfig
    setup: TorqueSetup
    coefficients: np.ndarray
    u_node: np.ndarray
    u_ip: np.ndarray
    J: np.ndarray
    sigma: np.ndarray
    pressure: np.ndarray
    energy_density: np.ndarray
    history: tuple[TorqueIterationRecord, ...]
    load_states: tuple[TorqueLoadState, ...]
    accepted_steps: int
    rejected_steps: int
    converged: bool
    stop_reason: str

    @property
    def u(self) -> np.ndarray:
        """Backward-compatible alias for the RKPM displacement coefficients."""
        return self.coefficients


# ============================================================
# DISCRETIZATION, LOAD, BOUNDARY CONDITIONS, AND SETUP
# ============================================================

def surface_nodal_areas(
        discretization: TwistDiscretization,
        node_set: str,
        ) -> np.ndarray:
    """Return the boundary area tributary to every node on ``node_set``.

    Every exterior face whose vertices all belong to the node set is split
    into triangles and one third of each triangle is assigned to each vertex.
    The returned weights sum to the geometric area of the selected surface.
    """
    geometry = discretization.geometry
    nodes = geometry.points
    mask = np.zeros(len(nodes), dtype=bool)
    mask[geometry.point_sets[node_set]] = True
    areas = np.zeros(len(nodes))
    for block in geometry.cells:
        templates = _CELL_FACES.get(block.cell_type)
        if templates is None:
            raise NotImplementedError(
                "surface_nodal_areas does not support cell type "
                f"{block.cell_type!r}")
        for connectivity in block.connectivity:
            for template in templates:
                face = np.asarray(connectivity[list(template)], dtype=int)
                if not np.all(mask[face]):
                    continue
                for corner in range(1, face.size-1):
                    triangle = face[[0, corner, corner+1]]
                    a, b, c = nodes[triangle]
                    area = 0.5*float(np.linalg.norm(np.cross(b-a, c-a)))
                    areas[triangle] += area/3.0
    return areas


def validate_boundary_node_sets(
        discretization: TwistDiscretization,
        config: TorqueCaseConfig,
        ) -> None:
    """Verify that fixed and loaded boundary node sets exist and are disjoint."""
    scheme = config.scheme
    available_sets = discretization.geometry.point_sets
    missing_sets = {
        scheme.fixed_node_set, scheme.torque_node_set,
    }.difference(available_sets)
    if missing_sets:
        raise ValueError(
            "mesh is missing configured node sets: "
            + ", ".join(sorted(missing_sets)))
    if scheme.fixed_node_set == scheme.torque_node_set:
        raise ValueError("fixed and torque node sets must be different")
    overlap = np.intersect1d(
        available_sets[scheme.fixed_node_set],
        available_sets[scheme.torque_node_set],
    )
    if overlap.size:
        raise ValueError(
            "fixed and torque node sets must not overlap; "
            f"found {overlap.size} shared nodes")


def build_boundary_conditions(
        config: TorqueCaseConfig,
        ) -> tuple[DirichletCondition, ...]:
    """Define the reconstructed displacement constraint on the fixed face."""
    scheme = config.scheme
    return (DirichletCondition(
        scheme.fixed_node_set,
        scheme.fixed_components,
        scheme.fixed_value,
    ),)


def build_torque_model(
        discretization: TwistDiscretization,
        config: TorqueCaseConfig,
        ) -> ComputationalModel:
    """Build the typed mechanical model and attach boundary conditions."""
    return build_model(
        discretization.geometry,
        nodal_weights=discretization.particle_weights,
        integration_data=discretization.integration,
        boundary_conditions=build_boundary_conditions(config),
        metadata={"case": "twist_updated_lagrangian_end_torque"},
    )


def evaluate_torque_approximations(
        model: ComputationalModel,
        discretization: TwistDiscretization,
        config: TorqueCaseConfig,
        ) -> tuple[object, object]:
    """Evaluate RKPM shapes at integration points and reference nodes."""
    horizon = config.horizon_factor * float(np.max(discretization.spacing))
    rkpm = RKPM3D(RKPM3DOptions(
        horizon=horizon,
        order=config.basis_order,
    ))
    return (
        rkpm.evaluate(model, discretization.integration_points),
        rkpm.evaluate(model),
    )


def build_torque_material(
        config: TorqueCaseConfig,
        ) -> UpdatedLagrangianNeoHookean:
    """Build the compressible Neo-Hookean material in MPa units."""
    return UpdatedLagrangianNeoHookean(
        config.shear_modulus, config.bulk_modulus)


def build_torque_assembler(
        model: ComputationalModel,
        approx_ip: object,
        material: UpdatedLagrangianNeoHookean,
        config: TorqueCaseConfig,
        ) -> UpdatedLagrangianRKPMAssembler:
    """Build the selected updated-Lagrangian RKPM assembly implementation."""
    stabilization_mode, method_scale = METHOD_MODES[config.method]
    return UpdatedLagrangianRKPMAssembler(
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


def build_torque_constraints(
        model: ComputationalModel,
        approx_node: object,
        assembler: UpdatedLagrangianRKPMAssembler,
        discretization: TwistDiscretization,
        config: TorqueCaseConfig,
        ) -> tuple[NonlinearConstraintHandler, float]:
    """Build the boundary constraints selected by the calculation scheme.

    ``direct`` converts the model Dirichlet conditions into fixed coefficient
    DOFs and prescribes their values exactly, so the returned penalty scale is
    zero.  ``rkpm_penalty`` keeps every DOF active and enforces the
    reconstructed nodal Dirichlet surface through a quadratic penalty.
    """
    if config.scheme.boundary_enforcement == "direct":
        fixed = build_direct_dof_constraints(model, field_dimension=3)
        return (
            NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed.dofs,
                prescribed_values=fixed.values,
            ),
            0.0,
        )
    linear_constraints = build_rkpm_dirichlet_constraints(
        model, approx_node, field_dimension=3)
    alpha_pen = (
        config.penalty_factor
        * config.bulk_modulus
        * float(np.max(discretization.spacing))
    )
    penalty = ULPenaltyConstraints(
        linear_constraints.matrix,
        linear_constraints.values,
        alpha_pen,
    )
    return (
        NonlinearConstraintHandler(
            assembler.num_dofs, penalty_constraints=penalty),
        alpha_pen,
    )


def top_face_geometry(
        discretization: TwistDiscretization,
        model: ComputationalModel,
        config: TorqueCaseConfig,
        ) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Return top nodal areas, total area, centroid, and polar moment."""
    scheme = config.scheme

    top_areas = surface_nodal_areas(discretization, scheme.torque_node_set)
    top = model.node_sets[scheme.torque_node_set]
    area = float(np.sum(top_areas[top]))
    if not np.isfinite(area) or area <= 0.0:
        raise RuntimeError("top-face area is not positive")
    top_centroid_xy = np.average(
        model.nodes[top, :2], axis=0, weights=top_areas[top])
    x = model.nodes[top, 0] - top_centroid_xy[0]
    y = model.nodes[top, 1] - top_centroid_xy[1]
    polar_moment = float(np.sum(top_areas[top]*(x*x + y*y)))
    if not np.isfinite(polar_moment) or polar_moment <= 0.0:
        raise RuntimeError("top-face polar moment is not positive")
    return top_areas, area, top_centroid_xy, polar_moment


def build_torque_setup(config: TorqueCaseConfig) -> TorqueSetup:
    """Construct load-independent objects in the mathematical workflow order."""
    discretization = import_mesh(config.mesh_path)
    validate_boundary_node_sets(discretization, config)
    model = build_torque_model(discretization, config)
    approx_ip, approx_node = evaluate_torque_approximations(
        model, discretization, config)
    material = build_torque_material(config)
    assembler = build_torque_assembler(model, approx_ip, material, config)
    constraints, alpha_pen = build_torque_constraints(
        model, approx_node, assembler, discretization, config)
    top_areas, area, top_centroid_xy, polar_moment = top_face_geometry(
        discretization, model, config)
    top = model.node_sets[config.scheme.torque_node_set]
    x = model.nodes[top, 0] - top_centroid_xy[0]
    y = model.nodes[top, 1] - top_centroid_xy[1]
    scale = top_areas[top] / polar_moment
    unit_force_x = -scale*y
    unit_force_y = scale*x
    unit_net_force_xy = np.array((np.sum(unit_force_x), np.sum(unit_force_y)))
    unit_reference_torque = float(
        np.sum(x*unit_force_y - y*unit_force_x))
    load_tolerance = 1.0e-10
    if (np.linalg.norm(unit_net_force_xy) > load_tolerance
            or abs(unit_reference_torque-1.0) > load_tolerance):
        raise RuntimeError("unit torque load failed force/moment equilibrium")
    length_mm = float(np.ptp(model.nodes[:, 2]))
    if not np.isfinite(length_mm) or length_mm <= 0.0:
        raise RuntimeError("bar length is not positive")
    return TorqueSetup(
        config=config,
        discretization=discretization,
        model=model,
        approx_ip=approx_ip,
        approx_node=approx_node,
        material=material,
        assembler=assembler,
        constraints=constraints,
        alpha_pen=alpha_pen,
        top_areas=top_areas,
        top_area=area,
        top_centroid_xy=top_centroid_xy,
        polar_moment=polar_moment,
        unit_torque_net_force_xy=unit_net_force_xy,
        unit_reference_torque=unit_reference_torque,
        length_mm=length_mm,
    )


def node_displacement(setup: TorqueSetup, coefficients: np.ndarray) -> np.ndarray:
    """Recover nodal displacements from the RKPM coefficients."""
    return recover_field(
        setup.approx_node.supports, setup.approx_node.values, coefficients)


def top_twist_radians(
        setup: TorqueSetup,
        coefficients: np.ndarray,
        u_node: np.ndarray | None = None,
        ) -> float:
    """Least-squares rigid twist of the top face about the reference z axis.

    The result is the principal value in ``(-pi, pi]``.  Call
    :func:`unwrap_angle` to continue the branch past half a turn.
    """
    angle, _ = top_twist_radians_with_coefficient_gradient(
        setup, coefficients, u_node)
    return angle


def top_twist_radians_with_coefficient_gradient(
        setup: TorqueSetup,
        coefficients: np.ndarray,
        u_node: np.ndarray | None = None,
        ) -> tuple[float, np.ndarray]:
    """Return top-face twist and its derivative with respect to RKPM DOFs.

    With ``S = sum A (x Y - y X)`` and
    ``B = sum A (x X + y Y)``, the recovered angle is ``atan2(S, B)``.
    Translation removal does not alter either weighted sum because the
    reference top coordinates have zero area-weighted mean.  The nodal
    derivative is mapped to the coefficient space through the same RKPM
    nodal recovery matrix used to compute displacement.
    """
    if u_node is None:
        u_node = node_displacement(setup, coefficients)
    top = setup.model.node_sets[setup.config.scheme.torque_node_set]
    weights = setup.top_areas[top]
    x = setup.model.nodes[top, 0] - setup.top_centroid_xy[0]
    y = setup.model.nodes[top, 1] - setup.top_centroid_xy[1]
    current_x = x + u_node[top, 0]
    current_y = y + u_node[top, 1]
    current_x -= np.average(current_x, weights=weights)
    current_y -= np.average(current_y, weights=weights)
    sine = float(np.sum(weights*(x*current_y - y*current_x)))
    cosine = float(np.sum(weights*(x*current_x + y*current_y)))
    denominator = sine*sine + cosine*cosine
    reference_scale = setup.polar_moment*setup.polar_moment
    if denominator <= 1.0e-14*reference_scale:
        # Treat loss of a meaningful twist direction as a rejected trial
        # configuration.  The Newton line search can then reduce alpha while
        # programming and dimension errors still propagate normally.
        raise ValueError(
            "top twist is undefined because its atan2 denominator is nearly "
            "zero")

    nodal_gradient = np.zeros((setup.model.number_of_nodes, 3))
    common = weights/denominator
    nodal_gradient[top, 0] = common*(-cosine*y - sine*x)
    nodal_gradient[top, 1] = common*(cosine*x - sine*y)
    coefficient_gradient = np.zeros(setup.assembler.num_dofs)
    for node in top:
        supports = setup.approx_node.supports[node]
        values = setup.approx_node.values[node]
        for component in range(3):
            coefficient_gradient[3*supports + component] += (
                values*nodal_gradient[node, component])
    return float(np.arctan2(sine, cosine)), coefficient_gradient


def unwrap_angle(angle: float, reference: float) -> float:
    """Return ``angle`` shifted by whole turns to lie nearest ``reference``."""
    full_turn = 2.0*np.pi
    return float(angle) + full_turn*round((float(reference)-float(angle))/full_turn)


def unit_torque_force(
        setup: TorqueSetup,
        frozen_angle: float = 0.0,
        ) -> np.ndarray:
    """Return the nodal force pattern whose resultant is a unit z-torque.

    The tangential direction is rotated by ``frozen_angle`` so the pattern is
    tangential to the cross section that has already rotated by that angle.
    About the reference centroid, the reference-configuration moment is
    ``cos(frozen_angle)``.  If the current section has rotated through the
    same angle, its current-configuration moment is approximately one.
    """
    model = setup.model
    top = model.node_sets[setup.config.scheme.torque_node_set]
    x = model.nodes[top, 0] - setup.top_centroid_xy[0]
    y = model.nodes[top, 1] - setup.top_centroid_xy[1]
    cosine = np.cos(frozen_angle)
    sine = np.sin(frozen_angle)
    # R(phi) @ (-y, x)
    tangent_x = -y*cosine - x*sine
    tangent_y = -y*sine + x*cosine
    scale = setup.top_areas[top]/setup.polar_moment
    force = np.zeros(setup.assembler.num_dofs)
    force[3*top] = scale*tangent_x
    force[3*top+1] = scale*tangent_y
    return force


def unit_torque_force_angle_derivative(
        setup: TorqueSetup,
        angle: float,
        ) -> np.ndarray:
    """Derivative of :func:`unit_torque_force` with respect to its angle."""
    model = setup.model
    top = model.node_sets[setup.config.scheme.torque_node_set]
    x = model.nodes[top, 0] - setup.top_centroid_xy[0]
    y = model.nodes[top, 1] - setup.top_centroid_xy[1]
    cosine = np.cos(angle)
    sine = np.sin(angle)
    scale = setup.top_areas[top]/setup.polar_moment
    derivative = np.zeros(setup.assembler.num_dofs)
    derivative[3*top] = scale*(y*sine - x*cosine)
    derivative[3*top+1] = scale*(-y*cosine - x*sine)
    return derivative


@dataclass(frozen=True)
class TorqueFollowerLoad:
    """Consistent coefficient-space follower torque for Newton iterations."""

    setup: TorqueSetup

    def __call__(
            self, coefficients: np.ndarray, load_factor: float,
            need_tangent: bool) -> ULExternalLoadState:
        config = self.setup.config
        angle, angle_gradient = top_twist_radians_with_coefficient_gradient(
            self.setup, coefficients)
        unit_force = unit_torque_force(self.setup, angle)
        force_scale = load_factor*config.torque_n_mm
        tangent = None
        if need_tangent:
            force_angle_derivative = unit_torque_force_angle_derivative(
                self.setup, angle)
            # d f_ext / d c = lambda T (d fhat / d phi) (d phi / d c)^T.
            # This rank-one operator is generally non-symmetric.
            tangent = force_scale*(
                csr_matrix(force_angle_derivative.reshape(-1, 1))
                @ csr_matrix(angle_gradient.reshape(1, -1)))
        return ULExternalLoadState(force_scale*unit_force, tangent)


def resultant_top_torque(
        setup: TorqueSetup,
        coefficients: np.ndarray,
        torque_magnitude: float,
        frozen_angle: float = 0.0,
        u_node: np.ndarray | None = None,
        ) -> float:
    """Current z-moment of the scaled end-torque pattern.

    This is the physical moment of the applied tangential traction about the
    deformed centroid axis.  When ``frozen_angle`` matches the measured twist
    it equals ``torque_magnitude``.
    """
    if u_node is None:
        u_node = node_displacement(setup, coefficients)
    top = setup.model.node_sets[setup.config.scheme.torque_node_set]
    force = torque_magnitude*unit_torque_force(setup, frozen_angle)
    weights = setup.top_areas[top]
    current_x = setup.model.nodes[top, 0] + u_node[top, 0]
    current_y = setup.model.nodes[top, 1] + u_node[top, 1]
    current_x -= np.average(current_x, weights=weights)
    current_y -= np.average(current_y, weights=weights)
    force_x = force[3*top]
    force_y = force[3*top+1]
    return float(np.sum(current_x*force_y - current_y*force_x))


def clamp_reaction_torque(
        setup: TorqueSetup,
        coefficients: np.ndarray,
        load_factor: float,
        u_node: np.ndarray | None = None,
        ) -> float:
    """Current z-moment of the bottom-clamp constraint reactions."""
    if u_node is None:
        u_node = node_displacement(setup, coefficients)
    bottom = setup.model.node_sets[setup.config.scheme.fixed_node_set]
    reaction = constraint_reactions(
        setup, coefficients, load_factor).reshape(-1, 3)
    current_x = setup.model.nodes[bottom, 0] + u_node[bottom, 0]
    current_y = setup.model.nodes[bottom, 1] + u_node[bottom, 1]
    return float(np.sum(
        current_x*reaction[:, 1] - current_y*reaction[:, 0]))


def reference_clamp_torque(
        setup: TorqueSetup,
        coefficients: np.ndarray,
        load_factor: float,
        ) -> float:
    """Reference-configuration z-moment of the clamp reactions.

    For the unstabilized standard term this moment balances the applied
    reference moment exactly, because reference rigid rotations are reproduced
    by the RKPM trial space.  Stabilized methods add a small non-objective
    contribution, so the reported reference error is a stabilization
    diagnostic.
    """
    bottom = setup.model.node_sets[setup.config.scheme.fixed_node_set]
    reaction = constraint_reactions(
        setup, coefficients, load_factor).reshape(-1, 3)
    x = setup.model.nodes[bottom, 0]
    y = setup.model.nodes[bottom, 1]
    return float(np.sum(x*reaction[:, 1] - y*reaction[:, 0]))


def reference_resultant_top_torque(
        setup: TorqueSetup,
        torque_magnitude: float,
        frozen_angle: float = 0.0,
        ) -> float:
    """Reference-configuration z-moment of the applied end-torque pattern."""
    top = setup.model.node_sets[setup.config.scheme.torque_node_set]
    force = torque_magnitude*unit_torque_force(setup, frozen_angle)
    x = setup.model.nodes[top, 0] - setup.top_centroid_xy[0]
    y = setup.model.nodes[top, 1] - setup.top_centroid_xy[1]
    force_x = force[3*top]
    force_y = force[3*top+1]
    return float(np.sum(x*force_y - y*force_x))


# ============================================================
# NONLINEAR ANALYSIS
# ============================================================

def build_arc_length_options(
        config: TorqueCaseConfig,
        arc_length: float = 1.0,
        ) -> ULArcLengthOptions:
    """Translate the case controls into one arc-length continuation step."""
    return ULArcLengthOptions(
        arc_steps=1,
        arc_length=arc_length,
        load_scale=config.arc_length_load_scale,
        maximum_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
        constraint_tolerance=config.arc_constraint_tolerance,
    )


def build_newton_options(config: TorqueCaseConfig) -> ULNewtonOptions:
    """Translate case-level controls into one-step Newton options."""
    return ULNewtonOptions(
        load_steps=1,
        maximum_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
        line_search_reduction=config.line_search_reduction,
        minimum_step_length=config.minimum_step_length,
        armijo_coefficient=config.armijo_coefficient,
    )


def build_torque_linear_solver(config: TorqueCaseConfig):
    """Create the linear solver selected by the calculation scheme."""
    scheme = config.scheme
    if scheme.linear_solver == "pardiso":
        return PardisoLinearSystemSolver(
            residual_tolerance=scheme.linear_residual_tolerance)
    if scheme.linear_solver == "scipy_direct":
        return LinearSystemSolver(
            residual_tolerance=scheme.linear_residual_tolerance,
            equilibrate=scheme.scipy_equilibrate,
        )
    return KrylovLinearSystemSolver(
        residual_tolerance=scheme.linear_residual_tolerance,
        krylov_tolerance=scheme.krylov_tolerance,
        maximum_iterations=scheme.krylov_max_iterations,
    )


def solve_torque_arc_step(
        setup: TorqueSetup,
        coefficients: np.ndarray,
        start_factor: float,
        increment: float,
        frozen_angle: float,
        iteration_callback=None,
        ):
    """Take one load-controlled arc-length step toward ``start_factor+increment``.

    The tangential pattern is frozen at ``frozen_angle`` during the step, so
    the arc-length corrector sees a dead load and its default load derivative
    is exact.  ``arc_length_for_load_increment`` sizes the step so the tangent
    predictor advances the load factor by ``increment``.
    """
    config = setup.config
    reference_force = (
        config.torque_n_mm * unit_torque_force(setup, frozen_angle))
    probe = UpdatedLagrangianArcLengthSolver(
        setup.assembler,
        reference_force,
        constraints=setup.constraints,
        linear_solver=build_torque_linear_solver(config),
        options=build_arc_length_options(config),
    )
    arc_length = probe.arc_length_for_load_increment(
        coefficients, start_factor, increment)
    solver = UpdatedLagrangianArcLengthSolver(
        setup.assembler,
        reference_force,
        constraints=setup.constraints,
        linear_solver=build_torque_linear_solver(config),
        options=build_arc_length_options(config, arc_length),
        iteration_callback=iteration_callback,
    )
    return solver.solve(
        coefficients,
        initial_load_factor=start_factor,
        initial_direction=1.0,
    )


def solve_torque_newton_step(
        setup: TorqueSetup,
        coefficients: np.ndarray,
        start_factor: float,
        stop_factor: float,
        frozen_angle: float,
        residual_callback=None,
        ):
    """Advance one Newton increment with a dead or consistent follower load."""
    config = setup.config
    if config.torque_mode == "follower":
        if config.scheme.linear_solver == "minres":
            raise ValueError(
                "MINRES cannot solve the non-symmetric follower-load tangent")
        solver = UpdatedLagrangianNewtonSolver(
            setup.assembler,
            constraints=setup.constraints,
            external_load=TorqueFollowerLoad(setup),
            linear_solver=build_torque_linear_solver(config),
            options=build_newton_options(config),
            residual_callback=residual_callback,
        )
    else:
        reference_force = (
            config.torque_n_mm * unit_torque_force(setup, frozen_angle))
        solver = UpdatedLagrangianNewtonSolver(
            setup.assembler,
            reference_force,
            constraints=setup.constraints,
            linear_solver=build_torque_linear_solver(config),
            options=build_newton_options(config),
            residual_callback=residual_callback,
        )
    return solver.solve(
        coefficients,
        initial_load_factor=start_factor,
        final_load_factor=stop_factor,
    )


def torque_iteration_record(
        item: ULArcLengthIteration | ULNewtonIteration,
        load_step: int,
        solver: str,
        attempt: int = 1,
        accepted: bool = True,
        ) -> TorqueIterationRecord:
    """Convert a framework iteration without inventing inapplicable values."""
    if isinstance(item, ULNewtonIteration):
        return TorqueIterationRecord(
            load_step=load_step,
            solver=solver,
            iteration=item.iteration,
            load_factor=item.load_factor,
            residual_norm=item.residual_norm,
            relative_residual=item.relative_residual,
            correction_norm=item.increment_norm,
            minimum_jacobian=item.minimum_jacobian,
            attempt=attempt,
            step_length=item.step_length,
            actual_correction_norm=item.step_length*item.increment_norm,
            accepted=accepted,
        )
    return TorqueIterationRecord(
        load_step=load_step,
        solver=solver,
        iteration=item.iteration,
        load_factor=item.load_factor,
        residual_norm=item.residual_norm,
        relative_residual=item.relative_residual,
        correction_norm=item.correction_norm,
        minimum_jacobian=item.minimum_jacobian,
        arc_constraint=item.arc_constraint,
        relative_arc_constraint=item.relative_arc_constraint,
        load_correction=item.load_correction,
        attempt=attempt,
        actual_correction_norm=item.correction_norm,
        accepted=accepted,
    )


def log_step_residual(
        method: str,
        load_step: int,
        attempt: int,
        solver: str,
        item: ULArcLengthIteration | ULNewtonResidual,
        ) -> None:
    """Print every nonlinear residual as soon as the solver evaluates it."""
    message = (
        f"[residual][{method}][{solver}] load_step={load_step} "
        f"attempt={attempt} iteration={item.iteration} "
        f"factor={item.load_factor:.10f} "
        f"norm={item.residual_norm:.6e} "
        f"relative={item.relative_residual:.6e} "
        f"J_min={item.minimum_jacobian:.8f}"
    )
    if isinstance(item, ULArcLengthIteration):
        message += (
            f" arc_constraint={item.arc_constraint:.6e} "
            f"relative_arc={item.relative_arc_constraint:.6e}")
    elif item.converged:
        message += " converged=yes"
    terminal_log(message)


def continue_torque(
        setup: TorqueSetup,
        ) -> tuple[
            np.ndarray,
            tuple[TorqueIterationRecord, ...],
            tuple[TorqueLoadState, ...],
            int,
            int,
            bool,
            str,
        ]:
    """Advance from zero to the target torque with the selected strategy.

    ``arc_length`` is retained for dead loads.  ``newton`` uses fixed-load
    increments, evaluating the follower force and its tangent at every
    Newton and Armijo trial state.  Failed attempts leave the accepted state
    untouched, are recorded, then retry with a smaller increment.
    """
    config = setup.config
    strategy = config.scheme.nonlinear_strategy
    coefficients = np.zeros((setup.model.number_of_nodes, 3))
    factor = 0.0
    angle = 0.0
    increment = (
        config.initial_load_increment
        if config.initial_load_increment is not None
        else 1.0 / config.load_steps
    )
    history: list[TorqueIterationRecord] = []
    states: list[TorqueLoadState] = []
    accepted = 0
    rejected = 0
    converged = False
    stop_reason = ""
    load_step = 0
    while factor < 1.0:
        if accepted >= config.max_continuation_steps:
            stop_reason = "maximum_continuation_steps_reached"
            terminal_log(f"[warning] {stop_reason}")
            break
        old_factor = factor
        gap = 1.0 - factor
        frozen_angle = 0.0 if config.torque_mode == "dead" else angle
        result = None
        result_factor = factor
        solver_name = ""
        iterations: tuple[ULArcLengthIteration | ULNewtonIteration, ...] = ()
        attempt = min(increment, gap)
        target_factor = min(1.0, factor+attempt)
        attempt_number = 0
        while result is None:
            attempt_number += 1
            step_error: BaseException | None = None
            if strategy == "arc_length":
                try:
                    step_result = solve_torque_arc_step(
                        setup, coefficients, factor, attempt, frozen_angle,
                        iteration_callback=lambda item: log_step_residual(
                            getattr(config, "method", "method"),
                            load_step+1, attempt_number, "arc_length", item))
                except RuntimeError as error:
                    step_error = error
                    # Arc-length failures do not expose a dedicated
                    # convergence exception, but any iterations returned by
                    # a partial result are still preserved when available.
                    partial = getattr(error, "iterations", ())
                    history.extend(
                        torque_iteration_record(
                            item, load_step+1, "arc_length", attempt_number,
                            accepted=False)
                        for item in partial)
                else:
                    result = step_result
                    result_factor = float(step_result.load_factor)
                    solver_name = "arc_length"
                    iterations = step_result.iterations
            else:
                try:
                    step_result = solve_torque_newton_step(
                        setup, coefficients, factor, target_factor,
                        frozen_angle,
                        residual_callback=lambda item: log_step_residual(
                            getattr(config, "method", "method"),
                            load_step+1, attempt_number, "newton", item))
                except RuntimeError as error:
                    step_error = error
                    if isinstance(error, ULNewtonConvergenceError):
                        history.extend(
                            torque_iteration_record(
                                item, load_step+1, "newton", attempt_number,
                                accepted=False)
                            for item in error.iterations)
                else:
                    result = step_result
                    result_factor = target_factor
                    solver_name = "newton"
                    iterations = step_result.iterations
            if result is not None:
                break
            rejected += 1
            rejected_target = target_factor
            attempt *= config.load_failure_reduction
            target_factor = min(1.0, factor+attempt)
            if attempt < config.minimum_load_increment:
                stop_reason = (
                    f"{strategy} continuation failed at torque factor "
                    f"{factor:.10f}: {step_error}")
                terminal_log(f"[warning] {stop_reason}")
                break
            terminal_log(
                f"[warning] rejected torque factor={rejected_target:.8f}; "
                f"retry {strategy} increment={attempt:.3e}")
        if result is None:
            break
        load_step += 1
        accepted += 1
        coefficients = result.displacement_coefficients
        u_node = node_displacement(setup, coefficients)
        new_angle = unwrap_angle(
            top_twist_radians(setup, coefficients, u_node), angle)
        state = setup.assembler.assemble(coefficients, need_tangent=False)
        history.extend(
            torque_iteration_record(item, load_step, solver_name, attempt_number)
            for item in iterations)
        applied_angle = new_angle if config.torque_mode == "follower" else frozen_angle
        states.append(TorqueLoadState(
            result_factor, coefficients.copy(),
            state.minimum_jacobian, new_angle, applied_angle,
            solver_name, len(iterations)))
        terminal_log(
            f"[{solver_name}] accepted load_step={load_step} "
            f"attempt={attempt_number} factor={result_factor:.10f} "
            f"iterations={len(iterations)} "
            f"twist={np.degrees(new_angle):.8f} deg "
            f"follower_angle={np.degrees(applied_angle):.8f} deg "
            f"J_min={state.minimum_jacobian:.8f}")
        factor = result_factor
        angle = new_angle
        if factor >= 1.0:
            converged = True
            stop_reason = "target_end_torque_reached"
            break
        accepted_increment = factor - old_factor
        if accepted_increment <= 0.0:
            stop_reason = "continuation produced a non-positive load increment"
            terminal_log(f"[warning] {stop_reason}")
            break
        # Easy follower steps grow, difficult ones hold or shrink.  Count only
        # actual Newton corrections (the terminal zero correction is a
        # convergence record) and use the smallest accepted Armijo length.
        if strategy == "newton":
            corrections = [
                item for item in iterations
                if isinstance(item, ULNewtonIteration) and item.step_length > 0.0
            ]
            correction_count = len(corrections)
            alpha_min = min(
                (item.step_length for item in corrections), default=1.0)
            if correction_count <= 5 and alpha_min >= 0.5:
                growth = config.load_increment_growth
            elif correction_count <= 10 and alpha_min >= 0.125:
                growth = 1.0
            else:
                growth = config.load_failure_reduction
        else:
            growth = config.load_increment_growth
        # Growth is deliberately based on the accepted retry, not on a larger
        # nominal increment that may already have failed.
        increment = min(
            config.maximum_load_increment,
            max(config.minimum_load_increment,
                accepted_increment * growth),
        )
    return (
        coefficients, tuple(history), tuple(states),
        accepted, rejected, converged, stop_reason,
    )


def run_case(
        config: TorqueCaseConfig,
        setup: TorqueSetup | None = None,
        ) -> TorqueCaseResult:
    """Build, solve, recover, and package one torque calculation."""
    setup = build_torque_setup(config) if setup is None else setup
    (
        coefficients, history, states, accepted, rejected, converged, reason,
    ) = continue_torque(setup)
    u_node, u_ip, jacobian, stress, pressure, energy = recover_state(
        setup, coefficients)
    return TorqueCaseResult(
        config=config,
        setup=setup,
        coefficients=coefficients,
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
        converged=converged,
        stop_reason=reason,
    )


# ============================================================
# POSTPROCESSING AND OUTPUT
# ============================================================

def write_torque_history(
        path: Path,
        history: tuple[TorqueIterationRecord, ...],
        ) -> None:
    """Write the corrector history of the torque continuation."""
    fields = (
        "load_step", "solver", "iteration", "load_factor", "residual_norm",
        "relative_residual", "arc_constraint", "relative_arc_constraint",
        "correction_norm", "actual_correction_norm", "step_length",
        "load_correction", "minimum_jacobian", "attempt", "accepted",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in history:
            writer.writerow({
                "load_step": item.load_step,
                "solver": item.solver,
                "iteration": item.iteration,
                "load_factor": item.load_factor,
                "residual_norm": item.residual_norm,
                "relative_residual": item.relative_residual,
                "arc_constraint": item.arc_constraint,
                "relative_arc_constraint": item.relative_arc_constraint,
                "correction_norm": item.correction_norm,
                "actual_correction_norm": item.actual_correction_norm,
                "step_length": item.step_length,
                "load_correction": item.load_correction,
                "minimum_jacobian": item.minimum_jacobian,
                "attempt": item.attempt,
                "accepted": item.accepted,
            })


def export_torque_vtk_series(
        case_folder: Path,
        twist_angles_degrees: np.ndarray,
        torque_scale: float,
        cells,
        ) -> Path:
    """Write one VTU per frame with the measured twist angle as time."""
    case_folder = Path(case_folder)
    nodes, factors, displacement, pressure, stress = load_load_step_fields(
        case_folder)
    if twist_angles_degrees.shape != factors.shape:
        raise ValueError("one twist angle is required per saved frame")
    output = case_folder / "vtk_load_steps"
    output.mkdir(parents=True, exist_ok=True)
    for stale_frame in output.glob("twist_*.vtu"):
        stale_frame.unlink()
    manifest_rows = []
    pvd_rows = []
    for index, (factor, angle) in enumerate(zip(factors, twist_angles_degrees)):
        filename = f"twist_{index:04d}.vtu"
        vtk_path = output / filename
        write_point_data_vtu_3d(
            vtk_path, nodes, displacement[index], pressure[index], stress[index],
            f"{case_folder.name}: frame {index}, lambda={factor:.12g}, "
            f"twist={float(angle):.6f} deg",
            cells=cells)
        validate_vtu(vtk_path)
        magnitude = np.linalg.norm(displacement[index], axis=1)
        manifest_rows.append({
            "frame": index,
            "load_factor": float(factor),
            "applied_torque_n_mm": torque_scale*float(factor),
            "twist_angle_degrees": float(angle),
            "vtk_file": filename,
            "minimum_displacement_magnitude_mm": float(np.min(magnitude)),
            "maximum_displacement_magnitude_mm": float(np.max(magnitude)),
            "minimum_pressure_mpa": float(np.min(pressure[index])),
            "maximum_pressure_mpa": float(np.max(pressure[index])),
        })
        pvd_rows.append(
            f'    <DataSet timestep="{float(angle):.15e}" group="" part="0" '
            f'file="{filename}"/>')
    fields = list(manifest_rows[0])
    with (output / "load_step_manifest.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    pvd = output / "twist_series.pvd"
    pvd.write_text("\n".join([
        '<?xml version="1.0"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>", *pvd_rows, "  </Collection>", "</VTKFile>", "",
    ]), encoding="utf-8")
    terminal_log(f"[output] exported {len(factors)} frames: {pvd}")
    return pvd


def create_case_output_folder(
        result: TorqueCaseResult,
        output_root: Path | None = None,
        ) -> Path:
    """Create a folder whose name identifies the principal calculation choices."""
    config = result.config
    root = config.output_root if output_root is None else Path(output_root)
    folder = root / (
        f"{config.method}-UL-{config.mesh_path.stem}-"
        f"{result.setup.discretization.resolution_label}-"
        f"p{config.basis_order}-h{config.horizon_factor:g}-"
        f"{config.torque_n_mm:g}Nmm-torque-"
        f"{config.scheme.nonlinear_strategy}-{config.scheme.linear_solver}-"
        f"{config.scheme.boundary_enforcement}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def save_final_fields(
        result: TorqueCaseResult,
        folder: Path,
        ) -> tuple[np.ndarray, np.ndarray]:
    """Save final compact fields and VTU data without changing the solution."""
    stress_ip = stress_to_voigt(result.sigma)
    pressure_node = project_ip_field(result.setup, result.pressure)
    stress_node = project_ip_field(result.setup, stress_ip)
    np.savez_compressed(
        folder / "fields.npz",
        nodes=result.setup.model.nodes,
        integration_points=result.setup.discretization.integration_points,
        displacement_coefficients=result.coefficients,
        displacement=result.u_node,
        integration_displacement=result.u_ip,
        integration_jacobian=result.J,
        integration_pressure=result.pressure,
        integration_cauchy_stress=stress_ip,
    )
    np.savetxt(folder / "nodes_mm.txt", result.setup.model.nodes)
    write_torque_history(folder / "continuation_history.csv", result.history)
    vtk = folder / "displacement_pressure_fields.vtu"
    write_point_data_vtu_3d(
        vtk, result.setup.model.nodes, result.u_node, pressure_node, stress_node,
        f"square bar end-torque torsion: {folder.name}",
        cells=result.setup.discretization.geometry.cells,
    )
    validate_vtu(vtk)
    return pressure_node, stress_node


def save_case_plots(
        result: TorqueCaseResult,
        folder: Path,
        pressure_node: np.ndarray,
        ) -> None:
    """Plot final axial displacement and pressure on the deformed surface."""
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


def build_load_step_results(result: TorqueCaseResult) -> TorqueLoadStepOutput:
    """Recover physical fields and diagnostics for every accepted load state."""
    config = result.config
    factors = [0.0]
    displacements = [np.zeros_like(result.setup.model.nodes)]
    pressures = [np.zeros(result.setup.model.number_of_nodes)]
    stresses = [np.zeros((result.setup.model.number_of_nodes, 6))]
    twist_angles = [0.0]
    rows = []
    for state in result.load_states:
        u_node, _, jacobian, sigma, pressure, energy = recover_state(
            result.setup, state.coefficients)
        angle_degrees = float(np.degrees(state.twist_radians))
        factors.append(state.load_factor)
        displacements.append(u_node)
        pressures.append(project_ip_field(result.setup, pressure))
        stresses.append(project_ip_field(result.setup, stress_to_voigt(sigma)))
        twist_angles.append(angle_degrees)
        rows.append({
            "load_step": len(rows) + 1,
            "load_factor": state.load_factor,
            "applied_torque_n_mm": config.torque_n_mm * state.load_factor,
            "resultant_top_torque_n_mm": resultant_top_torque(
                result.setup, state.coefficients,
                config.torque_n_mm * state.load_factor,
                state.follower_angle_radians, u_node),
            "clamp_reaction_torque_n_mm": clamp_reaction_torque(
                result.setup, state.coefficients, state.load_factor, u_node),
            "reference_clamp_torque_n_mm": reference_clamp_torque(
                result.setup, state.coefficients, state.load_factor),
            "twist_angle_degrees": angle_degrees,
            "twist_per_length_rad_per_mm": (
                state.twist_radians / result.setup.length_mm),
            "strain_energy_n_mm": float(np.dot(
                result.setup.discretization.integration.volumes, energy)),
            "minimum_jacobian": float(np.min(jacobian)),
            "maximum_jacobian": float(np.max(jacobian)),
            "solver": state.solver,
            "inner_iterations": state.inner_iterations,
        })
    return TorqueLoadStepOutput(
        factors=np.asarray(factors),
        displacements=np.asarray(displacements),
        pressures=np.asarray(pressures),
        stresses=np.asarray(stresses),
        twist_angles_degrees=np.asarray(twist_angles),
        rows=tuple(rows),
    )


def save_load_step_results(
        result: TorqueCaseResult,
        folder: Path,
        data: TorqueLoadStepOutput,
        ) -> None:
    """Write accepted-state fields, torque history, and optional VTK series."""
    save_load_step_fields(
        folder, data.factors, data.displacements, data.pressures, data.stresses,
        cells=result.setup.discretization.geometry.cells,
    )
    fields = (
        "load_step", "load_factor", "applied_torque_n_mm",
        "resultant_top_torque_n_mm", "clamp_reaction_torque_n_mm",
        "reference_clamp_torque_n_mm", "twist_angle_degrees",
        "twist_per_length_rad_per_mm", "strain_energy_n_mm",
        "minimum_jacobian", "maximum_jacobian", "solver", "inner_iterations",
    )
    with (folder / "torque_twist_history.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data.rows)
    if result.config.write_load_step_vtk:
        export_torque_vtk_series(
            folder, data.twist_angles_degrees, result.config.torque_n_mm,
            result.setup.discretization.geometry.cells)


def save_case_result(
        result: TorqueCaseResult,
        output_root: Path | None = None,
        ) -> Path:
    """Write compact fields, histories, VTK, plots, and reproducibility data."""
    config = result.config
    folder = create_case_output_folder(result, output_root)
    pressure_node, _ = save_final_fields(result, folder)

    load_step_data = build_load_step_results(result)
    save_load_step_results(result, folder, load_step_data)
    save_case_plots(result, folder, pressure_node)

    bottom = result.setup.model.node_sets[config.scheme.fixed_node_set]
    if result.load_states:
        last = result.load_states[-1]
        final_factor = last.load_factor
        final_twist = float(np.degrees(last.twist_radians))
        frozen_angle = last.follower_angle_radians
    else:
        final_factor = 0.0
        final_twist = 0.0
        frozen_angle = 0.0
    resultant = resultant_top_torque(
        result.setup, result.coefficients, config.torque_n_mm * final_factor,
        frozen_angle, result.u_node)
    clamp = clamp_reaction_torque(
        result.setup, result.coefficients, final_factor, result.u_node)
    reference_applied = reference_resultant_top_torque(
        result.setup, config.torque_n_mm * final_factor, frozen_angle)
    reference_clamp = reference_clamp_torque(
        result.setup, result.coefficients, final_factor)
    if config.torque_mode == "follower":
        final_external = TorqueFollowerLoad(result.setup)(
            result.coefficients, final_factor, False).force
    else:
        final_external = config.torque_n_mm * unit_torque_force(
            result.setup, frozen_angle)
        final_external *= final_factor
    final_assembled = result.setup.assembler.assemble(
        result.coefficients, external_force=final_external, need_tangent=False)
    final_residual = final_assembled.residual.copy()
    penalty = result.setup.constraints.penalty_constraints
    if penalty is not None:
        final_residual += penalty.residual(
            result.coefficients.ravel(), final_factor)
    free_dofs = result.setup.constraints.free_dofs
    final_residual_norm = float(np.linalg.norm(final_residual[free_dofs]))
    final_external_norm = float(np.linalg.norm(final_external[free_dofs]))
    extents = np.ptp(result.setup.model.nodes, axis=0)
    summary = {
        "configuration": case_configuration_data(config),
        "framework": "src-only",
        "formulation": "updated_lagrangian_spatial_3d",
        "benchmark": "square_bar_finite_torsion_end_torque",
        "load_control": "top_face_torque",
        "torque_mode": config.torque_mode,
        "external_load_model": (
            "consistent_follower" if config.torque_mode == "follower"
            else "dead_reference"),
        "external_load_tangent": config.torque_mode == "follower",
        "calculation_scheme": asdict(config.scheme),
        "continuation": config.scheme.nonlinear_strategy,
        "arc_length_enabled": (
            config.scheme.nonlinear_strategy == "arc_length"),
        "newton_enabled": config.scheme.nonlinear_strategy == "newton",
        "status": ("target_end_torque_reached" if result.converged
                   else "stopped_before_target"),
        "stop_reason": result.stop_reason,
        "method": config.method,
        "stabilization_mode": METHOD_MODES[config.method][0],
        "stabilization_scale": (
            METHOD_MODES[config.method][1] * config.stabilization_scale),
        "boundary_enforcement": config.scheme.boundary_enforcement,
        "fixed_node_set": config.scheme.fixed_node_set,
        "fixed_components": list(config.scheme.fixed_components),
        "fixed_value_mm": config.scheme.fixed_value,
        "torque_node_set": config.scheme.torque_node_set,
        "linear_solver": config.scheme.linear_solver,
        "linear_residual_tolerance": config.scheme.linear_residual_tolerance,
        "nonlinear_residual_tolerance": config.residual_tolerance,
        "maximum_nonlinear_iterations": config.max_iterations,
        "arc_constraint_tolerance": config.arc_constraint_tolerance,
        "arc_length_load_scale": config.arc_length_load_scale,
        "line_search_reduction": config.line_search_reduction,
        "minimum_step_length": config.minimum_step_length,
        "armijo_coefficient": config.armijo_coefficient,
        "assembly_backend": result.setup.assembler.assembly_backend_used,
        "assembly_threads": config.assembly_threads,
        "assembly_chunk_size": config.assembly_chunk_size,
        "higher_tangent_step": config.higher_tangent_step,
        "write_load_step_vtk": config.write_load_step_vtk,
        "mesh": str(config.mesh_path),
        "mesh_layout": ("structured" if result.setup.discretization.is_structured
                        else "unstructured"),
        "grid_nx_ny_nz": (None if result.setup.discretization.grid_shape is None
                           else list(result.setup.discretization.grid_shape)),
        "nodes": result.setup.model.number_of_nodes,
        "dofs": result.setup.assembler.num_dofs,
        "length_mm": result.setup.length_mm,
        "cross_section_mm": [float(extents[0]), float(extents[1])],
        "top_centroid_xy_mm": result.setup.top_centroid_xy.tolist(),
        "target_end_torque_n_mm": config.torque_n_mm,
        "horizon_factor": config.horizon_factor,
        "horizon_mm": float(
            config.horizon_factor*np.max(result.setup.discretization.spacing)),
        "basis_order": config.basis_order,
        "penalty_factor": config.penalty_factor,
        "nominal_load_steps": config.load_steps,
        "initial_load_increment": config.initial_load_increment,
        "load_increment_growth": config.load_increment_growth,
        "minimum_load_increment": config.minimum_load_increment,
        "maximum_load_increment": config.maximum_load_increment,
        "final_load_factor": final_factor,
        "final_end_torque_n_mm": config.torque_n_mm * final_factor,
        "final_follower_residual_norm": final_residual_norm,
        "final_follower_relative_residual": final_residual_norm / max(
            1.0, final_external_norm),
        "reference_top_polar_moment_mm4": result.setup.polar_moment,
        "top_area_mm2": result.setup.top_area,
        "unit_torque_net_force_xy": (
            result.setup.unit_torque_net_force_xy.tolist()),
        "unit_reference_torque_n_mm": result.setup.unit_reference_torque,
        "resultant_top_torque_n_mm": resultant,
        "clamp_reaction_torque_n_mm": clamp,
        "applied_reference_torque_n_mm": reference_applied,
        "reference_clamp_torque_n_mm": reference_clamp,
        "current_torque_equilibrium_error_n_mm": resultant - clamp,
        "reference_torque_equilibrium_error_n_mm": (
            reference_applied - reference_clamp),
        "final_twist_angle_degrees": final_twist,
        "final_twist_angle_radians": np.radians(final_twist),
        "shear_modulus_mpa": config.shear_modulus,
        "bulk_modulus_mpa": config.bulk_modulus,
        "poisson_ratio": (
            (3.0 * config.bulk_modulus - 2.0 * config.shear_modulus)
            / (2.0 * (3.0 * config.bulk_modulus + config.shear_modulus))),
        # Zero whenever boundary_enforcement is "direct".
        "penalty_parameter_n_per_mm": result.setup.alpha_pen,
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
        "accepted_load_steps": result.accepted_steps,
        "rejected_load_steps": result.rejected_steps,
        "maximum_continuation_steps": config.max_continuation_steps,
        "continuation_iteration_records": len(result.history),
        "integration_partition_error": result.setup.approx_ip.diagnostics.partition,
        "integration_linear_reproduction_error": result.setup.approx_ip.diagnostics.linear,
        "integration_gradient_reproduction_error": result.setup.approx_ip.diagnostics.gradient,
        "maximum_integration_moment_condition": float(np.max(
            result.setup.approx_ip.moment_condition)),
    }
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return folder


def case_configuration_data(config: TorqueCaseConfig) -> dict:
    """Return a JSON-safe snapshot of every case-level input."""
    data = asdict(config)
    data["mesh_path"] = str(config.mesh_path)
    data["output_root"] = str(config.output_root)
    return data


def save_case_failure(
        config: TorqueCaseConfig,
        error: BaseException,
        result: TorqueCaseResult | None = None,
        folder: Path | None = None,
        ) -> Path:
    """Write a reproducible failure record for an aborted or incomplete run."""
    if folder is None:
        folder = config.output_root / (
            f"FAILED-{config.method}-{config.mesh_path.stem}-"
            f"p{config.basis_order}-h{config.horizon_factor:g}-"
            f"{config.torque_n_mm:g}Nmm-"
            f"{config.scheme.nonlinear_strategy}-{config.scheme.linear_solver}-"
            f"{config.scheme.boundary_enforcement}"
        )
    folder.mkdir(parents=True, exist_ok=True)
    last_factor = 0.0
    if result is not None and result.load_states:
        last_factor = result.load_states[-1].load_factor
    traceback_text = traceback.format_exc()
    if traceback_text == "NoneType: None\n":
        traceback_text = None
    payload = {
        "status": "failed",
        "case": "square_bar_finite_torsion_end_torque",
        "configuration": case_configuration_data(config),
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback_text,
        "last_converged_load_factor": last_factor,
        "accepted_load_steps": 0 if result is None else result.accepted_steps,
        "rejected_load_steps": 0 if result is None else result.rejected_steps,
    }
    (folder / "failure.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return folder


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    scheme = parser.add_argument_group("calculation scheme")
    scheme.add_argument("--fixed-node-set", default=FIXED_NODE_SET)
    scheme.add_argument(
        "--fixed-components", type=parse_components,
        default=FIXED_COMPONENTS,
        metavar="COMPONENTS",
        help="Comma-separated fixed displacement components, e.g. 0,1,2.")
    scheme.add_argument("--fixed-value", type=float, default=0.0)
    scheme.add_argument("--torque-node-set", default=TORQUE_NODE_SET)
    scheme.add_argument(
        "--boundary-enforcement", choices=BOUNDARY_ENFORCEMENTS,
        default=BOUNDARY_ENFORCEMENT,
        help="direct eliminates the clamped coefficient DOFs exactly; "
             "rkpm_penalty enforces the reconstructed nodal Dirichlet "
             "surface through a penalty stiffness.")
    scheme.add_argument(
        "--linear-solver", choices=LINEAR_SOLVERS,
        default=LINEAR_SOLVER)
    scheme.add_argument(
        "--linear-residual-tolerance", type=float,
        default=LINEAR_RESIDUAL_TOLERANCE)
    scheme.add_argument(
        "--scipy-equilibrate", action=argparse.BooleanOptionalAction,
        default=True)
    scheme.add_argument("--krylov-tolerance", type=float, default=1.0e-10)
    scheme.add_argument(
        "--krylov-max-iterations", type=int, default=10_000)
    scheme.add_argument(
        "--nonlinear-strategy", choices=NONLINEAR_STRATEGIES,
        default=NONLINEAR_STRATEGY)
    parser.add_argument(
        "--method", choices=("all", *METHOD_MODES), default=None,
        help="Override METHODS with one RKPM method; 'all' uses METHODS.")
    parser.add_argument(
        "--mesh", type=Path, default=None,
        help="Override MESH_FILES with one mesh.")
    parser.add_argument(
        "--torque", type=float, default=None,
        help="Override TORQUES_N_MM with one target torque in N*mm.")
    parser.add_argument(
        "--torque-mode", choices=TORQUE_MODES, default=TORQUE_MODE,
        help="follower re-orients the tangential pattern on the current "
             "rotation at every step; dead keeps it fixed in space.")
    parser.add_argument(
        "--horizon-factor", type=float, default=HORIZON_FACTOR,
        help="RKPM support radius divided by maximum nodal spacing.")
    parser.add_argument(
        "--basis-order", type=int, choices=BASIS_ORDERS, default=BASIS_ORDER,
        help="Complete RKPM polynomial basis order: 1=linear, 2=quadratic; "
             "quadratic bases generally require a larger horizon factor.")
    parser.add_argument("--stabilization-scale", type=float, default=STABILIZATION_SCALE)
    parser.add_argument("--penalty-factor", type=float, default=PENALTY_FACTOR)
    parser.add_argument("--load-steps", type=int, default=TORQUE_LOAD_STEPS)
    parser.add_argument("--initial-load-increment", type=float, default=None)
    parser.add_argument(
        "--load-increment-growth", type=float,
        default=TORQUE_LOAD_INCREMENT_GROWTH)
    parser.add_argument(
        "--load-failure-reduction", type=float,
        default=TORQUE_LOAD_FAILURE_REDUCTION)
    parser.add_argument(
        "--maximum-load-increment", type=float,
        default=TORQUE_MAXIMUM_LOAD_INCREMENT)
    parser.add_argument("--minimum-load-increment", type=float, default=MINIMUM_LOAD_INCREMENT)
    parser.add_argument(
        "--completion-tolerance", type=float,
        default=TORQUE_COMPLETION_TOLERANCE)
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    parser.add_argument("--residual-tolerance", type=float, default=RESIDUAL_TOLERANCE)
    parser.add_argument(
        "--arc-constraint-tolerance", type=float, default=ARC_CONSTRAINT_TOLERANCE)
    parser.add_argument(
        "--arc-length-load-scale", type=float, default=ARC_LENGTH_LOAD_SCALE)
    parser.add_argument(
        "--max-continuation-steps", type=int,
        default=MAX_CONTINUATION_STEPS,
        help="Maximum number of accepted continuation increments (default: 1000).")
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
        default=WRITE_LOAD_STEP_VTK,
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser


def parse_components(value: str) -> tuple[int, ...]:
    """Parse a comma-separated displacement-component tuple for argparse."""
    try:
        components = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "components must be comma-separated integers") from error
    if not components or any(component not in (0, 1, 2) for component in components):
        raise argparse.ArgumentTypeError("components must contain only 0, 1, or 2")
    if len(set(components)) != len(components):
        raise argparse.ArgumentTypeError("components must not contain duplicates")
    return components


def config_from_arguments(
        arguments: argparse.Namespace,
        method: str | None = None,
        mesh_path: Path | None = None,
        torque_n_mm: float | None = None,
        ) -> TorqueCaseConfig:
    """Build one case from configured tuples and optional CLI overrides."""
    selected_method = arguments.method if method is None else method
    if selected_method is None or selected_method == "all":
        # Keep this helper useful to callers that request one configuration;
        # ``main`` expands configured batches before calling this helper.
        selected_method = METHODS[0]
    selected_mesh = arguments.mesh if mesh_path is None else mesh_path
    if selected_mesh is None:
        selected_mesh = MESH_FILES[0]
    selected_torque = arguments.torque if torque_n_mm is None else torque_n_mm
    if selected_torque is None:
        selected_torque = TORQUES_N_MM[0]
    return TorqueCaseConfig(
        scheme=TorqueCalculationScheme(
            fixed_node_set=arguments.fixed_node_set,
            fixed_components=arguments.fixed_components,
            fixed_value=arguments.fixed_value,
            torque_node_set=arguments.torque_node_set,
            boundary_enforcement=arguments.boundary_enforcement,
            linear_solver=arguments.linear_solver,
            linear_residual_tolerance=arguments.linear_residual_tolerance,
            scipy_equilibrate=arguments.scipy_equilibrate,
            krylov_tolerance=arguments.krylov_tolerance,
            krylov_max_iterations=arguments.krylov_max_iterations,
            nonlinear_strategy=arguments.nonlinear_strategy,
        ),
        mesh_path=selected_mesh,
        method=selected_method,
        torque_n_mm=selected_torque,
        torque_mode=arguments.torque_mode,
        horizon_factor=arguments.horizon_factor,
        basis_order=arguments.basis_order,
        stabilization_scale=arguments.stabilization_scale,
        penalty_factor=arguments.penalty_factor,
        load_steps=arguments.load_steps,
        initial_load_increment=arguments.initial_load_increment,
        load_increment_growth=arguments.load_increment_growth,
        load_failure_reduction=arguments.load_failure_reduction,
        maximum_load_increment=arguments.maximum_load_increment,
        minimum_load_increment=arguments.minimum_load_increment,
        completion_tolerance=arguments.completion_tolerance,
        max_iterations=arguments.max_iterations,
        residual_tolerance=arguments.residual_tolerance,
        arc_constraint_tolerance=arguments.arc_constraint_tolerance,
        arc_length_load_scale=arguments.arc_length_load_scale,
        max_continuation_steps=arguments.max_continuation_steps,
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
    """Resolve the CLI method selector into its sequential execution order."""
    if arguments.method is None or arguments.method == "all":
        methods = tuple(METHODS)
        if not methods:
            raise ValueError("METHODS must contain at least one method")
        unknown = tuple(method for method in methods if method not in METHOD_MODES)
        if unknown:
            raise ValueError(f"METHODS contains unknown methods: {unknown}")
        if len(set(methods)) != len(methods):
            raise ValueError("METHODS must not contain duplicates")
        return methods
    return (arguments.method,)


def selected_meshes(arguments: argparse.Namespace) -> tuple[Path, ...]:
    """Resolve the CLI mesh override or the configured mesh batch."""
    meshes = tuple(MESH_FILES) if arguments.mesh is None else (arguments.mesh,)
    if not meshes:
        raise ValueError("MESH_FILES must contain at least one mesh")
    return meshes


def selected_torques(arguments: argparse.Namespace) -> tuple[float, ...]:
    """Resolve the CLI torque override or the configured torque batch."""
    torques = (
        tuple(TORQUES_N_MM)
        if arguments.torque is None
        else (arguments.torque,)
    )
    if not torques:
        raise ValueError("TORQUES_N_MM must contain at least one torque")
    return torques


def log_case_configuration(config: TorqueCaseConfig) -> None:
    """Print the calculation choices before expensive setup begins."""
    rows = (
        ("mesh", config.mesh_path.name),
        ("method", config.method),
        ("RKPM basis order", config.basis_order),
        ("horizon factor", config.horizon_factor),
        ("boundary", (
            f"{config.scheme.boundary_enforcement}: "
            f"{config.scheme.fixed_node_set} components="
            f"{config.scheme.fixed_components}")),
        ("torque face", config.scheme.torque_node_set),
        ("torque", f"{config.torque_n_mm:g} N*mm ({config.torque_mode})"),
        ("assembly", config.assembly_backend),
        ("linear solver", config.scheme.linear_solver),
        ("nonlinear solver", config.scheme.nonlinear_strategy),
    )
    terminal_log("[config] === Case configuration ===")
    for name, value in rows:
        terminal_log(f"[config] {name:<18}: {value}")
    terminal_log("[config] ==========================")


def run_and_save_torque_case(config: TorqueCaseConfig) -> bool:
    """Run one method, save its outputs, and report success without aborting a batch."""
    started = time.perf_counter()
    log_case_configuration(config)
    result = None
    try:
        terminal_log("[setup] building mesh, RKPM data, material, and constraints")
        setup = build_torque_setup(config)
        terminal_log(
            f"[setup] nodes={setup.model.number_of_nodes} "
            f"mesh={setup.discretization.resolution_label} "
            f"dofs={setup.assembler.num_dofs} "
            f"basis_order={config.basis_order} "
            f"horizon={config.horizon_factor*np.max(setup.discretization.spacing):.6g} mm "
            f"top_area={setup.top_area:.6f} mm^2 "
            f"polar_moment={setup.polar_moment:.6f} mm^4 "
            f"backend={setup.assembler.assembly_backend_used}")
        terminal_log("[solve] advancing the torque equilibrium path")
        result = run_case(config, setup)
        terminal_log("[output] writing fields, histories, diagnostics, and plots")
        folder = save_case_result(result)
        if not result.converged:
            error = RuntimeError(result.stop_reason)
            save_case_failure(config, error, result=result, folder=folder)
            terminal_log(
                f"[warning] target torque was not reached; "
                f"failure record: {folder/'failure.json'}")
            return False
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
        folder = save_case_failure(config, error, result=result)
        terminal_log(
            f"[warning] calculation failed after "
            f"{time.perf_counter()-started:.3f} s: {error}; "
            f"failure record: {folder/'failure.json'}")
        return False

    last = result.load_states[-1]
    terminal_log(
        f"[output] completed in {time.perf_counter()-started:.3f} s; "
        f"T={config.torque_n_mm*last.load_factor:.4f} N*mm; "
        f"twist={np.degrees(last.twist_radians):.6f} deg; "
        f"J_min={np.min(result.J):.8f}; results={folder}")
    return True


def main() -> None:
    arguments = argument_parser().parse_args()
    methods = selected_methods(arguments)
    meshes = selected_meshes(arguments)
    torques = selected_torques(arguments)
    cases = tuple(
        (mesh_path, method, torque_n_mm)
        for mesh_path in meshes
        for method in methods
        for torque_n_mm in torques
    )
    batch_started = time.perf_counter()
    failed: list[str] = []
    for index, (mesh_path, method, torque_n_mm) in enumerate(cases, start=1):
        terminal_log(
            f"[batch] === case {index}/{len(cases)}: "
            f"mesh={mesh_path.name} method={method} "
            f"torque={torque_n_mm:g} N*mm ===")
        config = config_from_arguments(
            arguments,
            method=method,
            mesh_path=mesh_path,
            torque_n_mm=torque_n_mm,
        )
        if not run_and_save_torque_case(config):
            failed.append(f"{mesh_path.name}/{method}/{torque_n_mm:g}Nmm")
    elapsed = time.perf_counter()-batch_started
    if failed:
        terminal_log(
            f"[batch] completed in {elapsed:.3f} s with failures: "
            f"{', '.join(failed)}")
        raise SystemExit(2)
    terminal_log(
        f"[batch] completed all {len(cases)} case(s) in {elapsed:.3f} s")


if __name__ == "__main__":
    main()
