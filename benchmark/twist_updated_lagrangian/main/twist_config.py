"""Shared physical and nonlinear-solver controls for twist benchmarks."""
from __future__ import annotations
import argparse
from dataclasses import dataclass, fields
from pathlib import Path
from typing import ClassVar
import numpy as np
CASE_ROOT = Path(__file__).resolve().parents[1]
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
    # CASE_ROOT / "msh" / "twist_tet4_uniform_10x10x60.msh",
    CASE_ROOT / "msh" / "twist_tet4_uniform_5x5x30.msh",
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
HORIZON_FACTOR = 1.2
STABILIZATION_SCALE = 1.0

# Boundary enforcement
BOUNDARY_ENFORCEMENT = "direct"  # "direct" or "penalty"
PENALTY_FACTOR = 100000.0

# Newton iteration
MAX_ITERATIONS = 40
RESIDUAL_TOLERANCE = 1.0e-8
LINEAR_RESIDUAL_TOLERANCE = 1.0e-8
LINEAR_SOLVER_THREADS = 0  # 0 selects every CPU available to the process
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
class TwistCaseConfig:
    """Inputs that define one torsion calculation."""

    allowed_methods: ClassVar[tuple[str, ...]] = tuple(METHOD_MODES)
    allowed_assembly_backends: ClassVar[tuple[str, ...]] = (
        "taichi_cpu", "taichi_cuda")
    assembly_backend_error: ClassVar[str] = (
        "the torsion benchmark requires a Taichi backend")

    # Discretization
    mesh_path: Path = MESH_FILES[0]
    method: str = METHODS[0]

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
    assembly_backend: str = ASSEMBLY_BACKEND
    linear_solver_threads: int = LINEAR_SOLVER_THREADS
    write_load_step_vtk: bool = True
    output_root: Path = OUTPUT_ROOT

    def __post_init__(self) -> None:
        mesh_path = Path(self.mesh_path).expanduser().resolve()
        object.__setattr__(self, "mesh_path", mesh_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        if self.method not in self.allowed_methods:
            raise ValueError(f"unknown RKPM method: {self.method}")
        if self.boundary_enforcement not in BOUNDARY_ENFORCEMENTS:
            raise ValueError(
                f"unknown boundary enforcement: {self.boundary_enforcement}")
        if self.assembly_backend not in self.allowed_assembly_backends:
            raise ValueError(self.assembly_backend_error)
        positive = (
            self.twist_radians,
            self.shear_modulus,
            self.bulk_modulus,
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
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("physical and solver parameters must be positive and finite")
        if self.load_steps < 1 or self.max_iterations < 1:
            raise ValueError("load_steps and max_iterations must be positive")
        if self.linear_solver_threads < 0:
            raise ValueError("linear_solver_threads must be non-negative")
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
        object.__setattr__(self, "output_root", Path(self.output_root).resolve())


def argument_parser(*, fem=False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=(("H8R1",) if fem else ("all", *METHOD_MODES)), default=("H8R1" if fem else None),
        help="override METHODS with one method; 'all' uses METHODS")
    parser.add_argument(
        "--mesh", type=Path, default=None,
        help="override MESH_FILES with one mesh")
    parser.add_argument(
        "--twist-degrees", type=float, default=TWIST_DEGREES)
    if not fem:
        parser.add_argument("--horizon-factor", type=float, default=HORIZON_FACTOR)
    if not fem:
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
    parser.add_argument(
        "--linear-solver-threads", type=int,
        default=LINEAR_SOLVER_THREADS,
        help="Pardiso worker threads; 0 selects every available CPU")
    parser.add_argument("--line-search-reduction", type=float, default=LINE_SEARCH_REDUCTION)
    parser.add_argument("--minimum-step-length", type=float, default=MINIMUM_STEP_LENGTH)
    parser.add_argument("--armijo-coefficient", type=float, default=ARMIJO_COEFFICIENT)
    if not fem:
        parser.add_argument("--higher-tangent-step", type=float, default=HIGHER_TANGENT_STEP)
    parser.add_argument(
        "--assembly-backend",
        choices=(("python", "taichi_cpu") if fem else ("taichi_cpu", "taichi_cuda")),
        default=("python" if fem else ASSEMBLY_BACKEND),
    )
    parser.add_argument(
        "--assembly-threads", type=int, default=ASSEMBLY_THREADS,
        help="assembly worker threads; 0 selects every available CPU")
    if not fem:
        parser.add_argument("--assembly-chunk-size", type=int, default=ASSEMBLY_CHUNK_SIZE)
    parser.add_argument(
        "--write-load-step-vtk",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser


def config_from_namespace(config_type, arguments, *, mesh_path, method):
    """Convert shared CLI fields without copying a second parameter list."""
    values = {f.name: getattr(arguments, f.name) for f in fields(config_type)
              if hasattr(arguments, f.name)}
    values.update(mesh_path=mesh_path, method=method,
                  twist_radians=np.radians(arguments.twist_degrees))
    return config_type(**values)
