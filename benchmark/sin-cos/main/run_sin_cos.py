"""Sin-cos manufactured-solution analysis driven exclusively by Gmsh meshes."""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis import LinearAnalysisResult
from approximation.meshfree import (
    RKPM2D,
    RKPMOptions,
    mirrored_voronoi_particle_weights,
)
from assemble import LinearElasticRKPMAssembler
from core import BodyForce, ComputationalModel, DirichletCondition
from integration import NodalIntegrationData
from materials import LinearElasticIsotropic
from postprocessing import (
    recover_field,
    recover_field_gradient,
    relative_l2_error,
    rms_error,
)
from preprocessing import (
    MeshData,
    build_model,
    mesh_characteristic_spacing,
    nodal_integration_from_mesh,
)
from preprocessing.readers import read_msh
from solvers import (
    LinearSystemSolver,
    PenaltyConstraints,
    build_direct_dof_constraints,
    build_rkpm_dirichlet_constraints,
    prepare_linear_system,
    recover_linear_solution,
)


# ============================================================
# CASE DEFINITION
# Modify the active meshes and numerical parameters here.
# ============================================================

# Meshes
MESH_FILES = (
    CASE_ROOT / "msh" / "sin_cos_tri_nonuniform_11.msh",
    CASE_ROOT / "msh" / "sin_cos_tri_nonuniform_21.msh",
    CASE_ROOT / "msh" / "sin_cos_tri_nonuniform_41.msh",
    CASE_ROOT / "msh" / "sin_cos_tri_nonuniform_81.msh",
)

# RKPM methods
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")

# Material
YOUNG_MODULUS = 1.0e5
POISSON_RATIO = 0.3

# RKPM approximation
HORIZON_FACTOR = 1.7
APPROXIMATION_ORDER = 1
KERNEL_GEOMETRY = "radial"

# Stabilization
STABILIZATION_GRADIENT = "explicit"
STABILIZATION_SCALE = 1.0

# Boundary enforcement
BOUNDARY_ENFORCEMENT = "penalty"
PENALTY_FACTOR = 1.0e4

# Output
OUTPUT_ROOT = CASE_ROOT / "result"


@dataclass(frozen=True)
class CaseConfig:
    """All inputs needed to run one sin-cos case."""

    mesh_path: Path
    method: str
    young_modulus: float = YOUNG_MODULUS
    poisson_ratio: float = POISSON_RATIO
    horizon_factor: float = HORIZON_FACTOR
    approximation_order: int = APPROXIMATION_ORDER
    kernel_geometry: str = KERNEL_GEOMETRY
    gradient_mode: str = STABILIZATION_GRADIENT
    boundary_enforcement: str = BOUNDARY_ENFORCEMENT
    penalty_parameter: float | None = None
    stabilization_scale: float = STABILIZATION_SCALE

    def __post_init__(self) -> None:
        mesh_path = Path(self.mesh_path).expanduser().resolve()
        object.__setattr__(self, "mesh_path", mesh_path)
        if not mesh_path.is_file():
            raise FileNotFoundError(mesh_path)
        if (self.boundary_enforcement == "penalty"
                and self.penalty_parameter is None):
            object.__setattr__(
                self,
                "penalty_parameter",
                PENALTY_FACTOR * self.young_modulus,
            )


@dataclass(frozen=True)
class DiscretizationData:
    """Gmsh geometry and distinct RKPM/integration weights."""

    geometry: MeshData
    integration: NodalIntegrationData
    particle_weights: np.ndarray
    spacing: float


@dataclass
class CaseResult:
    """Inputs and outputs of one completed calculation."""

    config: CaseConfig
    mesh: DiscretizationData
    solution: LinearAnalysisResult
    displacement: np.ndarray
    displacement_gradient: np.ndarray
    exact_displacement: np.ndarray
    exact_gradient: np.ndarray
    error: dict[str, float]


def exact_solution(x_I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """STEP 2: evaluate the manufactured displacement and gradient."""
    x, y = x_I[:, 0], x_I[:, 1]
    k = np.pi / 2.0
    sin_x, cos_x = np.sin(k*x), np.cos(k*x)
    sin_y, cos_y = np.sin(k*y), np.cos(k*y)
    u = np.column_stack((sin_x*cos_y, cos_x*sin_y))
    grad_u = np.empty((x_I.shape[0], 2, 2))
    grad_u[:, 0, 0] = k*cos_x*cos_y
    grad_u[:, 0, 1] = -k*sin_x*sin_y
    grad_u[:, 1, 0] = -k*sin_x*sin_y
    grad_u[:, 1, 1] = k*cos_x*cos_y
    return u, grad_u


def compute_body_force(u_ex: np.ndarray,
                       mat: LinearElasticIsotropic) -> np.ndarray:
    """STEP 4: compute the force consistent with the manufactured solution."""
    k = np.pi / 2.0
    c = mat.lame_lambda + 2.0*mat.shear_modulus
    return 2.0*k**2*c*u_ex


def stabilization_material(config: CaseConfig,
                           mat: LinearElasticIsotropic) -> np.ndarray | None:
    if config.method == "NIRKPM":
        return None

    if config.method == "NSRKPM":
        return mat.plane_strain_matrix

    if config.method == "NSRKPMDEV":
        m_vol = np.array([1.0, 1.0, 0.0])
        return (mat.plane_strain_matrix
                - mat.bulk_modulus*np.outer(m_vol, m_vol))

    raise ValueError(f"unsupported RKPM method: {config.method}")


def import_mesh(config: CaseConfig) -> DiscretizationData:
    """Read the Gmsh mesh and derive its nodal integration data."""
    geometry = read_msh(config.mesh_path, dimension=2)
    if "boundary" not in geometry.point_sets:
        raise ValueError("the Gmsh mesh does not define boundary nodes")
    x_min = np.min(geometry.points, axis=0)
    x_max = np.max(geometry.points, axis=0)
    return DiscretizationData(
        geometry=geometry,
        integration=nodal_integration_from_mesh(geometry),
        particle_weights=mirrored_voronoi_particle_weights(
            geometry.points,
            (x_min[0], x_max[0], x_min[1], x_max[1]),
        ),
        spacing=mesh_characteristic_spacing(geometry),
    )


def solve_problem(model: ComputationalModel, rkpm: RKPM2D,
                  mat: LinearElasticIsotropic, config: CaseConfig,
                  ) -> LinearAnalysisResult:
    """STEP 7: evaluate RKPM, assemble the system, and solve it."""
    approx = rkpm.evaluate(model)
    D_stab = stabilization_material(config, mat)
    asm = LinearElasticRKPMAssembler(
        model,
        approx,
        mat.plane_strain_matrix,
        stabilization_material=D_stab,
        stabilization_scale=(config.stabilization_scale
                             if D_stab is not None else 0.0),
        gradient_mode=config.gradient_mode,
        bulk_modulus=mat.bulk_modulus,
    )
    sys = asm.assemble()

    # Prepare all boundary constraints before entering the algebraic solver.
    C_bc = None
    bc_fixed = None
    bc_pen = None
    if config.boundary_enforcement == "direct":
        bc_fixed = build_direct_dof_constraints(model, field_dimension=2)
    elif config.boundary_enforcement in ("lagrange", "penalty"):
        C_bc = build_rkpm_dirichlet_constraints(
            model, approx, field_dimension=2)
        if config.boundary_enforcement == "penalty":
            if (config.penalty_parameter is None
                    or not np.isfinite(config.penalty_parameter)
                    or config.penalty_parameter <= 0.0):
                raise ValueError("penalty_parameter must be finite and positive")
            bc_pen = PenaltyConstraints(
                C_bc.matrix,
                C_bc.values,
                float(config.penalty_parameter),
            )
            C_bc = None
    else:
        raise ValueError(
            f"unsupported boundary enforcement: {config.boundary_enforcement}")

    lin_solver = LinearSystemSolver(residual_tolerance=1.0e-9)
    prep = prepare_linear_system(
        sys,
        constraints=C_bc,
        fixed=bc_fixed,
        penalty_constraints=bc_pen,
        consistency_tolerance=lin_solver.residual_tolerance,
    )
    alg = lin_solver.solve(prep.system)
    sol = recover_linear_solution(prep, alg)
    return LinearAnalysisResult(
        model=model,
        approximation=approx,
        system=sys,
        solution=sol,
        field_dimension=2,
    )


def compute_error(u: np.ndarray, grad_u: np.ndarray,
                  u_ex: np.ndarray, grad_u_ex: np.ndarray,
                  mesh: DiscretizationData) -> dict[str, float]:
    """STEP 9: compute relative L2, RMS, and H1-seminorm errors."""
    ip = mesh.integration.indices
    V_I = mesh.integration.volumes[ip]
    return {
        "l2": relative_l2_error(
            u[ip], u_ex[ip], V_I),
        "rms": rms_error(
            u[ip], u_ex[ip]),
        "h1": relative_l2_error(
            grad_u[ip], grad_u_ex[ip], V_I),
    }


def run_case(config: CaseConfig) -> CaseResult:
    """Run one case in the physical order of the calculation."""
    # STEP 1: Discretization
    mesh = import_mesh(config)

    # STEP 2: Exact manufactured solution
    u_ex, grad_u_ex = exact_solution(mesh.geometry.points)

    # STEP 3: Isotropic plane-strain material
    mat = LinearElasticIsotropic.from_young_poisson(
        config.young_modulus,
        config.poisson_ratio,
    )

    # STEP 4: External force
    b = compute_body_force(u_ex, mat)

    # STEP 5: Computational model
    node_bc = mesh.geometry.point_sets["boundary"]
    model = build_model(
        mesh.geometry,
        nodal_weights=mesh.particle_weights,
        integration_data=mesh.integration,
        boundary_conditions=(DirichletCondition(
            "boundary", (0, 1), u_ex[node_bc]),),
        loads=(BodyForce(b),),
    )

    # STEP 6: RKPM approximation; the support radius is r_s = alpha h.
    rkpm = RKPM2D(RKPMOptions(
        horizon=config.horizon_factor * mesh.spacing,
        order=config.approximation_order,
        kernel_geometry=config.kernel_geometry,
    ))

    # STEP 7: Assembly + linear solve
    sol = solve_problem(model, rkpm, mat, config)

    # STEP 8: Recover displacement and displacement gradient
    approx = sol.approximation
    u = recover_field(
        approx.supports,
        approx.values,
        sol.field,
    )
    grad_u = recover_field_gradient(
        approx.supports,
        approx.gradients,
        sol.field,
    )

    # STEP 9: Error
    err = compute_error(u, grad_u, u_ex, grad_u_ex, mesh)

    return CaseResult(
        config=config,
        mesh=mesh,
        solution=sol,
        displacement=u,
        displacement_gradient=grad_u,
        exact_displacement=u_ex,
        exact_gradient=grad_u_ex,
        error=err,
    )


def save_case_result(result: CaseResult, output_root: Path) -> Path:
    """Store fields and summary without a legacy problem-object adapter."""
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", result.config.mesh_path.stem)
    output_dir = output_root / f"{result.config.method}-msh-{safe_stem}"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "fields.npz",
        nodes=result.mesh.geometry.points,
        displacement=result.displacement,
        displacement_gradient=result.displacement_gradient,
        exact_displacement=result.exact_displacement,
        exact_gradient=result.exact_gradient,
        particle_weights=result.mesh.particle_weights,
        integration_indices=result.mesh.integration.indices,
        integration_volumes=result.mesh.integration.volumes,
    )
    summary = {
        "mesh": str(result.config.mesh_path),
        "method": result.config.method,
        "young_modulus": result.config.young_modulus,
        "poisson_ratio": result.config.poisson_ratio,
        "horizon_factor": result.config.horizon_factor,
        "approximation_order": result.config.approximation_order,
        "kernel_geometry": result.config.kernel_geometry,
        "stabilization_gradient": result.config.gradient_mode,
        "stabilization_scale": result.config.stabilization_scale,
        "characteristic_spacing": result.mesh.spacing,
        "number_of_nodes": result.solution.model.number_of_nodes,
        "particle_weighting": "mirrored_voronoi",
        "boundary_enforcement": result.config.boundary_enforcement,
        "penalty_parameter": result.config.penalty_parameter,
        "relative_residual": result.solution.solution.relative_residual,
        "converged": result.solution.solution.converged,
        "errors": result.error,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    return output_dir


def main() -> None:
    output_root = OUTPUT_ROOT.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    conv: dict[str, list[tuple[float, float]]] = {}
    for mesh_path in MESH_FILES:
        for method in METHODS:
            config = CaseConfig(
                mesh_path=mesh_path,
                method=method,
                penalty_parameter=(PENALTY_FACTOR * YOUNG_MODULUS
                                   if BOUNDARY_ENFORCEMENT == "penalty"
                                   else None),
            )
            started = time.perf_counter()
            result = run_case(config)
            save_case_result(result, output_root)
            conv.setdefault(method, []).append(
                (result.mesh.spacing, result.error["l2"]))
            print(
                f"{method:<10} {config.mesh_path.name:<36} "
                f"h={result.mesh.spacing:.5f}  "
                f"L2={result.error['l2']:.6e}  "
                f"RMS={result.error['rms']:.6e}  "
                f"converged={'yes' if result.solution.solution.converged else 'no'}  "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )

    print()
    for method, entries in conv.items():
        if len(entries) < 2:
            print(f"{method:<10} fitted L2 convergence order: needs two meshes")
            continue
        h = np.asarray([entry[0] for entry in entries])
        e_L2 = np.asarray([entry[1] for entry in entries])
        p = np.polyfit(np.log(h), np.log(e_L2), 1)[0]
        print(f"{method:<10} fitted L2 convergence order: {p:.4f}")


if __name__ == "__main__":
    main()
