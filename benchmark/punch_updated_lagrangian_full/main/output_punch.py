"""Field recovery and file output for the full Punch3D benchmark."""

from __future__ import annotations

import csv
import json
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from import_punch import (
    PunchBoundaryConditions,
    PunchInput,
    PunchSetup,
    SolveResult,
)
from data_io.vtk import validate_vtu, write_point_data_vtu_3d
from postprocessing import recover_field


REFERENCE_COMPRESSION = {
    80.0: 21.0,
    160.0: 42.0,
    240.0: 58.0,
    320.0: 69.0,
}


# ============================================================
# RECOVERED PHYSICAL RESULT
# ============================================================


@dataclass(frozen=True)
class CaseResult:
    """Recovered physical fields for one converged Punch3D state."""

    setup: PunchSetup
    solution: SolveResult
    u_node: np.ndarray
    u_ip: np.ndarray
    J: np.ndarray
    σ: np.ndarray
    pressure: np.ndarray

    @property
    def u(self) -> np.ndarray:
        return self.solution.displacement

    @property
    def history(self):
        return self.solution.history

    @property
    def accepted_steps(self) -> int:
        return self.solution.accepted_steps

    @property
    def rejected_steps(self) -> int:
        return self.solution.rejected_steps

    @property
    def pressure_mpa(self) -> float:
        return (
            self.solution.reference_pressure_mpa
            * self.solution.final_load_factor)

    @property
    def continued_from_pressure_mpa(self) -> float:
        return (
            self.solution.reference_pressure_mpa
            * self.solution.initial_load_factor)

    @property
    def compression_percent(self) -> float:
        X = self.setup.model.nodes
        top_center = int(np.argmin(np.linalg.norm(
            X - np.array([0.0, 0.0, 0.5]), axis=1)))
        return -100.0 * float(self.u_node[top_center, 2])

    @property
    def top_center_uz_mm(self) -> float:
        X = self.setup.model.nodes
        top_center = int(np.argmin(np.linalg.norm(
            X - np.array([0.0, 0.0, 0.5]), axis=1)))
        return float(self.u_node[top_center, 2])


def recover_state(
        setup: PunchSetup,
        displacement: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Recover ``u(x_I)``, ``F=I+Σ_I u_I⊗gradφ_I``, ``J`` and ``σ``."""
    u_node = recover_field(
        setup.approx_node.supports,
        setup.approx_node.values,
        displacement,
    )
    u_ip = recover_field(
        setup.approx_ip.supports,
        setup.approx_ip.values,
        displacement,
    )
    n_ip = len(setup.approx_ip.supports)
    J = np.empty(n_ip)
    σ = np.empty((n_ip, 3, 3))
    I = np.eye(3)
    for ip, (support, grad_φ_I) in enumerate(zip(
            setup.approx_ip.supports,
            setup.approx_ip.gradients)):
        F = I + displacement[support].T @ grad_φ_I
        response = setup.material.evaluate(F)
        J[ip] = response.jacobian
        σ[ip] = response.cauchy
    pressure = -np.trace(σ, axis1=1, axis2=2) / 3.0
    return u_node, u_ip, J, σ, pressure


def recover_case_result(
        setup: PunchSetup,
        solution: SolveResult,
        ) -> CaseResult:
    """Recover physical fields from a solver-only result."""
    u_node, u_ip, J, σ, pressure = recover_state(
        setup, solution.displacement)
    return CaseResult(
        setup=setup,
        solution=solution,
        u_node=u_node,
        u_ip=u_ip,
        J=J,
        σ=σ,
        pressure=pressure,
    )


def project_integration_point_field_to_nodes(
        setup: PunchSetup,
        q_ip: np.ndarray,
        ) -> np.ndarray:
    """Project a structured integration field to clipped nodal points."""
    shape = setup.disc.grid_shape
    axes = setup.disc.integration_axes
    q_ip = np.asarray(q_ip, dtype=float)
    q_grid = np.empty(shape + q_ip.shape[1:])
    q_grid[tuple(setup.disc.grid_indices.T)] = q_ip
    interpolator = RegularGridInterpolator(
        axes, q_grid, bounds_error=True)
    X = setup.model.nodes.copy()
    for component, axis in enumerate(axes):
        X[:, component] = np.clip(
            X[:, component], axis[0], axis[-1])
    return np.asarray(interpolator(X), dtype=float)


# ============================================================
# ACCEPTED LOAD-STEP VISUALIZATION
# ============================================================


def case_result_name(
        setup: PunchSetup,
        pressure_mpa: float,
        ) -> str:
    """Return the output-compatible directory name for one case."""
    case = setup.case
    boundary = setup.boundary
    nx, ny, nz = setup.disc.grid_shape
    return (
        f"{case.method}-{case.mesh_path.stem}-{nx}x{ny}x{nz}-"
        f"p{pressure_mpa:g}MPa-{boundary.enforcement}-"
        f"{boundary.load_application}-load")


def write_load_step_vtu(
        setup: PunchSetup,
        displacement: np.ndarray,
        pressure_mpa: float,
        output: Path,
        name: str,
        ) -> None:
    """Export one accepted continuation state for ParaView animation."""
    u_node, _, _, stress, pressure = recover_state(setup, displacement)
    stress_voigt = np.column_stack((
        stress[:, 0, 0], stress[:, 1, 1], stress[:, 2, 2],
        stress[:, 0, 1], stress[:, 1, 2], stress[:, 0, 2],
    ))
    pressure_node = project_integration_point_field_to_nodes(
        setup, pressure)
    stress_node = project_integration_point_field_to_nodes(
        setup, stress_voigt)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_point_data_vtu_3d(
        output,
        setup.model.nodes,
        u_node,
        pressure_node,
        stress_node,
        f"punch full load step: {name}; p={pressure_mpa:g} MPa",
    )
    validate_vtu(output)


def write_load_step_pvd(folder: Path, files: Iterable[Path]) -> None:
    """Create a ParaView collection for the current run's accepted steps."""
    files = tuple(files)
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
    (folder / "load_steps.pvd").write_text(
        "\n".join(lines), encoding="ascii")


def make_load_step_exporter(
        setup: PunchSetup,
        reference_pressure: float,
        folder: Path,
        ) -> tuple[Callable[[np.ndarray, float, int], None], list[Path]]:
    """Create an accepted-step callback and its current-run file manifest."""
    exported_files: list[Path] = []

    def export_step(
            displacement: np.ndarray,
            load_factor: float,
            step: int,
            ) -> None:
        pressure_mpa = reference_pressure * load_factor
        filename = f"step_{step:04d}_p{pressure_mpa:012.6f}MPa.vtu"
        output = folder / filename
        write_load_step_vtu(
            setup,
            displacement,
            pressure_mpa,
            output,
            filename[:-4],
        )
        exported_files.append(output)

    return export_step, exported_files


# ============================================================
# FINAL-STATE FILES AND REPRODUCIBILITY METADATA
# ============================================================


def write_newton_history_csv(path: Path, history) -> None:
    """Write Newton iterations as a stable CSV table."""
    fields = (
        "load_step",
        "load_factor",
        "iteration",
        "residual_norm",
        "relative_residual",
        "increment_norm",
        "step_length",
        "minimum_jacobian",
    )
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
        folder / "fields.npz",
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
    """Write and validate the common final-state VTK export."""
    vtk = folder / "displacement_pressure_fields.vtu"
    write_point_data_vtu_3d(
        vtk,
        result.setup.model.nodes,
        result.u_node,
        pressure_node,
        stress_node,
        f"punch full: {name}",
    )
    validate_vtu(vtk)


def save_summary(result: CaseResult, folder: Path) -> None:
    """Write reproducibility metadata for one pressure state."""
    case = result.setup.case
    boundary = result.setup.boundary
    control = result.solution.control
    nx, ny, nz = result.setup.disc.grid_shape
    summary = {
        "framework": "src-only",
        "formulation": "updated_lagrangian_spatial_3d",
        "model_fraction": "full",
        "method": case.method,
        "stabilization_mode": result.setup.stabilization_mode,
        "stabilization_scale": result.setup.stabilization_scale,
        "mesh": str(case.mesh_path),
        "full_level": nx - 1,
        "grid_nx_ny_nz": [nx, ny, nz],
        "nodes": result.setup.model.number_of_nodes,
        "dofs": result.setup.assembler.num_dofs,
        "pressure_mpa": result.pressure_mpa,
        "boundary_enforcement": boundary.enforcement,
        "external_load_application": boundary.load_application,
        "nonlinear_solver": "newton",
        "export_load_steps": (folder / "load_steps").is_dir(),
        "linear_solver": {
            "name": "PardisoLinearSystemSolver",
            "residual_tolerance": control.linear_residual_tolerance,
        },
        "newton_options": {
            "load_steps": 1,
            "maximum_iterations": control.maximum_iterations,
            "residual_tolerance": control.residual_tolerance,
            "line_search_reduction": control.line_search_reduction,
            "minimum_step_length": control.minimum_step_length,
            "armijo_coefficient": control.armijo_coefficient,
            "target_newton_iterations": control.target_newton_iterations,
            "minimum_load_growth": control.minimum_load_growth,
            "maximum_load_growth": control.maximum_load_growth,
            "load_failure_reduction": control.load_failure_reduction,
            "displacement_predictor": True,
        },
        "nominal_continuation_load_steps": control.nominal_load_steps,
        "continued_from_pressure_mpa": result.continued_from_pressure_mpa,
        "loaded_area_mm2": result.setup.loaded_area,
        "model_resultant_n": result.pressure_mpa * result.setup.loaded_area,
        "shear_modulus_mpa": case.μ,
        "bulk_modulus_mpa": case.κ,
        "poisson_ratio": (
            (3.0 * case.κ - 2.0 * case.μ)
            / (2.0 * (3.0 * case.κ + case.μ))),
        "penalty_parameter_n_per_mm": result.setup.alpha_pen,
        "assembly_backend": result.setup.assembler.assembly_backend_used,
        "compression_percent": result.compression_percent,
        "top_center_uz_mm": result.top_center_uz_mm,
        "figure_28_visual_reference_percent": REFERENCE_COMPRESSION.get(
            result.pressure_mpa),
        "minimum_integration_jacobian": float(np.min(result.J)),
        "maximum_integration_jacobian": float(np.max(result.J)),
        "accepted_load_steps": result.accepted_steps,
        "rejected_load_steps": result.rejected_steps,
        "integration_partition_error": (
            result.setup.approx_ip.diagnostics.partition),
        "integration_linear_reproduction_error": (
            result.setup.approx_ip.diagnostics.linear),
        "integration_gradient_reproduction_error": (
            result.setup.approx_ip.diagnostics.gradient),
        "maximum_integration_moment_condition": float(np.max(
            result.setup.approx_ip.moment_condition)),
    }
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def save_case_result(result: CaseResult, output_root: Path) -> Path:
    """Write fields, Newton history, final VTK, and summary."""
    name = case_result_name(result.setup, result.pressure_mpa)
    folder = output_root / name
    folder.mkdir(parents=True, exist_ok=True)
    stress_voigt = np.column_stack((
        result.σ[:, 0, 0], result.σ[:, 1, 1], result.σ[:, 2, 2],
        result.σ[:, 0, 1], result.σ[:, 1, 2], result.σ[:, 0, 2],
    ))
    pressure_node = project_integration_point_field_to_nodes(
        result.setup, result.pressure)
    stress_node = project_integration_point_field_to_nodes(
        result.setup, stress_voigt)
    save_field_data(result, folder, stress_voigt)
    write_newton_history_csv(folder / "newton_history.csv", result.history)
    save_vtk(result, folder, name, pressure_node, stress_node)
    save_summary(result, folder)
    return folder


def save_case_failure(
        case: PunchInput,
        boundary: PunchBoundaryConditions,
        pressure_mpa: float,
        output_root: Path,
        error: Exception,
        ) -> Path:
    """Record one failed case without aborting the remaining batch."""
    name = (
        f"FAILED-{case.method}-{case.mesh_path.stem}-"
        f"p{pressure_mpa:g}MPa-{boundary.enforcement}-"
        f"{boundary.load_application}-load")
    folder = output_root / name
    folder.mkdir(parents=True, exist_ok=True)
    failure = {
        "status": "failed",
        "method": case.method,
        "mesh": str(case.mesh_path),
        "pressure_mpa": pressure_mpa,
        "boundary_enforcement": boundary.enforcement,
        "external_load_application": boundary.load_application,
        "nonlinear_solver": "newton",
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
    }
    (folder / "failure.json").write_text(
        json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return folder
