"""File output for linear hardening thick cylinder benchmark.

This module handles ONLY file I/O operations:
- VTU export
- CSV export
- JSON metadata export
- Text file export

All physical computations have been moved to run_cylinder.py.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data_io.vtk import write_point_data_vtu_3d


# ============================================================
# RESULT DATA STRUCTURES (simplified)
# ============================================================


@dataclass(frozen=True)
class StepResult:
    """Result for a single load step."""
    
    step: int
    load_factor: float
    pressure: float
    displacement: np.ndarray
    state: any  # J2State
    
    # Derived quantities (computed in run_cylinder.py)
    u_r_inner: float
    max_plastic_strain: float
    n_plastic_points: int
    n_iterations: int
    residual_norm: float = 0.0
    internal_work: float = 0.0
    external_work: float = 0.0


@dataclass(frozen=True)
class CaseResult:
    """Complete result for one benchmark case."""
    
    model: any  # CylinderModel (avoiding circular import)
    steps: list[StepResult]
    converged: bool
    
    @property
    def method(self) -> str:
        return self.model.config.method
    
    @property
    def n_nodes(self) -> int:
        return self.model.n_nodes
    
    @property
    def mesh_name(self) -> str:
        return self.model.mesh_name


# ============================================================
# VTU EXPORT
# ============================================================


def export_step_to_vtu(
    result: CaseResult,
    step: StepResult,
    output_dir: Path
) -> Path:
    """Export a single step to VTU file.
    
    Args:
        result: Complete case result
        step: Step to export
        output_dir: Output directory
        
    Returns:
        Path to created VTU file
    """
    dim = 2
    n_nodes = result.n_nodes
    nodes = result.model.nodes
    
    # Convert 2D to 3D for VTU
    nodes_3d = np.zeros((n_nodes, 3))
    nodes_3d[:, :2] = nodes
    
    # Displacement
    if step.displacement.ndim == 2:
        displacement_2d = step.displacement
    else:
        displacement_2d = step.displacement.reshape((n_nodes, dim))
    
    displacement_3d = np.zeros((n_nodes, 3))
    displacement_3d[:, :2] = displacement_2d
    
    # Stress and pressure
    if step.state.stress is not None:
        stress_2d = step.state.stress  # (n_nodes, 4): [σ_xx, σ_yy, σ_zz, τ_xy]
        pressure_field = -(stress_2d[:, 0] + stress_2d[:, 1] + stress_2d[:, 2]) / 3.0
        
        # Build 3D stress tensor
        stress_3d = np.zeros((n_nodes, 6))
        stress_3d[:, 0] = stress_2d[:, 0]  # σ_xx
        stress_3d[:, 1] = stress_2d[:, 1]  # σ_yy
        stress_3d[:, 2] = stress_2d[:, 2]  # σ_zz
        stress_3d[:, 3] = stress_2d[:, 3]  # τ_xy
    else:
        pressure_field = np.zeros(n_nodes)
        stress_3d = np.zeros((n_nodes, 6))
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # VTU filename
    method = result.method
    mesh_name = result.mesh_name
    output_file = output_dir / f"{mesh_name}_{method}_step{step.step:02d}.vtu"
    
    # Write VTU
    title = f"Linear Hardening - {method} - Step {step.step}"
    write_point_data_vtu_3d(
        output=output_file,
        nodes=nodes_3d,
        displacement=displacement_3d,
        pressure=pressure_field,
        stress=stress_3d,
        title=title,
        cells=result.model.cells,
    )
    
    return output_file


def export_plastic_strain_to_txt(
    result: CaseResult,
    step: StepResult,
    output_dir: Path
) -> Path:
    """Export plastic strain field to text file.
    
    Args:
        result: Complete case result
        step: Step to export
        output_dir: Output directory
        
    Returns:
        Path to created text file
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    method = result.method
    mesh_name = result.mesh_name
    output_file = output_dir / f"{mesh_name}_{method}_step{step.step:02d}_plastic_strain.txt"
    
    header = (
        f"Equivalent plastic strain at step {step.step}\n"
        f"Method: {method}, Mesh: {mesh_name}\n"
        f"Pressure: {step.pressure:.4f} MPa, Load factor: {step.load_factor:.4f}"
    )
    
    np.savetxt(
        output_file,
        step.state.equivalent_plastic_strain,
        fmt='%.10e',
        header=header
    )
    
    return output_file


# ============================================================
# CSV EXPORT
# ============================================================


def export_to_csv(result: CaseResult, output_file: Path):
    """Save complete case result to CSV file.
    
    Args:
        result: Case result to save
        output_file: Output CSV file path
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Header
        writer.writerow([
            'step', 'load_factor', 'pressure_MPa', 'u_r_inner', 
            'max_plastic_strain', 'n_plastic_points', 'n_iterations',
            'residual_norm', 'internal_work', 'external_work'
        ])
        
        # Data rows
        for step in result.steps:
            writer.writerow([
                step.step,
                step.load_factor,
                step.pressure,
                step.u_r_inner,
                step.max_plastic_strain,
                step.n_plastic_points,
                step.n_iterations,
                step.residual_norm,
                step.internal_work,
                step.external_work,
            ])


# ============================================================
# JSON METADATA EXPORT
# ============================================================


def export_metadata(result: CaseResult, output_file: Path):
    """Save case metadata to JSON file.
    
    Args:
        result: Case result
        output_file: Output JSON file path
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    config = result.model.config
    
    metadata = {
        'method': result.method,
        'mesh': result.mesh_name,
        'n_nodes': result.n_nodes,
        'converged': result.converged,
        'n_steps_completed': len(result.steps),
        'n_steps_total': config.n_steps,
        'geometry': {
            'Ri': config.Ri,
            'Re': config.Re,
        },
        'material': {
            'E': config.E,
            'nu': config.nu,
            'sigma_y0': config.sigma_y0,
            'Et': config.Et,
            'H': config.H,
        },
        'discretization': {
            'horizon_factor': config.horizon_factor,
            'horizon': result.model.horizon,
            'spacing': result.model.spacing,
            'stabilization_scale': config.stabilization_scale,
        },
        'solver': {
            'max_iterations': config.max_iterations,
            'residual_tolerance': config.residual_tolerance,
        }
    }
    
    with open(output_file, 'w') as f:
        json.dump(metadata, f, indent=2)


# ============================================================
# UNIFIED EXPORT FUNCTION
# ============================================================


def export_results(
    result: CaseResult,
    output_dir: Path,
    verbose: bool = True
):
    """Export all results (CSV + JSON metadata).
    
    Args:
        result: Complete case result
        output_dir: Output directory
        verbose: Print file paths
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate case name
    mesh_name = result.mesh_name
    method = result.method
    n_nodes = result.n_nodes
    h_factor = result.model.config.horizon_factor
    case_name = f"{mesh_name}_{method}_n{n_nodes}_h{h_factor}"
    
    # Export CSV
    csv_file = output_dir / f"{case_name}.csv"
    export_to_csv(result, csv_file)
    
    # Export metadata
    json_file = output_dir / f"{case_name}.json"
    export_metadata(result, json_file)
    
    if verbose:
        print(f"\nResults saved:")
        print(f"  CSV: {csv_file.name}")
        print(f"  Metadata: {json_file.name}")
