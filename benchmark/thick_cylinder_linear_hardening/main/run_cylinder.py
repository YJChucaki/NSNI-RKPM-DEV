"""Solve linear hardening thick-walled cylinder benchmark.

Simplified workflow:
1. Import model (via import_cylinder)
2. Apply boundary conditions and solve incrementally
3. Export results

All physical computations (pressure force, displacement extraction) are in this file.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from assemble import SmallStrainPlasticityRKPMAssembler
from solvers import SmallStrainNewtonOptions, SmallStrainNewtonSolver

# Handle both module and script imports
try:
    from .import_cylinder import CylinderConfig, CylinderModel, import_cylinder
    from .output_cylinder import StepResult, CaseResult, export_results
except ImportError:
    from import_cylinder import CylinderConfig, CylinderModel, import_cylinder
    from output_cylinder import StepResult, CaseResult, export_results


# ============================================================
# DIRECTORIES
# ============================================================

MESH_DIR = CASE_ROOT / "mesh"
RESULT_DIR = CASE_ROOT / "results"
VTU_DIR = CASE_ROOT / "vtu_output"


# ============================================================
# PHYSICS COMPUTATIONS (moved from output_cylinder.py)
# ============================================================


def _compute_pressure_force(
    nodes: np.ndarray,
    inner_nodes: np.ndarray,
    pressure: float,
    dim: int = 2
) -> np.ndarray:
    """Compute nodal forces from internal pressure on quarter cylinder.
    
    Args:
        nodes: Node coordinates (n_nodes, 2)
        inner_nodes: Indices of inner wall nodes
        pressure: Internal pressure (positive = outward)
        dim: Dimension (2 for plane strain)
        
    Returns:
        Force vector (n_dofs,)
    """
    n_nodes = len(nodes)
    force = np.zeros(n_nodes * dim)
    
    # Sort inner nodes by angle
    inner_coords = nodes[inner_nodes]
    angles = np.arctan2(inner_coords[:, 1], inner_coords[:, 0])
    sorted_idx = np.argsort(angles)
    sorted_nodes = inner_nodes[sorted_idx]
    sorted_coords = inner_coords[sorted_idx]
    
    # Integrate pressure over segments
    n_inner = len(sorted_nodes)
    for i in range(n_inner - 1):
        i_node = sorted_nodes[i]
        j_node = sorted_nodes[i + 1]
        i_coord = sorted_coords[i]
        j_coord = sorted_coords[i + 1]
        
        # Segment properties
        midpoint = 0.5 * (i_coord + j_coord)
        length = np.linalg.norm(j_coord - i_coord)
        
        # Outward normal at midpoint
        normal = midpoint / np.linalg.norm(midpoint)
        
        # Segment force (negative normal because pressure pushes outward)
        segment_force = pressure * length * (-normal)
        
        # Distribute to nodes
        force[i_node * dim : i_node * dim + 2] += 0.5 * segment_force
        force[j_node * dim : j_node * dim + 2] += 0.5 * segment_force
    
    return force


def _extract_radial_displacement(
    displacement: np.ndarray,
    inner_nodes: np.ndarray,
    nodes: np.ndarray
) -> float:
    """Extract average radial displacement at inner wall.
    
    Args:
        displacement: Displacement coefficients (n_dofs,) or (n_nodes, dim)
        inner_nodes: Indices of inner wall nodes
        nodes: Node coordinates (n_nodes, dim)
        
    Returns:
        Average radial displacement (positive = outward)
    """
    dim = 2
    n_inner = len(inner_nodes)
    u_r_sum = 0.0
    
    # Handle both (n_nodes, dim) and flat (n_dofs,) formats
    if displacement.ndim == 2:
        for node in inner_nodes:
            coord = nodes[node]
            r = np.linalg.norm(coord)
            if r > 1e-12:
                n_vec = coord / r
                u_r = np.dot(displacement[node], n_vec)
                u_r_sum += u_r
    else:
        for node in inner_nodes:
            coord = nodes[node]
            r = np.linalg.norm(coord)
            if r > 1e-12:
                n_vec = coord / r
                u_node = displacement[node * dim : node * dim + 2]
                u_r = np.dot(u_node, n_vec)
                u_r_sum += u_r
    
    return u_r_sum / n_inner if n_inner > 0 else 0.0


# ============================================================
# SOLVE WORKFLOW
# ============================================================


def solve_cylinder(
    model: CylinderModel,
    verbose: bool = True,
    export_vtu: bool = True,
) -> CaseResult:
    """Solve linear hardening cylinder benchmark.
    
    Complete workflow:
    1. Build boundary conditions (inlined)
    2. Create assembler and solver
    3. Incremental loading loop
    4. Export results at selected steps
    
    Args:
        model: Imported cylinder model
        verbose: Print progress
        export_vtu: Export VTU files at selected steps
        
    Returns:
        Complete case result
    """
    config = model.config
    dim = 2
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Method: {config.method}, Mesh: {model.mesh_name}")
        print(f"{'='*70}")
        print(f"Nodes: {model.n_nodes}")
        print(f"Horizon: {model.horizon:.4f} mm")
        print(f"H: {config.H:.2f} MPa")
        print(f"q_lim: {config.q_lim:.2f} MPa")
        
    # --------------------------------------------------------
    # 1. Build boundary conditions (inlined - no separate function)
    # --------------------------------------------------------
    
    # x=0 symmetry: u_x = 0
    x_sym_dofs = model.x_symmetry_nodes * dim + 0
    
    # y=0 symmetry: u_y = 0
    y_sym_dofs = model.y_symmetry_nodes * dim + 1
    
    # Combine and create BC arrays
    bc_dofs = np.concatenate([x_sym_dofs, y_sym_dofs])
    bc_values = np.zeros(len(bc_dofs))
    
    # --------------------------------------------------------
    # 2. Create assembler and solver
    # --------------------------------------------------------
    
    assembler = SmallStrainPlasticityRKPMAssembler(
        model=model.model,
        material=model.material,
        approximation=model.rkpm,
        integration=model.integration,
    )
    
    solver_options = SmallStrainNewtonOptions(
        max_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
    )
    
    solver = SmallStrainNewtonSolver(
        assembler=assembler,
        options=solver_options,
    )
    
    # --------------------------------------------------------
    # 3. Incremental loading loop
    # --------------------------------------------------------
    
    steps = []
    t_start = time.time()
    
    if verbose:
        print(f"\nIncremental Solving:")
        print(f"{'Step':<6} {'λ':<10} {'p (MPa)':<12} {'u_r (mm)':<14} "
              f"{'max(εᵖ)':<12} {'N_plastic':<10} {'Iter':<6} {'VTU':<5}")
        print("-" * 90)
    
    for i, load_factor in enumerate(config.load_factors, start=1):
        try:
            # Pressure for this step
            pressure = load_factor * config.q_lim
            
            # Compute pressure force (using local function)
            force = _compute_pressure_force(
                model.nodes,
                model.inner_wall_nodes,
                pressure,
                dim
            )
            
            # Solve
            u, state, converged, n_iter = solver.solve(
                external_force=force,
                bc_dofs=bc_dofs,
                bc_values=bc_values,
            )
            
            if not converged:
                if verbose:
                    print(f"{i:<6} FAILED: Newton did not converge")
                break
            
            # Extract results (using local function)
            u_r = _extract_radial_displacement(u, model.inner_wall_nodes, model.nodes)
            
            # Plastic statistics
            max_ep = float(np.max(state.equivalent_plastic_strain))
            n_plastic = int(np.sum(state.equivalent_plastic_strain > 1e-8))
            
            # Store step result
            step_result = StepResult(
                step=i,
                load_factor=load_factor,
                pressure=pressure,
                displacement=u,
                state=state,
                u_r_inner=u_r,
                max_plastic_strain=max_ep,
                n_plastic_points=n_plastic,
                n_iterations=n_iter,
            )
            steps.append(step_result)
            
            # Export VTU if requested
            vtu_marker = ""
            if export_vtu and i in config.vtu_export_steps:
                try:
                    from .output_cylinder import export_step_to_vtu, export_plastic_strain_to_txt
                except ImportError:
                    from output_cylinder import export_step_to_vtu, export_plastic_strain_to_txt
                    
                temp_result = CaseResult(
                    model=model,
                    steps=[step_result],
                    converged=False,
                )
                export_step_to_vtu(temp_result, step_result, VTU_DIR)
                export_plastic_strain_to_txt(temp_result, step_result, VTU_DIR)
                vtu_marker = "[VTU]"
            
            if verbose:
                print(f"{i:<6} {load_factor:<10.4f} {pressure:<12.2f} {u_r:<14.6e} "
                      f"{max_ep:<12.6e} {n_plastic:<10} {n_iter:<6} {vtu_marker:<5}")
            
        except Exception as e:
            if verbose:
                print(f"{i:<6} FAILED: {str(e)[:60]}")
            break
    
    t_elapsed = time.time() - t_start
    converged = len(steps) == config.n_steps
    
    if verbose:
        print("-" * 90)
        print(f"Completed {len(steps)}/{config.n_steps} steps in {t_elapsed:.1f}s")
        if converged:
            print(f"✓ All steps converged")
        else:
            print(f"✗ Stopped at step {len(steps)}")
    
    return CaseResult(
        model=model,
        steps=steps,
        converged=converged,
    )


# ============================================================
# MAIN ENTRY POINT
# ============================================================


def run_benchmark(
    mesh_file: str,
    method: str,
    config_overrides: dict = None,
    export_vtu: bool = True,
    save_results: bool = True,
    verbose: bool = True,
) -> CaseResult:
    """Run a single benchmark case.
    
    Args:
        mesh_file: Mesh filename (relative to MESH_DIR)
        method: RKPM method ('NIRKPM', 'NSRKPM', 'NSRKPMDEV')
        config_overrides: Optional dict to override default config values
        export_vtu: Export VTU files
        save_results: Save CSV and metadata
        verbose: Print progress
        
    Returns:
        Complete case result
    """
    # Create default config
    config_dict = {
        'mesh_path': MESH_DIR / mesh_file,
        'method': method,
    }
    
    # Apply user overrides
    if config_overrides:
        config_dict.update(config_overrides)
    
    # Build unified config
    config = CylinderConfig(**config_dict)
    
    # Import model
    model = import_cylinder(config)
    
    # Solve
    result = solve_cylinder(
        model=model,
        verbose=verbose,
        export_vtu=export_vtu,
    )
    
    # Save results
    if save_results and result.converged:
        export_results(result, RESULT_DIR, verbose=verbose)
    
    return result


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================


if __name__ == '__main__':
    mesh = 'cylinder_fine.msh'
    method = 'NIRKPM'
    
    if len(sys.argv) > 1:
        mesh = sys.argv[1]
    if len(sys.argv) > 2:
        method = sys.argv[2]
    
    print(f"\nLinear Hardening Thick Cylinder Benchmark")
    print(f"Mesh: {mesh}")
    print(f"Method: {method}")
    
    result = run_benchmark(
        mesh_file=mesh,
        method=method,
        export_vtu=True,
        save_results=True,
        verbose=True,
    )
    
    if result.converged:
        print(f"\n✓ SUCCESS")
    else:
        print(f"\n✗ INCOMPLETE")
