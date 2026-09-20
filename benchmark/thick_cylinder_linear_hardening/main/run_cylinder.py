"""Solve linear hardening thick-walled cylinder benchmark.

Simplified workflow:
1. Import model (via import_cylinder)
2. Apply boundary conditions and solve incrementally
3. Export results

Natural boundary loads are assembled through the shared assemble interface.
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

from assemble import SmallStrainPlasticityRKPMAssembler, assemble_boundary_load
from solvers.constraints import NonlinearConstraintHandler, load_scaled_displacement
from solvers import (
    SmallStrainNewtonConvergenceError,
    SmallStrainNewtonOptions,
    SmallStrainNewtonSolver,
    build_prescribed_displacement,
    merge_fixed_dof_constraints,
)

# Handle both module and script imports
try:
    from .import_cylinder import (
        METHOD_MODES,
        CylinderConfig,
        CylinderModel,
        import_cylinder,
    )
    from .output_cylinder import StepResult, CaseResult, export_results
except ImportError:
    from import_cylinder import (
        METHOD_MODES,
        CylinderConfig,
        CylinderModel,
        import_cylinder,
    )
    from output_cylinder import StepResult, CaseResult, export_results


# ============================================================
# DIRECTORIES
# ============================================================

MESH_DIR = CASE_ROOT / "mesh"
RESULT_DIR = CASE_ROOT / "results"/"results0918"
VTU_DIR = CASE_ROOT / "vtu_output"/"vtu_output0918"

# Select the default case here when running this file directly.
# Command-line arguments still override these values:
#   python run_cylinder.py <mesh-file> <method>
SELECTED_MESH = "cylinder_fine.msh"
SELECTED_METHOD = "NIRKPM"


# ============================================================
# PHYSICS COMPUTATIONS (moved from output_cylinder.py)
# ============================================================


def _extract_radial_displacement(
    displacement: np.ndarray,
    inner_nodes: np.ndarray,
    nodes: np.ndarray
) -> float:
    """Extract average radial displacement at inner wall.
    
    Args:
        displacement: Displacement coefficients (n_nodes, 2)
        inner_nodes: Indices of inner wall nodes
        nodes: Node coordinates (n_nodes, dim)
        
    Returns:
        Average radial displacement (positive = outward)
    """
    inner_coordinates = nodes[inner_nodes]
    radial_directions = inner_coordinates / np.linalg.norm(
        inner_coordinates, axis=1, keepdims=True)
    radial_displacements = np.sum(
        displacement[inner_nodes] * radial_directions, axis=1)
    return float(np.mean(radial_displacements))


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
    1. Build boundary conditions from named physical groups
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
    # 1. Build boundary conditions
    # --------------------------------------------------------

    fixed = merge_fixed_dof_constraints(
        build_prescribed_displacement(
            model.model,
            physical_group="x_symmetry",
            components=(0,),
            displacement=0.0,
        ),
        build_prescribed_displacement(
            model.model,
            physical_group="y_symmetry",
            components=(1,),
            displacement=0.0,
        ),
    )
    
    # --------------------------------------------------------
    # 2. Create assembler and solver
    # --------------------------------------------------------

    approximation = model.rkpm.evaluate(model.model, model.model.nodes)

    assembler = SmallStrainPlasticityRKPMAssembler(
        model=model.model,
        material=model.material,
        approximation=approximation,
        stabilization_mode=METHOD_MODES[config.method][0],
        stabilization_scale=(
            METHOD_MODES[config.method][1]*config.stabilization_scale),
    )
    
    solver_options = SmallStrainNewtonOptions(
        load_steps=config.n_steps,
        load_step_exponent=0.5,
        maximum_iterations=config.max_iterations,
        residual_tolerance=config.residual_tolerance,
    )

    reference_internal_pressure = config.load_factors[-1] * config.q_lim
    reference_external_force = assemble_boundary_load(
        model.geometry,
        physical_group="inner_wall",
        pressure=reference_internal_pressure,
    )

    solver = SmallStrainNewtonSolver(
        assembler=assembler,
        reference_external_force=reference_external_force,
        constraints=NonlinearConstraintHandler(
            assembler.num_dofs,
            fixed_dofs=fixed.dofs,
            prescribed_values=load_scaled_displacement(fixed.values),
        ),
        options=solver_options,
    )
    
    # --------------------------------------------------------
    # 3. Incremental loading loop
    # --------------------------------------------------------
    
    steps = []
    t_start = time.time()
    # Previous values are the converged n state in equations (136)-(190).
    previous_displacement = np.zeros((model.n_nodes, dim))
    previous_internal_force = np.zeros_like(reference_external_force)
    previous_external_force = np.zeros_like(reference_external_force)
    cumulative_internal_work = 0.0
    cumulative_external_work = 0.0
    
    if verbose:
        print(f"\nIncremental Solving:")
        print(f"{'Step':<6} {'λ':<10} {'p (MPa)':<12} {'u_r (mm)':<14} "
              f"{'max(εᵖ)':<12} {'N_plastic':<10} {'Iter':<6} {'VTU':<5}")
        print("-" * 90)
    
    solver_converged = True
    try:
        solution = solver.solve()
        committed_displacements = solution.committed_displacements
        committed_states = solution.committed_states
        iterations = solution.iterations
    except SmallStrainNewtonConvergenceError as error:
        solver_converged = False
        committed_displacements = error.committed_displacements
        committed_states = error.committed_states
        iterations = error.iterations
        if verbose:
            print(f"FAILED: {error}")

    committed_steps = zip(
        config.load_factors,
        committed_displacements,
        committed_states,
    )
    for step_number, step_data in enumerate(committed_steps, start=1):
        load_factor, displacement, material_state = step_data
        # Pressure for this step
        internal_pressure = load_factor * config.q_lim

        global_iteration_count = sum(
            item.load_step == step_number for item in iterations)
        step_iterations = [
            item for item in iterations if item.load_step == step_number]
        residual_norm = (step_iterations[-1].residual_norm
                         if step_iterations else float('nan'))
        previous_material_state = (
            committed_states[step_number - 2]
            if step_number > 1 else assembler.initial_state())
        displacement_increment = (
            displacement - previous_displacement).reshape(-1)
        internal_force = assembler.assemble(
            displacement_increment,
            previous_material_state,
            external_force=np.zeros_like(reference_external_force),
        ).internal_force
        normalized_load_factor = load_factor / config.load_factors[-1]
        external_force = normalized_load_factor * reference_external_force
        cumulative_internal_work += 0.5 * float(np.dot(
            displacement_increment,
            previous_internal_force + internal_force))
        cumulative_external_work += 0.5 * float(np.dot(
            displacement_increment,
            previous_external_force + external_force))

        # Extract results (using local function)
        inner_radial_displacement = _extract_radial_displacement(
            displacement, model.inner_wall_nodes, model.nodes)

        # Plastic statistics
        equivalent_plastic_strain = material_state.equivalent_plastic_strain
        max_equivalent_plastic_strain = float(
            np.max(equivalent_plastic_strain))
        n_plastic_points = int(np.sum(equivalent_plastic_strain > 1e-8))

        # Store step result
        step_result = StepResult(
            step=step_number,
            load_factor=load_factor,
            pressure=internal_pressure,
            displacement=displacement,
            state=material_state,
            u_r_inner=inner_radial_displacement,
            max_plastic_strain=max_equivalent_plastic_strain,
            n_plastic_points=n_plastic_points,
            n_iterations=global_iteration_count,
            residual_norm=residual_norm,
            internal_work=cumulative_internal_work,
            external_work=cumulative_external_work,
        )
        steps.append(step_result)
        previous_displacement = displacement.copy()
        previous_internal_force = internal_force
        previous_external_force = external_force

        # Export VTU if requested
        vtu_marker = ""
        if export_vtu and step_number in config.vtu_export_steps:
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
            print(
                f"{step_number:<6} {load_factor:<10.4f} "
                f"{internal_pressure:<12.2f} "
                f"{inner_radial_displacement:<14.6e} "
                f"{max_equivalent_plastic_strain:<12.6e} "
                f"{n_plastic_points:<10} {global_iteration_count:<6} "
                f"{vtu_marker:<5}")
    
    t_elapsed = time.time() - t_start
    converged = solver_converged and len(steps) == config.n_steps
    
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
    mesh = SELECTED_MESH
    method = SELECTED_METHOD
    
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
