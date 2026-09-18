"""Run all three RKPM methods on all three meshes."""

from pathlib import Path
import sys

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from run_cylinder import run_benchmark


MESHES = [
    'cylinder_coarse.msh',
    'cylinder_medium.msh',
    'cylinder_fine.msh',
]

METHODS = [
    'NIRKPM',
    'NSRKPM',
    'NSRKPMDEV',
]


def main():
    """Run all 9 configurations (3 meshes × 3 methods)."""
    print("="*70)
    print("Linear Hardening Thick Cylinder - Batch Run")
    print("="*70)
    print(f"Meshes: {len(MESHES)}")
    print(f"Methods: {len(METHODS)}")
    print(f"Total configurations: {len(MESHES) * len(METHODS)}")
    print()
    
    results = {}
    n_success = 0
    n_fail = 0
    
    for mesh in MESHES:
        for method in METHODS:
            config_name = f"{Path(mesh).stem}_{method}"
            print(f"\n{'='*70}")
            print(f"Running: {config_name}")
            print(f"{'='*70}")
            
            try:
                result = run_benchmark(
                    mesh_file=mesh,
                    method=method,
                    export_vtu=False,  # Don't export VTU in batch mode
                    save_results=True,
                    verbose=True,
                )
                
                results[config_name] = result
                
                if result.converged:
                    n_success += 1
                    print(f"✓ {config_name} SUCCESS")
                else:
                    n_fail += 1
                    print(f"✗ {config_name} INCOMPLETE")
                    
            except Exception as e:
                n_fail += 1
                print(f"✗ {config_name} FAILED: {e}")
                results[config_name] = None
    
    # Summary
    print(f"\n{'='*70}")
    print("BATCH RUN SUMMARY")
    print(f"{'='*70}")
    print(f"Total configurations: {len(MESHES) * len(METHODS)}")
    print(f"Successful: {n_success}")
    print(f"Failed: {n_fail}")
    print()
    
    # Print table
    print(f"{'Mesh':<20} {'NIRKPM':<12} {'NSRKPM':<12} {'NSRKPMDEV':<12}")
    print("-" * 60)
    for mesh in MESHES:
        mesh_name = Path(mesh).stem
        row = [mesh_name]
        for method in METHODS:
            config_name = f"{mesh_name}_{method}"
            if config_name in results and results[config_name]:
                if results[config_name].converged:
                    row.append("✓")
                else:
                    row.append("✗")
            else:
                row.append("ERROR")
        print(f"{row[0]:<20} {row[1]:<12} {row[2]:<12} {row[3]:<12}")
    
    return results


if __name__ == '__main__':
    results = main()
