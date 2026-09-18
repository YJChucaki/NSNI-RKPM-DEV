"""Plot load-displacement curves for linear hardening thick cylinder benchmark."""

from pathlib import Path
import sys
import csv

import matplotlib.pyplot as plt
import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = CASE_ROOT / "results"
PNG_DIR = CASE_ROOT / "png"


def load_case_data(csv_file: Path) -> dict:
    """Load case data from CSV file.
    
    Returns:
        dict with 'load_factor', 'pressure', 'u_r', etc.
    """
    data = {
        'step': [],
        'load_factor': [],
        'pressure': [],
        'u_r': [],
        'max_plastic_strain': [],
        'n_plastic': [],
        'n_iter': [],
    }
    
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data['step'].append(int(row['step']))
            data['load_factor'].append(float(row['load_factor']))
            data['pressure'].append(float(row['pressure_MPa']))
            data['u_r'].append(float(row['u_r_inner']))
            data['max_plastic_strain'].append(float(row['max_plastic_strain']))
            data['n_plastic'].append(int(row['n_plastic_points']))
            data['n_iter'].append(int(row['n_iterations']))
    
    # Convert to arrays
    for key in data:
        data[key] = np.array(data[key])
    
    return data


def plot_all_methods_load_displacement(mesh_name: str = 'cylinder_fine'):
    """Plot load-displacement curves for all three methods on one mesh.
    
    Args:
        mesh_name: Mesh name without extension
    """
    methods = ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']
    colors = {'NIRKPM': 'C0', 'NSRKPM': 'C1', 'NSRKPMDEV': 'C2'}
    markers = {'NIRKPM': 'o', 'NSRKPM': 's', 'NSRKPMDEV': '^'}
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    q_lim = None
    
    for method in methods:
        # Find CSV file
        csv_files = list(RESULT_DIR.glob(f"{mesh_name}_{method}_*.csv"))
        if not csv_files:
            print(f"Warning: No data found for {mesh_name}_{method}")
            continue
        
        csv_file = csv_files[0]
        data = load_case_data(csv_file)
        
        # Compute q_lim from first pressure/load_factor
        if q_lim is None and len(data['load_factor']) > 0:
            q_lim = data['pressure'][0] / data['load_factor'][0]
        
        # Normalized pressure
        p_norm = data['pressure'] / q_lim if q_lim else data['pressure']
        
        # Plot
        ax.plot(data['u_r'], p_norm, 
               marker=markers[method], 
               color=colors[method],
               label=method,
               linewidth=2,
               markersize=6,
               markevery=2)
    
    ax.set_xlabel(r'Inner Wall Radial Displacement $u_r$ (mm)', fontsize=12)
    ax.set_ylabel(r'Normalized Pressure $p/q_{\mathrm{lim}}$', fontsize=12)
    ax.set_title(f'Load-Displacement Curves - {mesh_name.replace("_", " ").title()}', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PNG_DIR / f"{mesh_name}_load_displacement.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    plt.close()


def plot_single_method_all_meshes(method: str = 'NIRKPM'):
    """Plot load-displacement curves for one method on all meshes.
    
    Args:
        method: RKPM method name
    """
    meshes = ['cylinder_coarse', 'cylinder_medium', 'cylinder_fine']
    colors = {'cylinder_coarse': 'C0', 'cylinder_medium': 'C1', 'cylinder_fine': 'C2'}
    markers = {'cylinder_coarse': 'o', 'cylinder_medium': 's', 'cylinder_fine': '^'}
    labels = {'cylinder_coarse': 'Coarse', 'cylinder_medium': 'Medium', 'cylinder_fine': 'Fine'}
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    q_lim = None
    
    for mesh in meshes:
        # Find CSV file
        csv_files = list(RESULT_DIR.glob(f"{mesh}_{method}_*.csv"))
        if not csv_files:
            print(f"Warning: No data found for {mesh}_{method}")
            continue
        
        csv_file = csv_files[0]
        data = load_case_data(csv_file)
        
        # Compute q_lim
        if q_lim is None and len(data['load_factor']) > 0:
            q_lim = data['pressure'][0] / data['load_factor'][0]
        
        # Normalized pressure
        p_norm = data['pressure'] / q_lim if q_lim else data['pressure']
        
        # Plot
        ax.plot(data['u_r'], p_norm,
               marker=markers[mesh],
               color=colors[mesh],
               label=labels[mesh],
               linewidth=2,
               markersize=6,
               markevery=2)
    
    ax.set_xlabel(r'Inner Wall Radial Displacement $u_r$ (mm)', fontsize=12)
    ax.set_ylabel(r'Normalized Pressure $p/q_{\mathrm{lim}}$', fontsize=12)
    ax.set_title(f'Mesh Convergence - {method}',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PNG_DIR / f"{method}_mesh_convergence.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    plt.close()


def plot_combined_overview():
    """Create a combined overview plot with all methods and meshes."""
    methods = ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, method in enumerate(methods):
        ax = axes[idx]
        
        meshes = ['cylinder_coarse', 'cylinder_medium', 'cylinder_fine']
        colors = {'cylinder_coarse': 'C0', 'cylinder_medium': 'C1', 'cylinder_fine': 'C2'}
        markers = {'cylinder_coarse': 'o', 'cylinder_medium': 's', 'cylinder_fine': '^'}
        labels = {'cylinder_coarse': 'Coarse', 'cylinder_medium': 'Medium', 'cylinder_fine': 'Fine'}
        
        q_lim = None
        
        for mesh in meshes:
            csv_files = list(RESULT_DIR.glob(f"{mesh}_{method}_*.csv"))
            if not csv_files:
                continue
            
            csv_file = csv_files[0]
            data = load_case_data(csv_file)
            
            if q_lim is None and len(data['load_factor']) > 0:
                q_lim = data['pressure'][0] / data['load_factor'][0]
            
            p_norm = data['pressure'] / q_lim if q_lim else data['pressure']
            
            ax.plot(data['u_r'], p_norm,
                   marker=markers[mesh],
                   color=colors[mesh],
                   label=labels[mesh],
                   linewidth=2,
                   markersize=5,
                   markevery=3)
        
        ax.set_xlabel(r'$u_r$ (mm)', fontsize=11)
        if idx == 0:
            ax.set_ylabel(r'$p/q_{\mathrm{lim}}$', fontsize=11)
        ax.set_title(method, fontsize=13, fontweight='bold')
        ax.legend(fontsize=9, loc='best')
        ax.grid(True, alpha=0.3)
    
    fig.suptitle('Linear Hardening Thick Cylinder - All Methods', 
                fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PNG_DIR / "overview_all_methods.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    plt.close()


if __name__ == '__main__':
    print("Generating load-displacement plots...")
    
    # Plot all methods on fine mesh
    plot_all_methods_load_displacement('cylinder_fine')
    
    # Plot mesh convergence for each method
    for method in ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']:
        plot_single_method_all_meshes(method)
    
    # Combined overview
    plot_combined_overview()
    
    print("\nAll plots generated successfully!")
