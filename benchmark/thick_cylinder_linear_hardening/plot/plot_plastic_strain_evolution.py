"""Plot plastic strain evolution for linear hardening thick cylinder benchmark."""

from pathlib import Path
import sys
import csv

import matplotlib.pyplot as plt
import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = CASE_ROOT / "results"
PNG_DIR = CASE_ROOT / "png"


def load_case_data(csv_file: Path) -> dict:
    """Load case data from CSV file."""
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
    
    for key in data:
        data[key] = np.array(data[key])
    
    return data


def plot_plastic_strain_vs_pressure(mesh_name: str = 'cylinder_fine'):
    """Plot maximum plastic strain vs pressure for all methods.
    
    Args:
        mesh_name: Mesh name without extension
    """
    methods = ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']
    colors = {'NIRKPM': 'C0', 'NSRKPM': 'C1', 'NSRKPMDEV': 'C2'}
    markers = {'NIRKPM': 'o', 'NSRKPM': 's', 'NSRKPMDEV': '^'}
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    q_lim = None
    
    for method in methods:
        csv_files = list(RESULT_DIR.glob(f"{mesh_name}_{method}_*.csv"))
        if not csv_files:
            print(f"Warning: No data found for {mesh_name}_{method}")
            continue
        
        csv_file = csv_files[0]
        data = load_case_data(csv_file)
        
        if q_lim is None and len(data['load_factor']) > 0:
            q_lim = data['pressure'][0] / data['load_factor'][0]
        
        p_norm = data['pressure'] / q_lim if q_lim else data['pressure']
        
        ax.plot(p_norm, data['max_plastic_strain'],
               marker=markers[method],
               color=colors[method],
               label=method,
               linewidth=2,
               markersize=6,
               markevery=2)
    
    ax.set_xlabel(r'Normalized Pressure $p/q_{\mathrm{lim}}$', fontsize=12)
    ax.set_ylabel(r'Maximum Plastic Strain $\varepsilon^p_{\mathrm{max}}$', fontsize=12)
    ax.set_title(f'Plastic Strain Evolution - {mesh_name.replace("_", " ").title()}',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PNG_DIR / f"{mesh_name}_plastic_strain_evolution.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    plt.close()


def plot_plastic_zone_growth(mesh_name: str = 'cylinder_fine'):
    """Plot plastic zone growth (number of plastic points) vs pressure.
    
    Args:
        mesh_name: Mesh name without extension
    """
    methods = ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']
    colors = {'NIRKPM': 'C0', 'NSRKPM': 'C1', 'NSRKPMDEV': 'C2'}
    markers = {'NIRKPM': 'o', 'NSRKPM': 's', 'NSRKPMDEV': '^'}
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    q_lim = None
    
    for method in methods:
        csv_files = list(RESULT_DIR.glob(f"{mesh_name}_{method}_*.csv"))
        if not csv_files:
            continue
        
        csv_file = csv_files[0]
        data = load_case_data(csv_file)
        
        if q_lim is None and len(data['load_factor']) > 0:
            q_lim = data['pressure'][0] / data['load_factor'][0]
        
        p_norm = data['pressure'] / q_lim if q_lim else data['pressure']
        
        ax.plot(p_norm, data['n_plastic'],
               marker=markers[method],
               color=colors[method],
               label=method,
               linewidth=2,
               markersize=6,
               markevery=2)
    
    ax.set_xlabel(r'Normalized Pressure $p/q_{\mathrm{lim}}$', fontsize=12)
    ax.set_ylabel('Number of Plastic Points', fontsize=12)
    ax.set_title(f'Plastic Zone Growth - {mesh_name.replace("_", " ").title()}',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PNG_DIR / f"{mesh_name}_plastic_zone_growth.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    plt.close()


def plot_combined_plastic_analysis():
    """Create combined plot showing plastic strain and zone growth."""
    methods = ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']
    mesh_name = 'cylinder_fine'
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    colors = {'NIRKPM': 'C0', 'NSRKPM': 'C1', 'NSRKPMDEV': 'C2'}
    markers = {'NIRKPM': 'o', 'NSRKPM': 's', 'NSRKPMDEV': '^'}
    
    q_lim = None
    
    for method in methods:
        csv_files = list(RESULT_DIR.glob(f"{mesh_name}_{method}_*.csv"))
        if not csv_files:
            continue
        
        csv_file = csv_files[0]
        data = load_case_data(csv_file)
        
        if q_lim is None and len(data['load_factor']) > 0:
            q_lim = data['pressure'][0] / data['load_factor'][0]
        
        p_norm = data['pressure'] / q_lim if q_lim else data['pressure']
        
        # Plastic strain
        ax1.plot(p_norm, data['max_plastic_strain'],
                marker=markers[method],
                color=colors[method],
                label=method,
                linewidth=2,
                markersize=6,
                markevery=2)
        
        # Plastic zone
        ax2.plot(p_norm, data['n_plastic'],
                marker=markers[method],
                color=colors[method],
                label=method,
                linewidth=2,
                markersize=6,
                markevery=2)
    
    # Configure axes
    ax1.set_xlabel(r'$p/q_{\mathrm{lim}}$', fontsize=12)
    ax1.set_ylabel(r'Max Plastic Strain $\varepsilon^p_{\mathrm{max}}$', fontsize=12)
    ax1.set_title('Plastic Strain Evolution', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='best')
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel(r'$p/q_{\mathrm{lim}}$', fontsize=12)
    ax2.set_ylabel('Number of Plastic Points', fontsize=12)
    ax2.set_title('Plastic Zone Growth', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10, loc='best')
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle('Plasticity Analysis - Fine Mesh',
                fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PNG_DIR / "plastic_analysis_combined.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    
    plt.close()


if __name__ == '__main__':
    print("Generating plastic strain plots...")
    
    # Individual plots for fine mesh
    plot_plastic_strain_vs_pressure('cylinder_fine')
    plot_plastic_zone_growth('cylinder_fine')
    
    # Combined analysis
    plot_combined_plastic_analysis()
    
    print("\nAll plastic strain plots generated successfully!")
