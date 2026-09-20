"""Plot plastic strain evolution for linear hardening thick cylinder benchmark."""

from pathlib import Path
import sys
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

CASE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = CASE_ROOT.parents[1] / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from preprocessing.readers import read_msh

RESULT_DIR = CASE_ROOT / "results" / "results0918"
MESH_DIR = CASE_ROOT / "mesh"
VTU_DIR = CASE_ROOT / "vtu_output" / "vtu_output0918"
PNG_DIR = CASE_ROOT / "png" / "results0918"


def result_csv(mesh_name: str, method: str) -> Path:
    """Return the newest versioned result CSV for a mesh and method."""
    candidates = sorted(RESULT_DIR.glob(f"{mesh_name}_{method}_n*_h*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No result CSV for {mesh_name}_{method}")
    return candidates[-1]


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
        try:
            csv_file = result_csv(mesh_name, method)
        except FileNotFoundError:
            print(f"Warning: No data found for {mesh_name}_{method}")
            continue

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
    output_file = PNG_DIR / "plastic_strain_evolution.png"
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
        try:
            csv_file = result_csv(mesh_name, method)
        except FileNotFoundError:
            continue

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


def plot_plastic_region(
    mesh_name: str = 'cylinder_fine',
    method: str = 'NIRKPM',
    steps: tuple[int, ...] = (1, 5, 10, 15, 20),
    threshold: float = 1e-8,
):
    """Plot the spatial plastic region at selected load steps.

    A node is classified as plastic when its equivalent plastic strain is
    greater than ``threshold``. The gray points are elastic and the red
    points are plastic.
    """
    mesh_file = MESH_DIR / f'{mesh_name}.msh'
    if not mesh_file.exists():
        raise FileNotFoundError(f'Mesh file not found: {mesh_file}')

    nodes = read_msh(mesh_file, dimension=2).points
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 4),
                             squeeze=False)
    axes = axes[0]
    plastic_color = '#d62728'
    elastic_color = '#bdbdbd'
    plotted = False

    for ax, step in zip(axes, steps):
        strain_file = VTU_DIR / (
            f'{mesh_name}_{method}_step{step:02d}_plastic_strain.txt'
        )
        if not strain_file.exists():
            ax.set_visible(False)
            print(f'Warning: No plastic strain data found: {strain_file}')
            continue

        plastic_strain = np.loadtxt(strain_file)
        if plastic_strain.size != len(nodes):
            raise ValueError(
                f'Node count mismatch for {strain_file}: '
                f'{plastic_strain.size} strains, {len(nodes)} mesh nodes'
            )

        plastic = plastic_strain > threshold
        ax.scatter(nodes[~plastic, 0], nodes[~plastic, 1], s=8,
                   color=elastic_color, label='Elastic')
        ax.scatter(nodes[plastic, 0], nodes[plastic, 1], s=12,
                   color=plastic_color, label='Plastic')
        ax.set_title(f'Step {step}')
        ax.set_aspect('equal')
        ax.set_xlabel('x (mm)')
        ax.set_ylabel('y (mm)')
        ax.grid(True, alpha=0.2)
        plotted = True

    if not plotted:
        plt.close(fig)
        print(f'Warning: No plastic region data found for {mesh_name}_{method}')
        return

    fig.suptitle(
        f'Plastic Region - {mesh_name.replace("_", " ").title()} - {method}',
        fontsize=14,
        fontweight='bold',
    )
    fig.legend(handles=[
        Patch(facecolor=elastic_color, label='Elastic'),
        Patch(facecolor=plastic_color, label='Plastic'),
    ], loc='lower center', ncol=2, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))

    PNG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = PNG_DIR / f'{mesh_name}_{method}_plastic_region.png'
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f'Saved: {output_file}')
    plt.close(fig)


def plot_combined_plastic_analysis():
    """Create combined plot showing plastic strain and zone growth."""
    methods = ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']
    mesh_name = 'cylinder_fine'
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    colors = {'NIRKPM': 'C0', 'NSRKPM': 'C1', 'NSRKPMDEV': 'C2'}
    markers = {'NIRKPM': 'o', 'NSRKPM': 's', 'NSRKPMDEV': '^'}
    
    q_lim = None
    
    for method in methods:
        try:
            csv_file = result_csv(mesh_name, method)
        except FileNotFoundError:
            continue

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
    for method in ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']:
        plot_plastic_region('cylinder_fine', method)
    
    # Combined analysis
    plot_combined_plastic_analysis()
    
    print("\nAll plastic strain plots generated successfully!")
