"""Demonstration of J2 perfect plasticity and linear hardening materials.

This script compares three material models:
1. Perfect plasticity (H=0) - ideal elastic-plastic
2. Linear hardening (H=const) - closed-form solution
3. Saturation hardening - requires local Newton iteration

It shows stress-strain curves, plastic multiplier computation, and
computational efficiency comparisons.
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from materials import J2LinearPlasticity, J2SaturationPlasticity


def uniaxial_stress_response(material, max_strain=0.02, n_steps=100):
    """Compute uniaxial stress response for a material."""
    E = material.young_modulus
    nu = material.poisson_ratio
    
    strains = np.linspace(0, max_strain, n_steps)
    stresses = []
    plastic_strains = []
    
    for eps_11 in strains:
        # Uniaxial stress state: eps_22 = eps_33 = -nu*eps_11
        strain_inc = np.array([eps_11, -nu*eps_11, -nu*eps_11, 0, 0, 0])
        
        # Integrate from virgin state for total response
        response = material.integrate_point(strain_inc, np.zeros(6), 0.0)
        
        stresses.append(response.stress[0])
        plastic_strains.append(response.equivalent_plastic_strain)
    
    return np.array(strains), np.array(stresses), np.array(plastic_strains)


def efficiency_comparison():
    """Compare computational efficiency of different models."""
    import time
    
    E = 210e3
    nu = 0.3
    sigma_y0 = 200.0
    
    materials = [
        ("Perfect Plasticity", J2LinearPlasticity(E, nu, sigma_y0, 0.0)),
        ("Linear Hardening", J2LinearPlasticity(E, nu, sigma_y0, 2000.0)),
        ("Saturation", J2SaturationPlasticity(E, nu, sigma_y0, 2000.0, 400.0, 20.0))
    ]
    
    # Test strain that causes plastic deformation
    strain = np.array([5e-3, -1.5e-3, -1.5e-3, 0, 0, 0])
    n_iterations = 10000
    
    print("\n" + "="*60)
    print("Computational Efficiency Comparison")
    print("="*60)
    print(f"Test: {n_iterations} material point integrations")
    print(f"Strain: axial={strain[0]:.1e}, lateral={strain[1]:.1e}\n")
    
    for name, material in materials:
        start = time.perf_counter()
        for _ in range(n_iterations):
            response = material.integrate_point(strain, np.zeros(6), 0.0)
        elapsed = time.perf_counter() - start
        
        print(f"{name}:")
        print(f"  Total time: {elapsed*1000:.2f} ms")
        print(f"  Per point:  {elapsed/n_iterations*1e6:.2f} μs")
        if hasattr(response, 'local_iterations'):
            print(f"  Iterations: {response.local_iterations}")
        print()


def demonstrate_materials():
    """Show key differences between material models."""
    
    E = 210e3
    nu = 0.3
    sigma_y0 = 200.0
    H_linear = 2000.0
    
    # Define materials
    perfect = J2LinearPlasticity(E, nu, sigma_y0, linear_hardening=0.0)
    linear = J2LinearPlasticity(E, nu, sigma_y0, linear_hardening=H_linear)
    saturation = J2SaturationPlasticity(
        E, nu, sigma_y0,
        linear_hardening=H_linear,
        saturation_stress=400.0,
        saturation_rate=20.0
    )
    
    print("\nJ2 Linear Plasticity Demonstration")
    print("="*60)
    
    # Material properties
    print("\nMaterial Properties:")
    print(f"  Young's Modulus E = {E:.0f} MPa")
    print(f"  Poisson's Ratio ν = {nu}")
    print(f"  Shear Modulus G = {perfect.shear_modulus:.0f} MPa")
    print(f"  Initial Yield σ_y0 = {sigma_y0:.0f} MPa")
    
    # Stress-strain comparison
    print("\n" + "="*60)
    print("Stress-Strain Response (Uniaxial Tension)")
    print("="*60)
    
    max_strain = 0.01
    materials = [
        (perfect, "Perfect Plasticity (H=0)"),
        (linear, f"Linear Hardening (H={H_linear})"),
        (saturation, "Saturation Hardening")
    ]
    
    print(f"\n{'Strain (%)':>12} | {'Perfect':>12} | {'Linear':>12} | {'Saturation':>12}")
    print("-"*60)
    
    for eps_percent in [0.05, 0.1, 0.2, 0.5, 1.0]:
        eps = eps_percent / 100.0
        strain_vec = np.array([eps, -nu*eps, -nu*eps, 0, 0, 0])
        
        stresses = []
        for mat, _ in materials:
            response = mat.integrate_point(strain_vec, np.zeros(6), 0.0)
            stresses.append(response.stress[0])
        
        print(f"{eps_percent:>12.2f} | {stresses[0]:>10.1f} | {stresses[1]:>10.1f} | {stresses[2]:>10.1f}")
    
    # Plastic multiplier formula
    print("\n" + "="*60)
    print("Plastic Multiplier Solution")
    print("="*60)
    
    strain = np.array([5e-3, -1.5e-3, -1.5e-3, 0, 0, 0])
    
    print("\nPerfect Plasticity:")
    print("  Formula: Δγ = (q^trial - σ_y0) / 3G")
    response = perfect.integrate_point(strain, np.zeros(6), 0.0)
    print(f"  Result: Δγ = {response.equivalent_plastic_strain:.6e}")
    print("  ✓ Closed-form solution, no iteration\n")
    
    print("Linear Hardening:")
    print("  Formula: Δγ = f^trial / (3G + H)")
    response = linear.integrate_point(strain, np.zeros(6), 0.0)
    print(f"  Result: Δγ = {response.equivalent_plastic_strain:.6e}")
    print("  ✓ Closed-form solution, no iteration\n")
    
    print("Saturation Hardening:")
    print("  Formula: g(Δγ) = q^tr - 3GΔγ - σ_y(ε̄ᵖ + Δγ) = 0")
    response = saturation.integrate_point(strain, np.zeros(6), 0.0)
    print(f"  Result: Δγ = {response.equivalent_plastic_strain:.6e}")
    print(f"  ✓ Local Newton: {response.local_iterations} iteration(s)")


if __name__ == "__main__":
    demonstrate_materials()
    efficiency_comparison()
    
    print("\n" + "="*60)
    print("Key Takeaways:")
    print("="*60)
    print("✓ Perfect plasticity: Constant yield stress, closed-form Δγ")
    print("✓ Linear hardening: Linear yield growth, closed-form Δγ")  
    print("✓ Saturation: Nonlinear hardening, iterative Δγ solution")
    print("✓ Linear models significantly faster due to no iteration")
    print("="*60)
