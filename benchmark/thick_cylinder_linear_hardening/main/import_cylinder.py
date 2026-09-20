"""Import mesh and build computational model for linear hardening thick cylinder.

Simplified workflow:
1. Read gmsh mesh file
2. Extract boundary node sets from Physical Groups
3. Build nodal integration and RKPM approximation
4. Create material model
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from approximation.meshfree.rkpm2d import RKPM2D, RKPMOptions
from core import ComputationalModel
from integration import NodalIntegrationData
from materials.j2_saturation import J2SaturationPlasticity
from preprocessing import CellBlock, MeshData, build_model
from preprocessing.nodal_integration import (
    nodal_integration_from_mesh,
    mesh_characteristic_spacing,
)
from preprocessing.readers import read_msh


METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}


# ============================================================
# UNIFIED CONFIGURATION
# ============================================================


@dataclass
class CylinderConfig:
    """Complete configuration for linear hardening cylinder benchmark.
    
    Consolidates geometry, material, RKPM, and solver parameters.
    """
    # Mesh
    mesh_path: Path
    method: str
    
    # Geometry
    Ri: float = 1.0          # Inner radius
    Re: float = 1.3          # Outer radius
    
    # Material
    E: float = 70000.0       # Young's modulus (MPa)
    nu: float = 0.3          # Poisson's ratio
    sigma_y0: float = 250.0  # Initial yield stress (MPa)
    Et: float = 700.0        # Tangent modulus (MPa)
    
    # RKPM
    horizon_factor: float = 1.8
    stabilization_scale: float = 0.1
    
    # Solver
    max_iterations: int = 100
    residual_tolerance: float = 1e-6
    
    # Benchmark
    n_steps: int = 20
    vtu_export_steps: tuple[int, ...] = (1, 5, 10, 15, 20)
    
    @property
    def H(self) -> float:
        """Linear hardening modulus."""
        return self.E * self.Et / (self.E - self.Et)
    
    @property
    def q_lim(self) -> float:
        """Limit pressure for elastic-perfectly plastic cylinder."""
        return (2.0 / np.sqrt(3.0)) * self.sigma_y0 * np.log(self.Re / self.Ri)
    
    @property
    def load_factors(self) -> np.ndarray:
        """Load factors: λᵢ = √(1.1i/n_steps)."""
        return np.array([
            np.sqrt(1.1 * i / self.n_steps) 
            for i in range(1, self.n_steps + 1)
        ])
    
    def __post_init__(self):
        if self.method not in METHOD_MODES:
            raise ValueError(
                f"Unknown method '{self.method}'. "
                f"Available: {list(METHOD_MODES.keys())}"
            )


# ============================================================
# IMPORTED MODEL (simplified from 5 dataclasses to 1)
# ============================================================


@dataclass
class CylinderModel:
    """Complete imported model ready for solving.
    
    Flat structure - no nested dataclasses.
    """
    # Configuration
    config: CylinderConfig
    
    # Core components
    geometry: MeshData                  # Mesh topology and physical groups
    nodes: np.ndarray                    # (n_nodes, 2)
    cells: tuple[CellBlock, ...]
    model: ComputationalModel
    integration: NodalIntegrationData
    rkpm: RKPM2D
    material: J2SaturationPlasticity
    
    # Discretization info
    horizon: float
    spacing: float
    
    # Boundary node sets (from gmsh Physical Groups)
    inner_wall_nodes: np.ndarray
    outer_wall_nodes: np.ndarray
    x_symmetry_nodes: np.ndarray
    y_symmetry_nodes: np.ndarray
    
    @property
    def n_nodes(self) -> int:
        return len(self.nodes)
    
    @property
    def mesh_name(self) -> str:
        return self.config.mesh_path.stem
    
    def validate_boundaries(self):
        """Validate that required boundary sets exist."""
        if len(self.inner_wall_nodes) == 0:
            raise ValueError("No nodes found on inner_wall boundary")
        if len(self.x_symmetry_nodes) == 0:
            raise ValueError("No nodes found on x_symmetry boundary")
        if len(self.y_symmetry_nodes) == 0:
            raise ValueError("No nodes found on y_symmetry boundary")


# ============================================================
# IMPORT FUNCTION
# ============================================================


def import_cylinder(config: CylinderConfig) -> CylinderModel:
    """Import mesh and build computational model.
    
    Args:
        config: Complete configuration
        
    Returns:
        Flat model structure with all components
    """
    # Read mesh
    geometry = read_msh(config.mesh_path, dimension=2)
    nodes = geometry.points  # Fixed: use 'points' not 'nodes'
    
    # Build nodal integration
    nodal_data = nodal_integration_from_mesh(geometry)
    spacing = mesh_characteristic_spacing(geometry)
    particle_weights = np.sqrt(nodal_data.volumes)
    
    # Build computational model
    model = build_model(
        geometry=geometry,
        nodal_weights=particle_weights,
        integration_data=nodal_data,
    )
    
    # Build RKPM approximation
    horizon = config.horizon_factor * spacing
    rkpm = RKPM2D(RKPMOptions(horizon=horizon))
    
    # Material (J2SaturationPlasticity configured for linear hardening)
    material = J2SaturationPlasticity(
        young_modulus=config.E,
        poisson_ratio=config.nu,
        initial_yield_stress=config.sigma_y0,
        linear_hardening=config.H,
        saturation_stress=config.sigma_y0,  # No saturation
        saturation_rate=0.0,                # Pure linear hardening
    )
    
    # Extract boundary node sets from gmsh Physical Groups
    inner_nodes = geometry.point_sets.get("inner_wall", np.array([], dtype=int))
    outer_nodes = geometry.point_sets.get("outer_wall", np.array([], dtype=int))
    x_sym_nodes = geometry.point_sets.get("x_symmetry", np.array([], dtype=int))
    y_sym_nodes = geometry.point_sets.get("y_symmetry", np.array([], dtype=int))
    
    # Create flat model
    cylinder_model = CylinderModel(
        config=config,
        geometry=geometry,
        nodes=nodes,
        cells=geometry.cells,
        model=model,
        integration=nodal_data,
        rkpm=rkpm,
        material=material,
        horizon=horizon,
        spacing=spacing,
        inner_wall_nodes=inner_nodes,
        outer_wall_nodes=outer_nodes,
        x_symmetry_nodes=x_sym_nodes,
        y_symmetry_nodes=y_sym_nodes,
    )
    
    # Validate boundaries
    cylinder_model.validate_boundaries()
    
    return cylinder_model


def print_model_info(model: CylinderModel):
    """Print model information for debugging."""
    print(f"\nModel Information:")
    print(f"  Nodes: {model.n_nodes}")
    print(f"  Horizon: {model.horizon:.4f} mm")
    print(f"  Spacing: {model.spacing:.4f} mm")
    print(f"\nBoundary Node Sets:")
    print(f"  inner_wall: {len(model.inner_wall_nodes)} nodes")
    print(f"  outer_wall: {len(model.outer_wall_nodes)} nodes")
    print(f"  x_symmetry: {len(model.x_symmetry_nodes)} nodes")
    print(f"  y_symmetry: {len(model.y_symmetry_nodes)} nodes")
