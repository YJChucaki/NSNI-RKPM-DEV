"""Legacy 2-D discretization assembly built from preprocessing primitives.

This module is the boundary between the historical object-oriented solver API
and the data-oriented preprocessing package. New formulations should build a
``LegacyDiscretization2D`` once and consume its fields, rather than invoking
grid, volume, neighbour, and bond-state steps on a solver in sequence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .boundaries import EssentialDofData, build_essential_dof_data
from .legacy_2d_geometry import (
    LegacyBondState2D,
    StructuredGrid2D,
    build_legacy_bond_state,
    create_structured_grid_2d,
    legacy_family_table,
    update_legacy_voronoi_volumes,
)


@dataclass(frozen=True)
class LegacyDiscretization2D:
    """All geometric data required by the historical 2-D PD/RKPM solvers."""

    geometry: StructuredGrid2D
    volumes: np.ndarray
    families: np.ndarray
    family_mask: np.ndarray
    bond_state: LegacyBondState2D

    @property
    def nodes(self) -> np.ndarray:
        return self.geometry.nodes

    @property
    def number_of_nodes(self) -> int:
        return int(self.geometry.nodes.shape[0])


@dataclass(frozen=True)
class LegacyPreprocessedProblem2D:
    """Geometry and essential-DOF data produced before 2-D assembly."""

    discretization: LegacyDiscretization2D
    essential_dofs: EssentialDofData


def build_legacy_discretization_2d(
        *, bounds: tuple[float, float, float, float],
        base_spacing: tuple[float, float], refinement: int,
        fictitious_layers: tuple[int, int, int, int],
        perturbation_scale: float, horizon: float, max_neighbors: int,
        half_boundary_volumes: bool = False,
        ) -> LegacyDiscretization2D:
    """Build the complete legacy 2-D geometric discretization.

    Historical numbering, Voronoi convention, and padded-family layout are
    retained. The result is solver-neutral, so a formulation can consume it
    without a dependency on ``QSsolver2D``.
    """
    geometry = create_structured_grid_2d(
        bounds=bounds,
        base_spacing=base_spacing,
        refinement=refinement,
        fictitious_layers=fictitious_layers,
        perturbation_scale=perturbation_scale,
    )
    volumes = np.full(geometry.nodes.shape[0], geometry.dx*geometry.dy)
    update_legacy_voronoi_volumes(
        volumes,
        nodes=geometry.nodes,
        grid=geometry.grid,
        bounds=bounds,
        spacing=(geometry.dx, geometry.dy),
        fictitious_layers=fictitious_layers,
        half_boundary=half_boundary_volumes,
    )
    families, family_mask = legacy_family_table(
        geometry.nodes, horizon, max_neighbors)
    bond_state = build_legacy_bond_state(
        geometry.nodes, families, family_mask, volumes)
    return LegacyDiscretization2D(
        geometry=geometry,
        volumes=volumes,
        families=families,
        family_mask=family_mask,
        bond_state=bond_state,
    )


def apply_legacy_discretization_2d(problem, discretization: LegacyDiscretization2D) -> None:
    """Attach a discretization to a legacy mutable solver instance.

    This is the object-mutation adapter: old PD implementations retain their
    historic attributes while new code can work with the structured result.
    """
    geometry = discretization.geometry
    bond_state = discretization.bond_state
    problem.grid = geometry.grid
    problem.nodes = geometry.nodes
    problem.dx, problem.dy = geometry.dx, geometry.dy
    problem.num_nodes = discretization.number_of_nodes
    problem.ref_pos = geometry.nodes
    problem.vol = discretization.volumes.copy()
    problem.disp = np.zeros_like(geometry.nodes)
    problem.families = discretization.families
    problem.familiesdx = discretization.family_mask
    problem.num_neighbors = discretization.families.shape[0]
    problem.ref_pos_state = bond_state.ref_pos_state
    problem.ref_pos_state_dx = bond_state.ref_pos_state_dx
    problem.ref_pos_state_dy = bond_state.ref_pos_state_dy
    problem.ref_mag_state = bond_state.ref_mag_state
    problem.ref_mag_state_inv = bond_state.ref_mag_state_inv
    problem.neighbor_vol = bond_state.neighbor_vol


def prepare_legacy_problem_2d(problem, *, half_boundary_volumes: bool = False) -> LegacyPreprocessedProblem2D:
    """Preprocess a historical solver from its public configuration fields.

    New solver setup methods should call this single preprocessing entry point.
    It is kept separate from verification, assembly, and solution so those
    stages remain owned by their respective ``src`` packages.
    """
    bounds = (problem.LxN, problem.LxP, problem.LyN, problem.LyP)
    layers = (
        problem.num_fictitious_layers_in_x_negative,
        problem.num_fictitious_layers_in_x_positive,
        problem.num_fictitious_layers_in_y_negative,
        problem.num_fictitious_layers_in_y_positive,
    )
    discretization = build_legacy_discretization_2d(
        bounds=bounds,
        base_spacing=(problem.dx_base, problem.dy_base),
        refinement=problem.num_refinement,
        fictitious_layers=layers,
        perturbation_scale=problem.grid_perturbation_scale,
        horizon=problem.horizon,
        max_neighbors=problem.max_possible_neighbors,
        half_boundary_volumes=half_boundary_volumes,
    )
    essential_dofs = build_essential_dof_data(
        discretization.nodes, problem.nDim, problem.list_of_vertices_for_bc,
        problem.list_of_coordinates_for_bc)
    apply_legacy_discretization_2d(problem, discretization)
    problem.essential_bc_flag = essential_dofs.essential_bc_flag
    problem.dof_node_flag = essential_dofs.dof_node_flag
    problem.nondof_ind = essential_dofs.nondof_ind
    problem.dof_ind = essential_dofs.dof_ind
    problem.num_dof = essential_dofs.dof_ind.shape[0]
    problem.dof_node_ind = essential_dofs.dof_node_ind
    return LegacyPreprocessedProblem2D(discretization, essential_dofs)
