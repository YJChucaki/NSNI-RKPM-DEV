"""Shared two-dimensional geometry routines retained from legacy solvers.

The functions deliberately preserve the historical grid numbering, random
perturbation seed and padded-neighbour table layout while moving geometry and
bond-state construction out of :mod:`approximation.legacy_2d`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import Voronoi, cKDTree


@dataclass(frozen=True)
class StructuredGrid2D:
    """Coordinates and refined spacing of a legacy structured point grid."""

    grid: np.ndarray
    nodes: np.ndarray
    dx: float
    dy: float


@dataclass(frozen=True)
class LegacyBondState2D:
    """Legacy padded-neighbour geometric state for PD and RKPM methods."""

    ref_pos_state: np.ndarray
    ref_pos_state_dx: np.ndarray
    ref_pos_state_dy: np.ndarray
    ref_mag_state: np.ndarray
    ref_mag_state_inv: np.ndarray
    neighbor_vol: np.ndarray


def create_structured_grid_2d(
        *, bounds: tuple[float, float, float, float],
        base_spacing: tuple[float, float], refinement: int,
        fictitious_layers: tuple[int, int, int, int], perturbation_scale: float,
        ) -> StructuredGrid2D:
    """Create the historical perturbed and uniformly refined 2-D grid."""
    lx_negative, lx_positive, ly_negative, ly_positive = bounds
    dx, dy = base_spacing
    left, right, bottom, top = fictitious_layers
    threshold = (dx+dy)*1.0e-6
    grid = np.mgrid[
        -lx_negative-left*dx:lx_positive+right*dx+threshold:dx,
        -ly_negative-bottom*dy:ly_positive+top*dy+threshold:dy]

    perturbation_x = perturbation_scale*dx
    perturbation_y = perturbation_scale*dy
    np.random.seed(0)
    grid[0, left+1:-right-1, bottom+1:-top-1] += perturbation_x*(
        np.random.rand(grid.shape[1]-left-right-2,
                       grid.shape[2]-bottom-top-2)-0.5)
    np.random.seed(0)
    grid[1, left+1:-right-1, bottom+1:-top-1] += perturbation_y*(
        np.random.rand(grid.shape[1]-left-right-2,
                       grid.shape[2]-bottom-top-2)-0.5)

    for _ in range(refinement):
        midpoint_x = (grid[:, :-1, :]+grid[:, 1:, :])/2.0
        midpoint_y = (grid[:, :, :-1]+grid[:, :, 1:])/2.0
        midpoint_xy = (grid[:, :-1, :-1]+grid[:, 1:, 1:])/2.0
        refined = np.zeros((2, grid.shape[1]*2-1, grid.shape[2]*2-1))
        refined[:, ::2, ::2] = grid
        refined[:, 1::2, ::2] = midpoint_x
        refined[:, ::2, 1::2] = midpoint_y
        refined[:, 1::2, 1::2] = midpoint_xy
        grid = refined[:, left:-right, bottom:-top]
        if left == 0:
            grid = refined

    refined_dx = dx/2**refinement
    refined_dy = dy/2**refinement
    nodes = np.column_stack((grid[0].ravel(), grid[1].ravel())).astype(float)
    return StructuredGrid2D(grid, nodes, refined_dx, refined_dy)


def _polygon_area(vertices: np.ndarray) -> float:
    x, y = vertices[:, 0], vertices[:, 1]
    return 0.5*np.abs(np.dot(x, np.roll(y, 1))-np.dot(y, np.roll(x, 1)))


def update_legacy_voronoi_volumes(
        volumes: np.ndarray, *, nodes: np.ndarray, grid: np.ndarray,
        bounds: tuple[float, float, float, float], spacing: tuple[float, float],
        fictitious_layers: tuple[int, int, int, int], half_boundary: bool = False,
        ) -> None:
    """Update volumes in place with the legacy Voronoi construction."""
    lx_negative, lx_positive, ly_negative, ly_positive = bounds
    dx, dy = spacing
    left, right, bottom, top = fictitious_layers
    threshold = (dx+dy)*1.0e-6
    temporary_grid = np.mgrid[
        -lx_negative-dx:lx_positive+dx+threshold:dx,
        -ly_negative-dy:ly_positive+dy+threshold:dy]
    temporary_grid[:, 2:-2, 2:-2] = grid[:, left+1:-right-1, bottom+1:-top-1]
    temporary_nodes = np.column_stack((temporary_grid[0].ravel(),
                                       temporary_grid[1].ravel())).astype(float)
    voronoi = Voronoi(temporary_nodes)
    temporary_volumes = np.zeros_like(temporary_nodes[:, 0])
    for index, region in enumerate(voronoi.regions[1:]):
        if -1 in region:
            continue
        vertices = voronoi.vertices[region]
        if half_boundary:
            vertices = vertices.copy()
            vertices[:, 0] = np.clip(vertices[:, 0], -lx_negative, lx_positive)
            vertices[:, 1] = np.clip(vertices[:, 1], -ly_negative, ly_positive)
        node_index = np.where(voronoi.point_region == index+1)[0][0]
        temporary_volumes[node_index] = _polygon_area(vertices)

    selected = temporary_volumes > 0.0
    coordinate_to_index = {
        (round(node[0], 12), round(node[1], 12)): index
        for index, node in enumerate(nodes)}
    indices = np.array([
        coordinate_to_index[(round(node[0], 12), round(node[1], 12))]
        for node in temporary_nodes[selected]], dtype=int)
    volumes[indices] = temporary_volumes[selected]


def legacy_family_table(
        nodes: np.ndarray, horizon: float, max_neighbors: int
        ) -> tuple[np.ndarray, np.ndarray]:
    """Return padded neighbour indices and their original ``-1`` mask table."""
    tree = cKDTree(nodes)
    _, families = tree.query(nodes, k=max_neighbors, eps=0.0, p=2,
                             distance_upper_bound=horizon)
    families = np.delete(np.where(families == tree.n, -1, families), 0, 1)
    maximum = np.max((families != -1).sum(axis=1))
    compact = families[:, :maximum+1]
    original = compact.copy()
    for index in range(nodes.shape[0]):
        compact[index][compact[index] == -1] = index
    return compact.T, original.T


def build_legacy_bond_state(
        reference_positions: np.ndarray, families: np.ndarray,
        family_mask: np.ndarray, volumes: np.ndarray,
        ) -> LegacyBondState2D:
    """Build the historical 2-D bond arrays from padded neighbour tables."""
    positions = np.asarray(reference_positions, dtype=float)
    neighbour_table = np.asarray(families, dtype=int)
    original_table = np.asarray(family_mask, dtype=int)
    volume_array = np.asarray(volumes, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("reference_positions must have shape (count, 2)")
    if neighbour_table.ndim != 2 or neighbour_table.shape != original_table.shape:
        raise ValueError("families and family_mask must have the same two-dimensional shape")
    if neighbour_table.shape[1] != positions.shape[0]:
        raise ValueError("family tables must have one column per reference position")
    if volume_array.shape != (positions.shape[0],):
        raise ValueError("volumes must have one entry per reference position")

    ref_pos_state = positions[neighbour_table]-positions
    active_bonds = original_table != -1
    ref_pos_state_dx = np.zeros_like(ref_pos_state)
    ref_pos_state_dy = np.zeros_like(ref_pos_state)
    ref_pos_state_dx[:, :, 0][active_bonds] = -1.0
    ref_pos_state_dy[:, :, 1][active_bonds] = -1.0
    ref_mag_state = np.linalg.norm(ref_pos_state, axis=2)
    ref_mag_state_inv = np.zeros_like(ref_mag_state)
    nonzero = ref_mag_state > 1.0e-20
    ref_mag_state_inv[nonzero] = 1.0/ref_mag_state[nonzero]
    return LegacyBondState2D(
        ref_pos_state=ref_pos_state,
        ref_pos_state_dx=ref_pos_state_dx,
        ref_pos_state_dy=ref_pos_state_dy,
        ref_mag_state=ref_mag_state,
        ref_mag_state_inv=ref_mag_state_inv,
        neighbor_vol=volume_array[neighbour_table],
    )
