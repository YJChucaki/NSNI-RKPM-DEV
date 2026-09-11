"""Overlapping cell-domain F-bar projection for finite deformation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _readonly_integer(values) -> np.ndarray:
    result = np.asarray(values, dtype=int).copy()
    result.setflags(write=False)
    return result


def _readonly_float(values) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class FBarDomain:
    """One target cell and its reference-volume-weighted source-cell star."""

    target_point_id: int
    source_point_ids: np.ndarray
    weights: np.ndarray
    reference_volume: float
    material_region_id: int

    def __post_init__(self) -> None:
        target = int(self.target_point_id)
        sources = _readonly_integer(self.source_point_ids)
        weights = _readonly_float(self.weights)
        if sources.ndim != 1 or sources.size < 2:
            raise ValueError("an F-bar dilatational domain needs at least two cells")
        if np.unique(sources).size != sources.size:
            raise ValueError("an F-bar dilatational domain contains duplicate cells")
        if target not in sources:
            raise ValueError("an F-bar dilatational domain must contain its target cell")
        if weights.shape != sources.shape:
            raise ValueError("F-bar domain weights must match its source cells")
        if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("F-bar domain weights must be finite and non-negative")
        if not np.isclose(np.sum(weights), 1.0, rtol=0.0, atol=2.0e-14):
            raise ValueError("F-bar domain weights must sum to one")
        if not np.isfinite(self.reference_volume) or self.reference_volume <= 0.0:
            raise ValueError("F-bar dilatational-domain volume must be positive")
        object.__setattr__(self, "target_point_id", target)
        object.__setattr__(self, "source_point_ids", sources)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "reference_volume", float(self.reference_volume))
        object.__setattr__(self, "material_region_id", int(self.material_region_id))


@dataclass(frozen=True)
class FBarDomainSet:
    """Fixed overlapping dilatational domains, one per integration point."""

    domains: tuple[FBarDomain, ...]
    ring_depth: int = 1

    def __post_init__(self) -> None:
        domains = tuple(self.domains)
        if len(domains) < 2:
            raise ValueError("F-bar requires at least two integration points")
        targets = np.asarray([domain.target_point_id for domain in domains])
        if not np.array_equal(targets, np.arange(len(domains))):
            raise ValueError(
                "F-bar domains must contain one ordered target per integration point")
        for domain in domains:
            if (np.min(domain.source_point_ids) < 0
                    or np.max(domain.source_point_ids) >= len(domains)):
                raise ValueError("F-bar domain source-cell id is out of range")
        if int(self.ring_depth) < 1:
            raise ValueError("formal F-bar calculations require ring_depth >= 1")
        object.__setattr__(self, "domains", domains)
        object.__setattr__(self, "ring_depth", int(self.ring_depth))

    @property
    def number_of_domains(self) -> int:
        return len(self.domains)

    @property
    def domain_sizes(self) -> np.ndarray:
        return np.asarray(
            [domain.source_point_ids.size for domain in self.domains], dtype=int)

    @property
    def domain_volumes(self) -> np.ndarray:
        return np.asarray(
            [domain.reference_volume for domain in self.domains], dtype=float)

    @property
    def maximum_partition_error(self) -> float:
        return float(max(
            abs(float(np.sum(domain.weights))-1.0) for domain in self.domains))

    def project(self, samples) -> np.ndarray:
        """Apply the fixed reference-volume projection ``Jbar_I=P_IC J_C``."""
        values = np.asarray(samples, dtype=float)
        if values.shape != (self.number_of_domains,):
            raise ValueError("F-bar samples have an invalid shape")
        result = np.empty_like(values)
        for domain in self.domains:
            result[domain.target_point_id] = np.dot(
                domain.weights, values[domain.source_point_ids])
        return result

    def effective_source_values(
            self, target_values, target_volumes, source_volumes,
            ) -> np.ndarray:
        """Scatter target values to source cells as the force-equivalent field."""
        values = np.asarray(target_values, dtype=float)
        target_weights = np.asarray(target_volumes, dtype=float)
        source_weights = np.asarray(source_volumes, dtype=float)
        shape = (self.number_of_domains,)
        if values.shape != shape or target_weights.shape != shape:
            raise ValueError("target values and volumes have an invalid shape")
        if source_weights.shape != shape or np.any(source_weights <= 0.0):
            raise ValueError("source volumes must be positive and match the domains")
        alpha = np.zeros(self.number_of_domains)
        for domain in self.domains:
            target = domain.target_point_id
            alpha[domain.source_point_ids] += (
                target_weights[target]*values[target]*domain.weights)
        return alpha/source_weights


@dataclass(frozen=True)
class FBarProjectionState:
    """Raw, target-projected and force-equivalent F-bar diagnostics."""

    raw_jacobian: np.ndarray
    projected_jacobian: np.ndarray
    raw_pressure: np.ndarray
    projected_pressure: np.ndarray
    effective_pressure: np.ndarray
    raw_deformation_gradient: np.ndarray
    projected_deformation_gradient: np.ndarray
    domain_size: np.ndarray
    domain_volume: np.ndarray

    @property
    def determinant_reconstruction_error(self) -> float:
        determinant = np.linalg.det(self.projected_deformation_gradient)
        return float(np.max(np.abs(determinant-self.projected_jacobian)))


def reconstruct_fbar_deformation_gradients(
        deformation_gradients, raw_jacobian, projected_jacobian,
        spatial_dimension: int,
        ) -> np.ndarray:
    """Return ``Fbar=(Jbar/J)^(1/ndim) F`` on the active spatial block."""
    F = np.asarray(deformation_gradients, dtype=float)
    raw = np.asarray(raw_jacobian, dtype=float)
    projected = np.asarray(projected_jacobian, dtype=float)
    if F.ndim != 3 or F.shape[1:] != (3, 3):
        raise ValueError("deformation gradients must have shape (n, 3, 3)")
    if raw.shape != (F.shape[0],) or projected.shape != raw.shape:
        raise ValueError("raw and projected Jacobians must match deformation gradients")
    if spatial_dimension not in (2, 3):
        raise ValueError("spatial_dimension must be 2 or 3")
    if np.any(raw <= 0.0) or np.any(projected <= 0.0):
        raise ValueError("F-bar reconstruction requires positive Jacobians")
    result = F.copy()
    scale = (projected/raw)**(1.0/spatial_dimension)
    result[:, :spatial_dimension, :spatial_dimension] *= scale[:, None, None]
    return result


def _structured_face_adjacency(indices: np.ndarray) -> tuple[np.ndarray, ...]:
    lookup = {tuple(index): point for point, index in enumerate(indices)}
    adjacency = []
    for index in indices:
        neighbours = []
        for axis in range(indices.shape[1]):
            for offset in (-1, 1):
                candidate = index.copy()
                candidate[axis] += offset
                neighbour = lookup.get(tuple(candidate))
                if neighbour is not None:
                    neighbours.append(neighbour)
        adjacency.append(np.asarray(sorted(set(neighbours)), dtype=int))
    return tuple(adjacency)


def build_structured_fbar_domains(
        grid_indices, reference_volumes, material_region_ids=None,
        ring_depth: int = 1,
        ) -> FBarDomainSet:
    """Build overlapping cell-centred topological-ring F-bar domains.

    The graph connects structured nodal cells sharing an edge in 2-D or a
    face in 3-D.  Each target domain contains itself and all cells reached in
    ``ring_depth`` graph expansions, filtered to the target material region.
    These domains control only ``J -> Jbar``; they are distinct from RKPM
    support domains, which continue to define shape functions and gradients.
    """
    indices = np.asarray(grid_indices, dtype=int)
    volumes = np.asarray(reference_volumes, dtype=float)
    if indices.ndim != 2 or indices.shape[1] not in (2, 3):
        raise ValueError("F-bar grid indices must have shape (n, 2) or (n, 3)")
    count = indices.shape[0]
    if count < 2:
        raise ValueError("F-bar requires at least two integration points")
    if (volumes.shape != (count,)
            or np.any(~np.isfinite(volumes)) or np.any(volumes <= 0.0)):
        raise ValueError("F-bar reference volumes must be positive and finite")
    if np.unique(indices, axis=0).shape[0] != count:
        raise ValueError("F-bar structured indices must be unique")
    ring_depth = int(ring_depth)
    if ring_depth < 1:
        raise ValueError("formal F-bar calculations require ring_depth >= 1")
    if material_region_ids is None:
        regions = np.zeros(count, dtype=int)
    else:
        regions = np.asarray(material_region_ids, dtype=int)
        if regions.shape != (count,):
            raise ValueError("material_region_ids must contain one id per point")

    adjacency = _structured_face_adjacency(indices)
    domains = []
    for target in range(count):
        visited = {target}
        frontier = {target}
        for _ in range(ring_depth):
            frontier = {
                int(neighbour)
                for point in frontier
                for neighbour in adjacency[point]
                if regions[neighbour] == regions[target]
                and int(neighbour) not in visited
            }
            visited.update(frontier)
        if len(visited) == 1:
            frontier = {
                int(neighbour) for neighbour in adjacency[target]
                if regions[neighbour] == regions[target]
            }
            visited.update(frontier)
        if len(visited) == 1:
            raise ValueError(
                f"material region {int(regions[target])} has an isolated "
                f"integration point {target}; a dilatational domain cannot form")
        sources = np.asarray(sorted(visited), dtype=int)
        domain_volume = float(np.sum(volumes[sources]))
        weights = volumes[sources]/domain_volume
        domains.append(FBarDomain(
            target_point_id=target,
            source_point_ids=sources,
            weights=weights,
            reference_volume=domain_volume,
            material_region_id=int(regions[target]),
        ))
    return FBarDomainSet(tuple(domains), ring_depth=ring_depth)


__all__ = [
    "FBarDomain",
    "FBarDomainSet",
    "FBarProjectionState",
    "build_structured_fbar_domains",
    "reconstruct_fbar_deformation_gradients",
]
