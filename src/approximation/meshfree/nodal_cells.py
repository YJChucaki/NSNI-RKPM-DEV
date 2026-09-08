"""Voronoi integration cells and RKPM particle measures."""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, Voronoi


def clip_polygon_to_box(
        polygon: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> np.ndarray:
    """Clip a convex polygon against an axis-aligned box."""
    def clip(points, inside, intersection):
        if len(points) == 0:
            return points
        result = []
        previous = points[-1]
        previous_inside = inside(previous)
        for current in points:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    result.append(intersection(previous, current))
                result.append(current)
            elif previous_inside:
                result.append(intersection(previous, current))
            previous, previous_inside = current, current_inside
        return result

    points = [np.asarray(point, dtype=float) for point in polygon]
    tiny = 1.0e-15
    points = clip(points, lambda point: point[0] >= xmin,
                  lambda first, second: first+(second-first)*(
                      (xmin-first[0])/(second[0]-first[0]+tiny)))
    points = clip(points, lambda point: point[0] <= xmax,
                  lambda first, second: first+(second-first)*(
                      (xmax-first[0])/(second[0]-first[0]+tiny)))
    points = clip(points, lambda point: point[1] >= ymin,
                  lambda first, second: first+(second-first)*(
                      (ymin-first[1])/(second[1]-first[1]+tiny)))
    points = clip(points, lambda point: point[1] <= ymax,
                  lambda first, second: first+(second-first)*(
                      (ymax-first[1])/(second[1]-first[1]+tiny)))
    return np.asarray(points)


def polygon_moments(
        polygon: np.ndarray, center: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return area and normalized first/second moments about ``center``."""
    if polygon.shape[0] < 3:
        return 0.0, np.zeros(2), np.zeros((2, 2))
    x, y = polygon[:, 0], polygon[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x*yn-xn*y
    area = 0.5*np.sum(cross)
    if abs(area) < 1.0e-20:
        return 0.0, np.zeros(2), np.zeros((2, 2))
    if area < 0.0:
        cross, area = -cross, -area
    mean_x = np.sum((x+xn)*cross)/(6.0*area)
    mean_y = np.sum((y+yn)*cross)/(6.0*area)
    mean_xx = np.sum((x*x+x*xn+xn*xn)*cross)/(12.0*area)
    mean_yy = np.sum((y*y+y*yn+yn*yn)*cross)/(12.0*area)
    mean_xy = np.sum((2*x*y+x*yn+xn*y+2*xn*yn)*cross)/(24.0*area)
    first = np.array([mean_x-center[0], mean_y-center[1]])
    second = np.empty((2, 2))
    second[0, 0] = mean_xx-2.0*center[0]*mean_x+center[0]**2
    second[1, 1] = mean_yy-2.0*center[1]*mean_y+center[1]**2
    second[0, 1] = mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1]
    second[1, 0] = second[0, 1]
    return area, first, second


def clipped_voronoi_cells(
        nodes: np.ndarray, bounds: tuple[float, float, float, float],
        spacing: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create physical clipped cells and their normalized moments."""
    xmin, xmax, ymin, ymax = bounds
    dx, dy = spacing
    tolerance = 1.0e-10*(dx+dy)
    flags = ((nodes[:, 0] >= xmin-tolerance) & (nodes[:, 0] <= xmax+tolerance)
             & (nodes[:, 1] >= ymin-tolerance) & (nodes[:, 1] <= ymax+tolerance))
    indices = np.flatnonzero(flags)
    volumes = np.zeros(nodes.shape[0])
    first_moments = np.zeros((nodes.shape[0], 2))
    second_moments = np.zeros((nodes.shape[0], 2, 2))
    voronoi = Voronoi(nodes)
    for node in indices:
        region = voronoi.regions[voronoi.point_region[node]]
        if region and -1 not in region:
            polygon = clip_polygon_to_box(voronoi.vertices[region], xmin, xmax, ymin, ymax)
        else:
            xa, xb = max(xmin, nodes[node, 0]-dx/2.0), min(xmax, nodes[node, 0]+dx/2.0)
            ya, yb = max(ymin, nodes[node, 1]-dy/2.0), min(ymax, nodes[node, 1]+dy/2.0)
            polygon = np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]])
        area, first, second = polygon_moments(polygon, nodes[node])
        if area <= 0.0:
            raise ValueError(f"invalid nodal integration cell at node {node}")
        volumes[node], first_moments[node], second_moments[node] = area, first, second
    return flags, indices, volumes, first_moments, second_moments


def mirrored_voronoi_particle_weights(
        nodes: np.ndarray,
        bounds: tuple[float, float, float, float]) -> np.ndarray:
    """Return full particle-cell areas without clipping at a box boundary.

    Reflected copies of the point cloud close the Voronoi regions belonging to
    particles on the physical boundary.  These areas are RKPM moment weights;
    they are intentionally distinct from physical-domain integration volumes.
    """
    points = np.asarray(nodes, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2
            or points.shape[0] < 3 or not np.all(np.isfinite(points))):
        raise ValueError("nodes must contain at least three finite 2-D points")
    xmin, xmax, ymin, ymax = map(float, bounds)
    if not (xmin < xmax and ymin < ymax):
        raise ValueError("bounds must have positive width and height")
    tolerance = 1.0e-12*max(xmax-xmin, ymax-ymin)
    if (np.any(points[:, 0] < xmin-tolerance)
            or np.any(points[:, 0] > xmax+tolerance)
            or np.any(points[:, 1] < ymin-tolerance)
            or np.any(points[:, 1] > ymax+tolerance)):
        raise ValueError("nodes must lie inside bounds")

    x_variants = (
        points[:, 0],
        2.0*xmin-points[:, 0],
        2.0*xmax-points[:, 0],
    )
    y_variants = (
        points[:, 1],
        2.0*ymin-points[:, 1],
        2.0*ymax-points[:, 1],
    )
    reflected = np.vstack([
        np.column_stack((x_values, y_values))
        for x_values in x_variants
        for y_values in y_variants
    ])
    unique_points, inverse = np.unique(
        reflected, axis=0, return_inverse=True)
    original_indices = inverse[:points.shape[0]]
    voronoi = Voronoi(unique_points)
    weights = np.zeros(points.shape[0])
    for node, reflected_node in enumerate(original_indices):
        region = voronoi.regions[voronoi.point_region[reflected_node]]
        if not region or -1 in region:
            raise ValueError(f"unbounded mirrored Voronoi cell at node {node}")
        area, _, _ = polygon_moments(
            voronoi.vertices[region], points[node])
        if not np.isfinite(area) or area <= 0.0:
            raise ValueError(f"invalid mirrored Voronoi cell at node {node}")
        weights[node] = area
    return weights


def mirrored_voronoi_particle_volumes_3d(
        nodes: np.ndarray,
        bounds: tuple[float, float, float, float, float, float]) -> np.ndarray:
    """Return full 3-D particle-cell volumes at a rectangular boundary.

    The point cloud is reflected across each of the six box faces so that the
    Voronoi regions of physical boundary particles are closed without clipping
    them to the physical domain.  The resulting volumes belong in the RKPM
    moment matrix; physical integration volumes remain separate.
    """
    points = np.asarray(nodes, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3
            or points.shape[0] < 4 or not np.all(np.isfinite(points))):
        raise ValueError("nodes must contain at least four finite 3-D points")
    xmin, xmax, ymin, ymax, zmin, zmax = map(float, bounds)
    lower = np.array([xmin, ymin, zmin])
    upper = np.array([xmax, ymax, zmax])
    widths = upper-lower
    if np.any(widths <= 0.0):
        raise ValueError("bounds must have positive width, height, and depth")
    tolerance = 1.0e-12*float(np.max(widths))
    if np.any(points < lower-tolerance) or np.any(points > upper+tolerance):
        raise ValueError("nodes must lie inside bounds")

    variants = [
        (points[:, axis],
         2.0*lower[axis]-points[:, axis],
         2.0*upper[axis]-points[:, axis])
        for axis in range(3)
    ]
    reflected = np.vstack([
        np.column_stack((x_values, y_values, z_values))
        for x_values in variants[0]
        for y_values in variants[1]
        for z_values in variants[2]
    ])
    unique_points, inverse = np.unique(
        reflected, axis=0, return_inverse=True)
    original_indices = inverse[:points.shape[0]]
    voronoi = Voronoi(unique_points)
    volumes = np.zeros(points.shape[0])
    for node, reflected_node in enumerate(original_indices):
        region = voronoi.regions[voronoi.point_region[reflected_node]]
        if not region or -1 in region:
            raise ValueError(f"unbounded mirrored Voronoi cell at node {node}")
        vertices = voronoi.vertices[region]
        volume = ConvexHull(vertices).volume
        if not np.isfinite(volume) or volume <= 0.0:
            raise ValueError(f"invalid mirrored Voronoi cell at node {node}")
        volumes[node] = volume
    return volumes
