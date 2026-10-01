"""Dependency-free reader for ASCII Gmsh ``.msh`` files."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import re

import numpy as np

from ..mesh import CellBlock, MeshData


_ELEMENT_TYPES = {
    1: ("line", 2, 1, 2),
    2: ("triangle", 3, 2, 3),
    3: ("quad", 4, 2, 4),
    4: ("tetra", 4, 3, 4),
    5: ("hexahedron", 8, 3, 8),
    6: ("wedge", 6, 3, 6),
    7: ("pyramid", 5, 3, 5),
    8: ("line3", 3, 1, 2),
    9: ("triangle6", 6, 2, 3),
    10: ("quad9", 9, 2, 4),
    11: ("tetra10", 10, 3, 4),
    12: ("hexahedron27", 27, 3, 8),
    15: ("vertex", 1, 0, 1),
    16: ("quad8", 8, 2, 4),
    17: ("hexahedron20", 20, 3, 8),
    18: ("wedge15", 15, 3, 6),
    19: ("pyramid13", 13, 3, 5),
}


def _sections(text: str) -> dict[str, list[str]]:
    lines = text.splitlines()
    result: dict[str, list[str]] = {}
    index = 0
    while index < len(lines):
        marker = lines[index].strip()
        if not marker.startswith("$") or marker.startswith("$End"):
            index += 1
            continue
        name = marker[1:]
        end = "$End"+name
        stop = index+1
        while stop < len(lines) and lines[stop].strip() != end:
            stop += 1
        if stop == len(lines):
            raise ValueError(f"unterminated Gmsh section ${name}")
        result[name] = lines[index+1:stop]
        index = stop+1
    return result


def _physical_names(lines: list[str]) -> dict[tuple[int, int], str]:
    if not lines:
        return {}
    expected = int(lines[0])
    names: dict[tuple[int, int], str] = {}
    pattern = re.compile(r'^\s*(\d+)\s+(\d+)\s+"(.*)"\s*$')
    for line in lines[1:]:
        match = pattern.match(line)
        if match is None:
            raise ValueError(f"invalid Gmsh physical-name record: {line!r}")
        dimension, tag = int(match.group(1)), int(match.group(2))
        names[(dimension, tag)] = match.group(3)
    if len(names) != expected:
        raise ValueError("Gmsh physical-name count does not match its header")
    return names


def _entity_physical_tags(lines: list[str]) -> dict[tuple[int, int], tuple[int, ...]]:
    if not lines:
        return {}
    counts = [int(value) for value in lines[0].split()]
    if len(counts) != 4:
        raise ValueError("invalid Gmsh Entities header")
    entities: dict[tuple[int, int], tuple[int, ...]] = {}
    cursor = 1
    for dimension, count in enumerate(counts):
        for _ in range(count):
            values = lines[cursor].split()
            cursor += 1
            physical_count_index = 4 if dimension == 0 else 7
            if len(values) <= physical_count_index:
                raise ValueError("invalid Gmsh entity record")
            tag = int(values[0])
            physical_count = int(values[physical_count_index])
            start = physical_count_index+1
            entities[(dimension, tag)] = tuple(
                int(value) for value in values[start:start+physical_count])
    return entities


def _nodes_v4(lines: list[str]) -> dict[int, np.ndarray]:
    tokens = iter(" ".join(lines).split())
    block_count = int(next(tokens))
    node_count = int(next(tokens))
    next(tokens)
    next(tokens)
    nodes: dict[int, np.ndarray] = {}
    for _ in range(block_count):
        entity_dimension = int(next(tokens))
        next(tokens)
        parametric = int(next(tokens))
        count = int(next(tokens))
        tags = [int(next(tokens)) for _ in range(count)]
        coordinate_width = 3+(entity_dimension if parametric else 0)
        for tag in tags:
            values = [float(next(tokens)) for _ in range(coordinate_width)]
            nodes[tag] = np.asarray(values[:3], dtype=float)
    if len(nodes) != node_count:
        raise ValueError("Gmsh node count does not match its header")
    return nodes


def _nodes_v2(lines: list[str]) -> dict[int, np.ndarray]:
    expected = int(lines[0])
    nodes = {
        int(values[0]): np.asarray(values[1:4], dtype=float)
        for values in (line.split() for line in lines[1:])
    }
    if len(nodes) != expected:
        raise ValueError("Gmsh node count does not match its header")
    return nodes


def _elements_v4(
        lines: list[str],
        entity_tags: dict[tuple[int, int], tuple[int, ...]],
        ) -> list[tuple[int, tuple[int, ...], tuple[int, ...]]]:
    tokens = iter(" ".join(lines).split())
    block_count = int(next(tokens))
    element_count = int(next(tokens))
    next(tokens)
    next(tokens)
    elements = []
    for _ in range(block_count):
        entity_dimension = int(next(tokens))
        entity_tag = int(next(tokens))
        element_type = int(next(tokens))
        count = int(next(tokens))
        if element_type not in _ELEMENT_TYPES:
            raise ValueError(f"unsupported Gmsh element type {element_type}")
        node_count = _ELEMENT_TYPES[element_type][1]
        physical_tags = entity_tags.get((entity_dimension, entity_tag), ())
        for _ in range(count):
            next(tokens)
            connectivity = tuple(int(next(tokens)) for _ in range(node_count))
            elements.append((element_type, connectivity, physical_tags))
    if len(elements) != element_count:
        raise ValueError("Gmsh element count does not match its header")
    return elements


def _elements_v2(lines: list[str]) -> list[tuple[int, tuple[int, ...], tuple[int, ...]]]:
    expected = int(lines[0])
    elements = []
    for line in lines[1:]:
        values = [int(value) for value in line.split()]
        element_type = values[1]
        if element_type not in _ELEMENT_TYPES:
            raise ValueError(f"unsupported Gmsh element type {element_type}")
        tag_count = values[2]
        tags = values[3:3+tag_count]
        connectivity = tuple(values[3+tag_count:])
        expected_nodes = _ELEMENT_TYPES[element_type][1]
        if len(connectivity) != expected_nodes:
            raise ValueError("invalid Gmsh element connectivity")
        physical_tags = () if not tags or tags[0] == 0 else (tags[0],)
        elements.append((element_type, connectivity, physical_tags))
    if len(elements) != expected:
        raise ValueError("Gmsh element count does not match its header")
    return elements


def _boundary_nodes(cell_rows: dict[int, list[list[int]]]) -> np.ndarray:
    dimensions = [
        _ELEMENT_TYPES[element_type][2]
        for element_type, rows in cell_rows.items() if rows]
    if not dimensions or max(dimensions) != 2:
        return np.zeros(0, dtype=int)
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for element_type, rows in cell_rows.items():
        _, _, dimension, corner_count = _ELEMENT_TYPES[element_type]
        if dimension != 2:
            continue
        for row in rows:
            corners = row[:corner_count]
            for index, first in enumerate(corners):
                second = corners[(index+1) % corner_count]
                edge_counts[tuple(sorted((first, second)))] += 1
    edges = [edge for edge, count in edge_counts.items() if count == 1]
    return (np.unique(np.asarray(edges, dtype=int)) if edges
            else np.zeros(0, dtype=int))


def _coordinate_dimension(points: np.ndarray) -> int:
    scale = max(float(np.max(np.abs(points))), 1.0)
    tolerance = 1.0e-13*scale
    if np.any(np.abs(points[:, 2]) > tolerance):
        return 3
    if np.any(np.abs(points[:, 1]) > tolerance):
        return 2
    return 1


def read_msh(path: str | Path, *, dimension: int | None = None) -> MeshData:
    """Read an ASCII Gmsh 2.2 or 4.x file into :class:`MeshData`.

    Node tags are remapped to contiguous zero-based indices. Physical groups
    are exposed as point sets, and a topological ``"boundary"`` point set is
    inferred from exterior edges of two-dimensional cells.
    """
    source_path = Path(path)
    sections = _sections(source_path.read_text(encoding="utf-8"))
    if "MeshFormat" not in sections or "Nodes" not in sections:
        raise ValueError("file is missing required Gmsh sections")
    format_values = sections["MeshFormat"][0].split()
    version = float(format_values[0])
    if int(format_values[1]) != 0:
        raise ValueError("binary Gmsh files are not supported; use ASCII format")
    if version < 2.0 or version >= 5.0:
        raise ValueError(f"unsupported Gmsh version {version:g}")

    names = _physical_names(sections.get("PhysicalNames", []))
    entity_tags = _entity_physical_tags(sections.get("Entities", []))
    nodes = (_nodes_v4(sections["Nodes"]) if version >= 4.0
             else _nodes_v2(sections["Nodes"]))
    elements = (_elements_v4(sections.get("Elements", ["0 0 0 0"]), entity_tags)
                if version >= 4.0 else
                _elements_v2(sections.get("Elements", ["0"])))

    ordered_tags = sorted(nodes)
    tag_to_index = {tag: index for index, tag in enumerate(ordered_tags)}
    points = np.asarray([nodes[tag] for tag in ordered_tags], dtype=float)
    if dimension is None:
        dimension = _coordinate_dimension(points)
    if dimension not in (1, 2, 3):
        raise ValueError("dimension must be one, two or three")
    points = points[:, :dimension]

    rows_by_type: dict[int, list[list[int]]] = defaultdict(list)
    physical_points: dict[str, set[int]] = defaultdict(set)
    physical_cells: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for element_type, connectivity_tags, physical_tags in elements:
        try:
            connectivity = [tag_to_index[tag] for tag in connectivity_tags]
        except KeyError as error:
            raise ValueError("element references an undefined Gmsh node") from error
        local_cell_index = len(rows_by_type[element_type])
        rows_by_type[element_type].append(connectivity)
        entity_dimension = _ELEMENT_TYPES[element_type][2]
        for physical_tag in physical_tags:
            name = names.get(
                (entity_dimension, physical_tag),
                f"physical_{entity_dimension}_{physical_tag}")
            physical_points[name].update(connectivity)
            physical_cells[name].append((element_type, local_cell_index))

    offsets = {}
    cells_list = []
    offset = 0
    for element_type, rows in rows_by_type.items():
        offsets[element_type] = offset
        cells_list.append(CellBlock(
            _ELEMENT_TYPES[element_type][0], np.asarray(rows, dtype=int)))
        offset += len(rows)
    cells = tuple(cells_list)
    boundary = _boundary_nodes(rows_by_type)
    point_sets = {
        name: np.asarray(sorted(indices), dtype=int)
        for name, indices in physical_points.items()}
    if boundary.size:
        if "boundary" in point_sets:
            point_sets["boundary"] = np.union1d(point_sets["boundary"], boundary)
        else:
            point_sets["boundary"] = boundary
    cell_sets = {
        name: np.asarray(
            [offsets[element_type]+local_index
             for element_type, local_index in entries],
            dtype=int,
        )
        for name, entries in physical_cells.items()
    }
    return MeshData(
        points=points,
        cells=cells,
        point_sets=point_sets,
        cell_sets=cell_sets,
    )


__all__ = ["read_msh"]
