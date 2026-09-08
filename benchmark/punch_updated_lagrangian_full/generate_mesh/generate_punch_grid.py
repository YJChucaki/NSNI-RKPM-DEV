"""Generate a Gmsh ``.msh`` input for the punch case.

The numerical solver reads the generated mesh through
``src.preprocessing.readers.read_msh`` and derives its centered nodal
integration cells from the Cartesian node coordinates.

The meshed domain is the box ``[-1, 1] x [-1, 1] x [-0.5, 0.5]``.  Every
in-plane edge carries ``EDGE_NODE_COUNT`` nodes (including both end points)
and the through-thickness direction carries ``(EDGE_NODE_COUNT+1)//2`` nodes;
the punch level is ``EDGE_NODE_COUNT - 1``, so the nodes reproduce the
``(level+1) x (level+1) x (level//2+1)`` cloud built by ``run_punch.py``.
Each Cartesian cell is split into six tetrahedra for ``MESH_TYPE = "tet4"`` or
kept as one hexahedron for ``MESH_TYPE = "hex8"``.  Generated ``.msh`` files
are written to the case ``msh/`` directory by default and follow the sin-cos
naming convention, e.g. ``punch_tet4_uniform_5.msh`` for the level-4 grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]

# Mesh configuration.  Edit these values before running this script when a
# different discretization is required.  ``EDGE_NODE_COUNT`` includes both end
# points of every in-plane edge; the punch level is ``EDGE_NODE_COUNT - 1`` and
# must be an even integer >= 4, so ``EDGE_NODE_COUNT`` must be odd and >= 5.
# The filename can contain ``{mesh_type}``, ``{mesh_distribution}`` and
# ``{edge_node_count}`` placeholders.
DOMAIN_MIN = np.array([-1.0, -1.0, -0.5])
DOMAIN_MAX = np.array([1.0, 1.0, 0.5])
EDGE_NODE_COUNT = 33  # level 32: 33 x 33 x 17 nodes
MESH_DISTRIBUTION = "uniform"  # Cartesian grid spacing is uniform
MESH_TYPE = "tet4"  # ``tet4``: six tets per cell; ``hex8``: one hex per cell
MSH_FILENAME = "punch_{mesh_type}_{mesh_distribution}_{edge_node_count}.msh"

# Element type numbers of the ASCII Gmsh 2.2 format
# (see src/preprocessing/readers/gmsh.py).
_ELEMENT_NUMBER = {"tet4": 4, "hex8": 5}
# Six-tetrahedron split of a hexahedron whose corners are ordered
# (000, 100, 010, 110, 001, 101, 011, 111) in local (x, y, z) bit order.
_TET4_SPLIT = (
    (0, 1, 3, 7),
    (0, 3, 2, 7),
    (0, 2, 6, 7),
    (0, 6, 4, 7),
    (0, 4, 5, 7),
    (0, 5, 1, 7),
)


def generate_mesh(output: Path,
                  edge_node_count: int = EDGE_NODE_COUNT,
                  mesh_type: str = MESH_TYPE) -> Path:
    """Write one uniform Cartesian Gmsh mesh of the punch box."""
    level = edge_node_count - 1
    if level < 4 or level % 2:
        raise ValueError(
            "edge_node_count must be odd and >= 5 "
            "(level = edge_node_count - 1 must be an even integer >= 4)")
    if mesh_type not in _ELEMENT_NUMBER:
        raise ValueError("mesh_type must be one of "
                         + ", ".join(sorted(_ELEMENT_NUMBER)))
    nx = ny = edge_node_count
    nz = (edge_node_count+1)//2
    axes = [np.linspace(DOMAIN_MIN[a], DOMAIN_MAX[a], count)
            for a, count in enumerate((nx, ny, nz))]
    # Node m = i + nx*(j + ny*k) carries coordinate (axes[0][i], axes[1][j],
    # axes[2][k]), i.e. the x direction varies fastest.
    m = np.arange(nx*ny*nz)
    i = m % nx
    j = (m // nx) % ny
    k = m // (nx*ny)
    points = np.column_stack([axes[0][i], axes[1][j], axes[2][k]])
    index = lambda i, j, k: i + nx*(j + ny*k)  # noqa: E731
    elements = []
    for k in range(nz-1):
        for j in range(ny-1):
            for i in range(nx-1):
                corner = (index(i, j, k), index(i+1, j, k),
                          index(i, j+1, k), index(i+1, j+1, k),
                          index(i, j, k+1), index(i+1, j, k+1),
                          index(i, j+1, k+1), index(i+1, j+1, k+1))
                if mesh_type == "hex8":
                    elements.append(corner)
                else:
                    elements.extend(
                        tuple(corner[local] for local in split)
                        for split in _TET4_SPLIT)

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    element_number = _ELEMENT_NUMBER[mesh_type]
    element_count = len(elements)
    lines = [
        "$MeshFormat",
        "2.2 0 8",
        "$EndMeshFormat",
        "$PhysicalNames",
        "1",
        '3 1 "punch_domain"',
        "$EndPhysicalNames",
        "$Nodes",
        str(points.shape[0]),
    ]
    lines.extend(
        f"{number} {' '.join(f'{value:.15g}' for value in point)}"
        for number, point in enumerate(points, start=1))
    lines += ["$EndNodes", "$Elements", str(element_count)]
    lines.extend(
        f"{number} {element_number} 2 1 1 {' '.join(str(tag+1) for tag in cell)}"
        for number, cell in enumerate(elements, start=1))
    lines.append("$EndElements")
    output.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT/"msh",
                        help="Directory for .msh files (default: case/msh).")
    parser.add_argument("--edge-node-count", type=int, default=EDGE_NODE_COUNT,
                        help="Nodes per in-plane edge, including end points "
                             "(default: configured at top).")
    parser.add_argument("--mesh-type", choices=tuple(_ELEMENT_NUMBER),
                        default=MESH_TYPE,
                        help="Element type: tetrahedra or hexahedra "
                             "(default: configured at top).")
    parser.add_argument("--filename", default=MSH_FILENAME,
                        help="Output filename; supports mesh type, "
                             "distribution and edge node count placeholders.")
    args = parser.parse_args()
    filename = args.filename.format(
        mesh_type=args.mesh_type,
        mesh_distribution=MESH_DISTRIBUTION,
        edge_node_count=args.edge_node_count)
    level = args.edge_node_count - 1
    print(f"Generating level={level}: n={args.edge_node_count}, "
          f"mesh type {args.mesh_type}")
    path = generate_mesh(
        args.output_dir/filename, args.edge_node_count, args.mesh_type)
    text = path.read_text(encoding="utf-8")
    node_count = int(text.split("$Nodes", 1)[1].split()[0])
    element_count = int(text.split("$Elements", 1)[1].split()[0])
    volume = float(np.prod(DOMAIN_MAX-DOMAIN_MIN))
    print(f"nodes: {node_count}")
    print(f"elements: {element_count}")
    print(f"volume: {volume:.16g} mm^3")
    print(f"wrote: {path}")


if __name__ == "__main__":
    main()
