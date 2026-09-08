"""Generate structured Gmsh ``.msh`` inputs for the Cook membrane case."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
EDGE_NODE_COUNT = 17
MSH_FILENAME = "cook_quad4_uniform_{edge_node_count}.msh"


def map_reference_coordinates(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    return np.column_stack((48.0*xi, 44.0*xi+44.0*eta-28.0*xi*eta))


def generate_mesh(output: Path, edge_node_count: int = EDGE_NODE_COUNT) -> Path:
    """Write one mapped, uniformly parameterized quadrilateral Gmsh mesh."""
    if edge_node_count < 3:
        raise ValueError("edge_node_count must be at least 3")
    nx = ny = edge_node_count-1
    i, j = np.meshgrid(
        np.arange(nx+1), np.arange(ny+1), indexing="ij")
    parametric = np.column_stack((i.ravel()/nx, j.ravel()/ny))
    points = map_reference_coordinates(parametric[:, 0], parametric[:, 1])
    index = lambda a, b: a*(ny+1)+b  # noqa: E731
    quads = []
    for a in range(nx):
        for b in range(ny):
            quads.append((index(a, b), index(a+1, b),
                          index(a+1, b+1), index(a, b+1)))

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "$MeshFormat", "2.2 0 8", "$EndMeshFormat",
        "$PhysicalNames", "1", '2 1 "cook_domain"', "$EndPhysicalNames",
        "$Nodes", str(len(points)),
    ]
    lines.extend(
        f"{number} {point[0]:.15g} {point[1]:.15g} 0"
        for number, point in enumerate(points, start=1))
    lines.extend(("$EndNodes", "$Elements", str(len(quads))))
    lines.extend(
        f"{number} 3 2 1 1 {' '.join(str(node+1) for node in quad)}"
        for number, quad in enumerate(quads, start=1))
    lines.append("$EndElements")
    output.write_text("\n".join(lines)+"\n", encoding="ascii")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT/"msh")
    parser.add_argument("--edge-node-count", type=int, default=EDGE_NODE_COUNT)
    parser.add_argument("--filename", default=MSH_FILENAME)
    args = parser.parse_args()
    filename = args.filename.format(edge_node_count=args.edge_node_count)
    path = generate_mesh(args.output_dir/filename, args.edge_node_count)
    print(f"grid: {args.edge_node_count}x{args.edge_node_count} nodes")
    print("area: 1440 mm^2")
    print(f"wrote: {path}")


if __name__ == "__main__":
    main()
