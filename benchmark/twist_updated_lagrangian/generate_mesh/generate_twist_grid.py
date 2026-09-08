"""Generate Cartesian Gmsh 2.2 meshes for the square-bar twist benchmark.

The domain is ``[-0.5, 0.5] x [-0.5, 0.5] x [0, 6]`` mm.  The solver reads
the generated mesh through ``src.preprocessing.readers.read_msh`` and derives
centered nodal integration cells from its Cartesian coordinates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_MIN = np.array([-0.5, -0.5, 0.0])
DOMAIN_MAX = np.array([0.5, 0.5, 6.0])
DEFAULT_NODES = (5, 5, 30)
MESH_TYPE = "tet4"
MSH_FILENAME = "twist_{mesh_type}_uniform_{nx}x{ny}x{nz}.msh"

_ELEMENT_NUMBER = {"tet4": 4, "hex8": 5}
_TET4_SPLIT = (
    (0, 1, 3, 7),
    (0, 3, 2, 7),
    (0, 2, 6, 7),
    (0, 6, 4, 7),
    (0, 4, 5, 7),
    (0, 5, 1, 7),
)


def parse_nodes(value: str) -> tuple[int, int, int]:
    """Parse an ``Nx x Ny x Nz`` node-count specification."""
    try:
        counts = tuple(int(item) for item in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("nodes must have form NxNyNz") from error
    if len(counts) != 3 or min(counts) < 3:
        raise argparse.ArgumentTypeError("nodes must have three counts >= 3")
    return counts


def generate_mesh(
        output: Path,
        nodes: tuple[int, int, int] = DEFAULT_NODES,
        mesh_type: str = MESH_TYPE,
        ) -> Path:
    """Write one uniform Cartesian Gmsh mesh of the twist bar."""
    if len(nodes) != 3 or min(nodes) < 3:
        raise ValueError("nodes must contain three counts >= 3")
    if mesh_type not in _ELEMENT_NUMBER:
        raise ValueError("mesh_type must be one of " + ", ".join(_ELEMENT_NUMBER))

    nx, ny, nz = nodes
    axes = tuple(
        np.linspace(DOMAIN_MIN[axis], DOMAIN_MAX[axis], count)
        for axis, count in enumerate(nodes)
    )
    flat = np.arange(nx * ny * nz)
    i = flat % nx
    j = (flat // nx) % ny
    k = flat // (nx * ny)
    points = np.column_stack((axes[0][i], axes[1][j], axes[2][k]))

    def index(ii: int, jj: int, kk: int) -> int:
        return ii + nx * (jj + ny * kk)

    elements: list[tuple[int, ...]] = []
    for kk in range(nz - 1):
        for jj in range(ny - 1):
            for ii in range(nx - 1):
                corner = (
                    index(ii, jj, kk), index(ii + 1, jj, kk),
                    index(ii, jj + 1, kk), index(ii + 1, jj + 1, kk),
                    index(ii, jj, kk + 1), index(ii + 1, jj, kk + 1),
                    index(ii, jj + 1, kk + 1), index(ii + 1, jj + 1, kk + 1),
                )
                if mesh_type == "hex8":
                    elements.append(corner)
                else:
                    elements.extend(
                        tuple(corner[local] for local in split)
                        for split in _TET4_SPLIT
                    )

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "$MeshFormat", "2.2 0 8", "$EndMeshFormat",
        "$PhysicalNames", "1", '3 1 "twist_domain"', "$EndPhysicalNames",
        "$Nodes", str(len(points)),
    ]
    lines.extend(
        f"{number} {' '.join(f'{value:.15g}' for value in point)}"
        for number, point in enumerate(points, start=1)
    )
    lines.extend(("$EndNodes", "$Elements", str(len(elements))))
    element_number = _ELEMENT_NUMBER[mesh_type]
    lines.extend(
        f"{number} {element_number} 2 1 1 "
        + " ".join(str(node + 1) for node in element)
        for number, element in enumerate(elements, start=1)
    )
    lines.append("$EndElements")
    output.write_text("\n".join(lines) + "\n", encoding="ascii")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=parse_nodes, default=DEFAULT_NODES)
    parser.add_argument("--mesh-type", choices=tuple(_ELEMENT_NUMBER), default=MESH_TYPE)
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT / "msh")
    parser.add_argument("--filename", default=MSH_FILENAME)
    arguments = parser.parse_args()
    nx, ny, nz = arguments.nodes
    filename = arguments.filename.format(
        mesh_type=arguments.mesh_type, nx=nx, ny=ny, nz=nz)
    path = generate_mesh(
        arguments.output_dir / filename, arguments.nodes, arguments.mesh_type)
    cells_per_box = 6 if arguments.mesh_type == "tet4" else 1
    elements = (nx - 1) * (ny - 1) * (nz - 1) * cells_per_box
    print(f"nodes: {nx * ny * nz}")
    print(f"elements: {elements}")
    print(f"volume: {float(np.prod(DOMAIN_MAX - DOMAIN_MIN)):.16g} mm^3")
    print(f"wrote: {path}")


if __name__ == "__main__":
    main()
