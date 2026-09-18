"""Generate Gmsh 2.2 meshes for the square-bar twist benchmark.

The domain is ``[-0.5, 0.5] x [-0.5, 0.5] x [0, 6]`` mm.  The solver reads
the generated mesh through ``src.preprocessing.readers.read_msh``. Uniform
meshes are Cartesian and transfinite; nonuniform meshes are genuinely
unstructured tetrahedral meshes produced without Transfinite constraints.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gmsh
import numpy as np


CASE_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_MIN = np.array([-0.5, -0.5, 0.0])
DOMAIN_MAX = np.array([0.5, 0.5, 6.0])

# ============================================================
# ACTIVE MESH CONFIGURATION
# Select the mesh generated when no command-line override is supplied.
#
# MESH_TYPE:
#   "tet4" -> four-node tetrahedra
#   "hex8" -> eight-node hexahedra (uniform distribution only)
#
# MESH_DISTRIBUTION:
#   "uniform"    -> Cartesian transfinite mesh with exact node counts
#   "nonuniform" -> unstructured tetrahedral mesh; DEFAULT_NODES controls
#                   target resolution, not the exact number of nodes
# ============================================================
DEFAULT_NODES = (10, 10, 60)
MESH_TYPE = "tet4"
MESH_DISTRIBUTION = "uniform"

MESH_DISTRIBUTIONS = ("uniform", "nonuniform")
MSH_FILENAME = "twist_{mesh_type}_{mesh_distribution}_{nx}x{ny}x{nz}.msh"

_ELEMENT_NUMBER = {"tet4": 4, "hex8": 5}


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
        mesh_distribution: str = MESH_DISTRIBUTION,
        ) -> Path:
    """Write a Cartesian or unstructured mesh using the Gmsh API.

    For an unstructured mesh, ``nodes`` specifies the target resolution used
    to derive a characteristic edge length; the actual node count is selected
    by Gmsh and is therefore not exactly ``nx*ny*nz``.
    """
    if len(nodes) != 3 or min(nodes) < 3:
        raise ValueError("nodes must contain three counts >= 3")
    if mesh_type not in _ELEMENT_NUMBER:
        raise ValueError("mesh_type must be one of " + ", ".join(_ELEMENT_NUMBER))
    if mesh_distribution not in MESH_DISTRIBUTIONS:
        raise ValueError("mesh_distribution must be one of " +
                         ", ".join(MESH_DISTRIBUTIONS))
    if mesh_distribution == "nonuniform" and mesh_type != "tet4":
        raise ValueError(
            "nonuniform generation supports tet4 only; unconstrained Gmsh "
            "volume meshing does not guarantee an all-hex8 mesh")

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.model.add("twist")
        volume = gmsh.model.occ.addBox(
            float(DOMAIN_MIN[0]), float(DOMAIN_MIN[1]), float(DOMAIN_MIN[2]),
            float(DOMAIN_MAX[0] - DOMAIN_MIN[0]),
            float(DOMAIN_MAX[1] - DOMAIN_MIN[1]),
            float(DOMAIN_MAX[2] - DOMAIN_MIN[2]))
        gmsh.model.occ.synchronize()
        if mesh_distribution == "uniform":
            for dimension, tag in gmsh.model.getEntities(1):
                bounds = gmsh.model.getBoundingBox(dimension, tag)
                lengths = np.asarray(bounds[3:])-np.asarray(bounds[:3])
                axis = int(np.argmax(lengths))
                gmsh.model.mesh.setTransfiniteCurve(tag, nodes[axis])
            for _, tag in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(tag)
                if mesh_type == "hex8":
                    gmsh.model.mesh.setRecombine(2, tag)
            gmsh.model.mesh.setTransfiniteVolume(volume)
        else:
            target_spacing = float(np.median(
                (DOMAIN_MAX-DOMAIN_MIN)/(np.asarray(nodes)-1)))
            gmsh.model.mesh.setSize(
                gmsh.model.getEntities(0), target_spacing)
        gmsh.model.addPhysicalGroup(3, [volume], 1)
        gmsh.model.setPhysicalName(3, 1, "twist_domain")
        gmsh.model.mesh.generate(3)
        gmsh.write(str(output))
    finally:
        gmsh.finalize()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=parse_nodes, default=DEFAULT_NODES)
    parser.add_argument("--mesh-type", choices=tuple(_ELEMENT_NUMBER), default=MESH_TYPE)
    parser.add_argument(
        "--mesh-distribution", choices=MESH_DISTRIBUTIONS,
        default=MESH_DISTRIBUTION,
        help="uniform Cartesian or nonuniform unstructured tetrahedral mesh")
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT / "msh")
    parser.add_argument("--filename", default=MSH_FILENAME)
    arguments = parser.parse_args()
    nx, ny, nz = arguments.nodes
    filename = arguments.filename.format(
        mesh_type=arguments.mesh_type,
        mesh_distribution=arguments.mesh_distribution,
        nx=nx, ny=ny, nz=nz)
    path = generate_mesh(
        arguments.output_dir / filename, arguments.nodes, arguments.mesh_type,
        arguments.mesh_distribution)
    lines = path.read_text(encoding="ascii").splitlines()
    node_count = int(lines[lines.index("$Nodes")+1])
    element_count = int(lines[lines.index("$Elements")+1])
    print(f"nodes: {node_count}")
    print(f"elements: {element_count}")
    print(f"volume: {float(np.prod(DOMAIN_MAX - DOMAIN_MIN)):.16g} mm^3")
    print(f"wrote: {path}")


if __name__ == "__main__":
    main()
