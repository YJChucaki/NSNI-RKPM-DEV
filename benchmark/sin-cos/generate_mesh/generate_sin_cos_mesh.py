"""Generate Gmsh meshes for the two-dimensional sin-cos benchmark.

The mesh is the square ``[-1, 1] x [-1, 1]``.  A transfinite surface gives each
edge the configured number of nodes.  The element type and edge-node
distribution are controlled by the configuration constants below.
Generated ``.msh`` files are written to the case ``msh/`` directory by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path


CASE_ROOT = Path(__file__).resolve().parents[1]

# Mesh configuration.  Edit these values before running this script when a
# different discretization is required.  ``EDGE_NODE_COUNT`` includes both
# end points of each edge.  The filename can contain ``{mesh_type}``,
# ``{mesh_distribution}``, and ``{edge_node_count}`` placeholders.
EDGE_NODE_COUNT = 81
MESH_DISTRIBUTION = "nonuniform"  # ``uniform`` or ``nonuniform``
MESH_TYPE = "tri"  # ``quad`` or ``tri``
MSH_FILENAME = "sin_cos_{mesh_type}_{mesh_distribution}_{edge_node_count}.msh"
NONUNIFORM_BUMP = 0.35


def _load_gmsh():
    try:
        import gmsh
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "The sin-cos mesh generator requires the 'gmsh' Python package. "
            "Install gmsh before running this command.") from error
    return gmsh


def generate_mesh(output: Path,
                  edge_node_count: int = EDGE_NODE_COUNT,
                  mesh_distribution: str = MESH_DISTRIBUTION,
                  mesh_type: str = MESH_TYPE) -> Path:
    """Create one transfinite Gmsh mesh and return its output path."""
    if edge_node_count < 2:
        raise ValueError("edge_node_count must be at least 2")
    if mesh_distribution not in {"uniform", "nonuniform"}:
        raise ValueError("mesh_distribution must be 'uniform' or 'nonuniform'")
    if mesh_type not in {"quad", "tri"}:
        raise ValueError("mesh_type must be 'quad' or 'tri'")

    gmsh = _load_gmsh()
    points_per_side = int(edge_node_count)
    h = 2.0/(points_per_side-1)

    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1)
        gmsh.model.add(f"sin_cos_n{edge_node_count}")
        geometry = gmsh.model.geo
        point_ids = (
            geometry.addPoint(-1.0, -1.0, 0.0, h),
            geometry.addPoint(1.0, -1.0, 0.0, h),
            geometry.addPoint(1.0, 1.0, 0.0, h),
            geometry.addPoint(-1.0, 1.0, 0.0, h),
        )
        line_ids = (
            geometry.addLine(point_ids[0], point_ids[1]),
            geometry.addLine(point_ids[1], point_ids[2]),
            geometry.addLine(point_ids[2], point_ids[3]),
            geometry.addLine(point_ids[3], point_ids[0]),
        )
        loop = geometry.addCurveLoop(line_ids)
        surface = geometry.addPlaneSurface([loop])
        for line in line_ids:
            if mesh_distribution == "uniform":
                geometry.mesh.setTransfiniteCurve(line, points_per_side)
            else:
                # Bump distributes points towards both ends of every edge.
                geometry.mesh.setTransfiniteCurve(
                    line, points_per_side, "Bump", NONUNIFORM_BUMP)
        geometry.mesh.setTransfiniteSurface(surface)
        if mesh_type == "quad":
            geometry.mesh.setRecombine(2, surface)
        geometry.synchronize()
        gmsh.model.addPhysicalGroup(2, [surface], name="sin_cos_domain")
        gmsh.model.mesh.generate(2)
        gmsh.write(str(output))
    finally:
        gmsh.finalize()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=CASE_ROOT / "msh",
                        help="Directory for .msh files (default: case/msh).")
    parser.add_argument("--mesh-distribution", choices=("uniform", "nonuniform"),
                        default=MESH_DISTRIBUTION,
                        help="Point distribution along each edge (default: configured at top).")
    parser.add_argument("--mesh-type", choices=("quad", "tri"), default=MESH_TYPE,
                        help="Element type: quadrilateral or triangle (default: configured at top).")
    parser.add_argument("--edge-node-count", type=int, default=EDGE_NODE_COUNT,
                        help="Nodes per edge, including end points (default: configured at top).")
    parser.add_argument("--filename", default=MSH_FILENAME,
                        help="Output filename; supports mesh type, distribution, and node count placeholders.")
    args = parser.parse_args()
    filename = args.filename.format(
        mesh_type=args.mesh_type,
        mesh_distribution=args.mesh_distribution,
        edge_node_count=args.edge_node_count)
    output = args.output_dir / filename
    h = 2.0/(args.edge_node_count-1)
    print(f"Generating n={args.edge_node_count}: h={h:g}")
    print("Wrote " + str(generate_mesh(
        output, args.edge_node_count, args.mesh_distribution, args.mesh_type)))


if __name__ == "__main__":
    main()
