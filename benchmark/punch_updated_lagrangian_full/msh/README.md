# Punch mesh inputs

`generate_mesh/generate_punch_grid.py` writes Gmsh `.msh` files here,
following the sin-cos naming convention
`punch_{mesh_type}_{mesh_distribution}_{edge_node_count}.msh` — e.g.
`punch_tet4_uniform_5.msh` for the level-4 grid (`edge_node_count - 1 = level`,
5 x 5 x 3 nodes, each Cartesian cell split into six tetrahedra).

`main/run_punch.py` reads the files directly. Add a path to its `MESH_FILES`
tuple to include that mesh in an analysis run. The punch formulation currently
requires a complete, uniformly spaced Cartesian node grid; the cells stored in
the file may be tetrahedra or hexahedra.
