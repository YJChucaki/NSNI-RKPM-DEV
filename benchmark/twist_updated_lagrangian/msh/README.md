# Twist mesh inputs

`generate_mesh/generate_twist_grid.py` uses the Gmsh Python API to write ASCII
Gmsh 2.2 meshes for the domain `[-0.5,0.5] x [-0.5,0.5] x [0,6]` mm. The filename
convention is `twist_{mesh_type}_{mesh_distribution}_{nx}x{ny}x{nz}.msh`.

Generate the reference and test meshes with:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 5x5x30 --mesh-type tet4 --mesh-distribution uniform
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 3x3x5 --mesh-type tet4 --mesh-distribution uniform
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 5x5x30 --mesh-type tet4 --mesh-distribution nonuniform
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 5x5x30 --mesh-type hex8 --mesh-distribution uniform
```

The active defaults can also be selected near the top of the generator with
`DEFAULT_NODES`, `MESH_TYPE`, and `MESH_DISTRIBUTION`. Command-line arguments
override those defaults for a single run.

`main/run_twist.py` and `main/run_twist_H8R1.py` read the selected files
directly with `read_msh`. The
uniform mode creates a Cartesian Transfinite tet4/hex8 mesh with exactly the
requested node counts. The nonuniform mode applies no Transfinite constraints;
`--nodes` controls its target edge resolution, so Gmsh chooses the actual node
count. Nonuniform generation currently supports tet4 because unconstrained
Gmsh volume meshing does not guarantee an all-hex8 mesh.

The importer constructs barycentric median-dual control volumes directly from
unstructured tet4/hex8 topology and uses their volumes as particle weights.
The solver-side ASCII reader remains dependency-free; only mesh generation
requires the optional `gmsh` package.
