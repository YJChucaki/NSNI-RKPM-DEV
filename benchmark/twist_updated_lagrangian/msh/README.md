# Twist mesh inputs

`generate_mesh/generate_twist_grid.py` writes dependency-free ASCII Gmsh 2.2
meshes for the domain `[-0.5,0.5] x [-0.5,0.5] x [0,6]` mm. The filename
convention is `twist_{mesh_type}_uniform_{nx}x{ny}x{nz}.msh`.

Generate the reference and test meshes with:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 5x5x30 --mesh-type tet4
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 3x3x5 --mesh-type tet4
```

`main/run_twist.py` reads the selected file directly with `read_msh`. The
current RKPM nodal integration requires the mesh nodes to form a complete,
uniform Cartesian grid; stored volume cells may be `tet4` or `hex8`.
