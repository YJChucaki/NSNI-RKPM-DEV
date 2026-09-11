# Updated-Lagrangian square-bar finite torsion

This benchmark follows the square bar in `方柱扭转.tex`: reference domain
`[-0.5,0.5] x [-0.5,0.5] x [0,6]` mm, `mu=5704.7` MPa,
`K=283333` MPa, fixed bottom face, and a prescribed **360 degree** rotation
of the top face about the `z` axis. Side faces are traction-free.

The active implementation is `main/run_twist.py`; `run_twist_ul.py` is only a
launcher. It follows the same src-only application structure as the full punch
case:

`read_msh -> MeshData -> NodalIntegrationData -> ComputationalModel -> RKPM3D ->`
`UpdatedLagrangianRKPMAssembler -> UpdatedLagrangianNewtonSolver`.

The residual assembly backend is explicitly `taichi_cpu` by default and every
Newton system is solved by `PardisoLinearSystemSolver`. The physical material
remains the decoupled updated-Lagrangian Neo-Hookean law. Boundary values are
owned by the typed model and enforced with a penalty constraint on the
reconstructed RKPM field, including the load-dependent top rotation.

Current computation flow: [`COMPUTATION_FLOW.md`](COMPUTATION_FLOW.md) and
[`computation_flow.png`](computation_flow.png).

Quick smoke run:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/run_twist_ul.py \
  --method NIRKPM \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_tet4_uniform_3x3x5.msh \
  --twist-degrees 1 \
  --initial-load-increment 1 --load-steps 1 \
  --maximum-load-increment 1 --load-increment-growth 1.0
```

Reference discretization from the source document:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/run_twist_ul.py \
  --method NSRKPMDEV \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_tet4_uniform_5x5x30.msh \
  --initial-load-increment 0.005 --maximum-load-increment 0.02
```

Each case writes punch-compatible nodal and integration fields, `summary.json`,
`newton_history.csv`, `torque_twist_history.csv`, VTU fields, and deformed
surface clouds below `result/`.

## Mesh generation

The checked-in `.msh` inputs are generated with the Gmsh Python API:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 5x5x30 --mesh-type tet4
```

The solver always imports the selected `.msh`; it does not construct the
analysis cloud in memory. See [`msh/README.md`](msh/README.md) for naming and
mesh constraints.

## Numerical rotation-limit search

`run_twist_limit_search.py` follows the continuous equilibrium branch for
`NIRKPM`, `NSRKPM`, and `NSRKPMDEV`. A failed angle is retried after halving
the angular increment. The reported numerical limit is the last accepted
angle only after an increment of `0.25` degree also fails. Consequently, the
reported interval `[last_converged_angle, first_failed_angle]` has a default
width of at most `0.25` degree. If every step converges through the configured
maximum angle, the status is `angle_cap_reached`; that angle is not claimed as
a limit.

A trial is considered normally converged only when all of these checks pass:

- Newton relative residual is at most `1e-8` within 40 iterations;
- the PARDISO increment solve succeeds and returns finite values;
- Armijo line search finds a step length of at least `1e-7`;
- displacement, stress, pressure, and energy are finite;
- the minimum deformation Jacobian is at least `1e-6`;
- reconstructed clamp error is at most
  `max(1e-4 mm, 1e-3 * prescribed-displacement scale)`.

The standard `5x5x30` search is:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/run_twist_limit_search.py \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_tet4_uniform_5x5x30.msh \
  --methods NIRKPM NSRKPM NSRKPMDEV \
  --maximum-angle 720 \
  --initial-angle-increment 9 \
  --minimum-angle-increment 0.25
```

Each method writes `limit_summary.json`, `limit_search_trials.csv`, Newton and
torque histories, a compact field archive, and one VTU per accepted angle.
The root output folder also contains `limit_comparison.csv` and
`limit_comparison.json`.

## Load-step VTU time series

The solver now saves the exact converged nodal displacement, pressure and
Cauchy stress at every accepted load step.  The zero-load configuration is
included as frame 0.  The following files are produced in every case folder:

- `load_step_fields.npz`: compact, reusable field archive;
- `vtk_load_steps/twist_0000.vtu`, ...: consecutively numbered VTU frames;
- `vtk_load_steps/load_step_manifest.csv`: load factor, twist angle and field
  ranges for every frame;
- `vtk_load_steps/twist_series.pvd`: ParaView collection with twist angle in
  degrees as the time coordinate.

Open `twist_series.pvd` in ParaView, apply **Warp By Vector** using
`displacement`, color by `displacement_magnitude` or `hydrostatic_pressure`,
and use the animation controls. The VTU files are written with the shared
`src/data_io/vtk.py` interface.

VTU export is enabled by default. To save only the compact archive during a
long calculation, add `--no-write-load-step-vtk`; export it later without
rerunning the nonlinear solver:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/export_twist_vtk_series.py \
  benchmark/twist_updated_lagrangian/result
```
