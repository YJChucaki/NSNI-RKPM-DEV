# Updated-Lagrangian square-bar finite torsion

This benchmark follows the square bar in `方柱扭转.tex`: reference domain
`[-0.5,0.5] x [-0.5,0.5] x [0,6]` mm, `mu=5704.7` MPa,
`K=283333` MPa, fixed bottom face, and a prescribed **360 degree** rotation
of the top face about the `z` axis. Side faces are traction-free.

The implementation uses the independent updated-Lagrangian RKPM assembler and
the three existing modes (`NIRKPM`, `NSRKPM`, `NSRKPMDEV`). Boundary values are
enforced with a penalty constraint on the reconstructed RKPM boundary field,
including the non-homogeneous top rotation.

Quick smoke run:

```bash
venv/bin/python twist_updated_lagrangian/run_twist_ul.py \
  --method NSRKPMDEV --nodes 3x3x5 --initial-load-increment 0.02 \
  --maximum-load-increment 0.02 --load-increment-growth 1.0
```

Reference discretization from the source document:

```bash
venv/bin/python twist_updated_lagrangian/run_twist_ul.py \
  --method NSRKPMDEV --nodes 5x5x30 \
  --initial-load-increment 0.005 --maximum-load-increment 0.02
```

Each case writes punch-compatible nodal and integration fields, `summary.json`,
`newton_history.csv`, `torque_twist_history.csv`, VTK fields, and deformed
surface clouds below `results_updated_lagrangian/`.

## Load-step VTK time series

The solver now saves the exact converged nodal displacement, pressure and
Cauchy stress at every accepted load step.  The zero-load configuration is
included as frame 0.  The following files are produced in every case folder:

- `load_step_fields.npz`: compact, reusable field archive;
- `vtk_load_steps/twist_0000.vtk`, ...: consecutively numbered VTK frames;
- `vtk_load_steps/load_step_manifest.csv`: load factor, twist angle and field
  ranges for every frame;
- `vtk_load_steps/twist_series.pvd`: ParaView collection with twist angle in
  degrees as the time coordinate.

Open `twist_series.pvd` in ParaView, apply **Warp By Vector** using
`displacement`, color by `displacement_magnitude` or `hydrostatic_pressure`,
and use the animation controls.  The VTK files are written with the shared
`common/write_rkpm_vtk.py` interface.

VTK export is enabled by default.  To save only the compact archive during a
long calculation, add `--no-write-load-step-vtk`; export it later without
rerunning the nonlinear solver:

```bash
venv/bin/python twist_updated_lagrangian/export_twist_vtk_series.py \
  twist_updated_lagrangian/results_updated_lagrangian
```

The old `results_360deg` folders contain only the final displacement
coefficients.  Their torque-history CSV files do not contain intermediate
field states, so an exact time series cannot be reconstructed from those
legacy files.  Recompute each legacy case once with this updated solver; the
new archive then supports repeat VTK export at negligible cost.
