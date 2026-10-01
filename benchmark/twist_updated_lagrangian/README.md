# Updated-Lagrangian square-bar finite torsion

This benchmark follows the square bar in `方柱扭转.tex`: reference domain
`[-0.5,0.5] x [-0.5,0.5] x [0,6]` mm, `mu=5704.7` MPa,
`K=283333` MPa, fixed bottom face, and a prescribed **360 degree** rotation
of the top face about the `z` axis. Side faces are traction-free.

The active implementation is `main/run_twist.py`. It follows the same
src-only application structure as the full punch case:

`read_msh -> MeshData -> NodalIntegrationData -> ComputationalModel -> RKPM3D ->`
`UpdatedLagrangianRKPMAssembler -> UpdatedLagrangianNewtonSolver`.

The residual assembly backend is explicitly `taichi_cpu` by default and every
Newton system is solved by `PardisoLinearSystemSolver`. The physical material
remains the decoupled updated-Lagrangian Neo-Hookean law. Boundary values are
owned by the typed model and enforced with a penalty constraint on the
reconstructed RKPM field, including the load-dependent top rotation.

The computation proceeds through mesh import, model construction, approximation
and integration setup, constrained Newton solves with adaptive rotation steps,
and field recovery/export. Shared configuration, geometry and output modules
serve both the RKPM and H8R1 entry points under `main/`.

Quick smoke run:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/main/run_twist.py \
  --method NIRKPM \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_tet4_uniform_3x3x5.msh \
  --twist-degrees 1 \
  --initial-load-increment 1 --load-steps 1 \
  --maximum-load-increment 1 --load-increment-growth 1.0
```

Reference discretization from the source document:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/main/run_twist.py \
  --method NSRKPMDEV \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_tet4_uniform_5x5x30.msh \
  --initial-load-increment 0.005 --maximum-load-increment 0.02 \
  --assembly-backend taichi_cpu --assembly-threads 8 \
  --linear-solver-threads 8
```

The HEX8 selective-integration variant uses the same material, rotation,
continuation, boundary, and Newton controls through its dedicated entry point:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/main/run_twist_H8R1.py \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_hex8_uniform_5x5x30.msh \
  --initial-load-increment 0.005 --maximum-load-increment 0.02
```

Its isochoric response uses the `2x2x2` HEX8 rule and its volumetric response
uses the element-center rule. `FiniteStrainGaussAssembler` evaluates the
reference-form hyperelastic residual and consistent tangent; HEX8/H8R1 is
an element and integration configuration, not a separate assembly algorithm.
The same core supports TET4 and full-integration HEX8. It connects to the
existing updated-Lagrangian Newton solver and Pardiso through their shared
residual/tangent interface.

`main/twist_config.py` owns shared physical and solver defaults;
`main/twist_geometry.py` owns mesh boundary and Cartesian metadata;
`main/twist_output.py` owns common archives, histories, VTU and plots.
H8R1 exposes only effective FEM controls (no RKPM horizon, stabilization, or
chunk switch). Select `python` for the reference implementation or
`taichi_cpu` for element-parallel residual and tangent kernels.
`--assembly-threads 0` and `--linear-solver-threads 0` use all CPUs visible to
the process; on shared machines, set both explicitly to avoid oversubscription.
Selective integration requires a material with an energy-consistent split;
`UpdatedLagrangianPunchNeoHookean` is rejected for split integration.
Discrete strain energy always uses each channel's own quadrature weights.

Each case writes punch-compatible nodal and integration fields, `summary.json`,
`newton_history.csv`, `torque_twist_history.csv`, VTU fields, and deformed
surface clouds below `result/`.

## Torque-controlled torsion

`main/run_twist_torque.py` is the load-controlled companion of
`main/run_twist.py`.  The geometry, material, discretization, RKPM
approximation, Taichi assembly, Pardiso solve, boundary enforcement, and
post-processing are identical; only the load case and the continuation
strategy change.  The bottom face is clamped by `--boundary-enforcement`,
which is `direct` by default (the clamped coefficient DOFs are eliminated) and
`rkpm_penalty` when the reconstructed nodal Dirichlet surface should be
enforced through a penalty instead:

- the bottom face stays fully fixed;
- the top face is traction free (no prescribed rotation);
- a tangential traction is applied to the top-face nodes whose resultant is a
  pure torque about `z`.

The torque is applied as a **follower** moment.  At the start of every
continuation step the tangential pattern is re-oriented from the current
top-face rotation, so the applied resultant moment stays equal to the requested
torque instead of decaying as the dead-load moment `T cos(theta)`.  With
`--torque-mode dead` the reference tangential pattern is instead kept fixed in
space.

The nonlinear continuation method is selected explicitly with
`--nonlinear-strategy`.  The default `arc_length` strategy uses only
`UpdatedLagrangianArcLengthSolver`; `newton` uses only fixed-load Newton
increments.  A failed increment is reduced and retried with the same method.
There is no cross-method fallback or separate finish phase.

The `CASE DEFINITION` block near the start of `main/run_twist_torque.py`
collects the active mesh, method, torque, RKPM approximation, boundary
conditions, solvers, and output switch.  In particular, `HORIZON_FACTOR`
sets the support radius as a multiple of the maximum nodal spacing, and
`BASIS_ORDER` selects a complete linear (`1`) or quadratic (`2`) basis.  The
same choices can be overridden from the command line.  A quadratic basis has
more terms and therefore generally needs a larger influence domain; for the
default `3x3x5` mesh, `2.5` is a working horizon factor.

```bash
venv/bin/python benchmark/twist_updated_lagrangian/main/run_twist_torque.py \
  --method NSRKPMDEV \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_tet4_nonuniform_5x5x30.msh \
  --torque 200 \
  --basis-order 2 \
  --horizon-factor 2.5
```

Because the follower direction is refreshed only once per continuation step, a
load step must stay small enough that the re-orientation between two steps is a
minor perturbation.  The torque-stepping controls (`0.01` initial, `0.02`
maximum) are deliberately tighter than the displacement-driven defaults for
that reason.

Each case writes `torque_twist_history.csv` with the applied torque, the
measured twist angle, the current and reference clamp reaction moments, the
strain energy, and the Jacobian range, plus the same `summary.json`,
`newton_history.csv`, `fields.npz`, and VTU series as the displacement-driven
run.  The VTU time coordinate is the measured twist angle in degrees.

Load control cannot pass a limit point, whereas the displacement-driven run can
follow the branch through one.  On the default mesh the load-controlled
equilibrium branch of `NSRKPMDEV` stops near `210 N*mm` / `91 deg`, where no
further equilibrium can be found, while the displacement-driven branch
continues monotonically to `720 deg`.  If no equilibrium is found at some
torque the run stops there, keeps every accepted state, and reports
`stopped_before_target` in `summary.json`; the last accepted row of
`torque_twist_history.csv` is then the numerical load-control limit of the
selected method.

## Mesh generation

The checked-in `.msh` inputs are generated with the Gmsh Python API:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 5x5x30 --mesh-type tet4
venv/bin/python benchmark/twist_updated_lagrangian/generate_mesh/generate_twist_grid.py \
  --nodes 5x5x30 --mesh-type hex8
```

The solver always imports the selected `.msh`; it does not construct the
analysis cloud in memory. See [`msh/README.md`](msh/README.md) for naming and
mesh constraints.

## Numerical rotation-limit search

`main/find_twist_limits.py` follows the continuous equilibrium branch for
`NIRKPM`, `NSRKPM`, and `NSRKPMDEV`. A failed angle is retried after halving
the angular increment. The reported numerical limit is the last accepted
angle only after an increment of `0.25` degree also fails. Consequently, the
reported interval `[last_converged_angle, first_failed_angle]` has a default
width of at most `0.25` degree. The search has no configured maximum angle: it
keeps increasing the prescribed rotation until the minimum-increment trial
fails. For every trial segment, the trial target angle is used as a temporary
reference so that the Newton solver always receives a target load factor of
one; this normalization does not stop or cap the physical rotation. The
360-degree reference retained in saved histories is only an output scale.

A trial is considered normally converged only when all of these checks pass:

- Newton relative residual is at most `1e-8` within 40 iterations;
- the PARDISO increment solve succeeds and returns finite values;
- Armijo line search finds a step length of at least `1e-7`;
- displacement, stress, pressure, and energy are finite;
- the minimum deformation Jacobian is at least `1e-6`;
- in the default `direct` mode, prescribed coefficient error is at most
  `max(1e-4 mm, 1e-3 * prescribed-displacement scale)`; reconstructed
  top/bottom displacement error is still recorded as a diagnostic;
- in `penalty` mode, the same tolerance is applied to the reconstructed
  top/bottom displacement constraint error.

The first trial increment is `0.25` degree. Accepted steps with at most five
Newton corrections and minimum line-search length at least `0.5` grow by
`1.25`; steps with at most ten corrections and minimum line-search length at
least `0.125` are held; harder steps shrink by `0.75`. A rejected step is
retried at half its increment.

The standard `5x5x30` search is:

```bash
venv/bin/python benchmark/twist_updated_lagrangian/main/find_twist_limits.py \
  --mesh benchmark/twist_updated_lagrangian/msh/twist_tet4_uniform_5x5x30.msh \
  --methods NIRKPM NSRKPM NSRKPMDEV \
  --initial-angle-increment 0.25 \
  --boundary-enforcement direct \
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
