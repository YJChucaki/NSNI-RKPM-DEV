# Wang 3-D nearly-incompressible punch benchmark

This program implements the benchmark specified in
`wang_3d_nearly_incompressible_punch_test.tex` with three RKPM formulations:

- `NIRKPM`: direct nodal integration without Taylor stabilization;
- `NSRKPM`: full-PK2 Taylor stabilization;
- `NSRKPMDEV`: Taylor stabilization using
  `S_iso = mu J^(-2/3) [I - I1 C^(-1)/3]`.

The last choice is intentionally the three-dimensional extension of this
project's original two-dimensional isochoric-PK2 stabilization. The total
stress in the equilibrium equation still comes from Wang's energy. The
isochoric channel is a numerical stabilization choice, not an additive split
of Wang's energy, and is **not** Wang et al.'s deviatoric-Cauchy stabilization.

## Model

- Internal units: mm, N, MPa.
- Block: `[-1,1] x [-1,1] x [-0.5,0.5]` mm.
- Loaded top patch: `[-0.5,0.5] x [-0.5,0.5]` mm at `z=0.5` mm.
- Material: `mu=80.194 MPa`, `kappa=400889.806 MPa`, and Wang's logarithmic
  compressible Neo-Hookean energy.
- Boundary conditions: bottom `uz=0`; top `ux=uy=0`.
- Boundary enforcement: penalty constraints on reconstructed RKPM fields.
- Ghost nodes: none. Boundary supports are clipped to physical nodes.
- Dead pressure: downward in the reference configuration.

The TeX source does not define how normalized horizon 1.7 maps to absolute
support. The program records the explicit choice `horizon = 1.7 * spacing`.

## Run

Quick check:

```bash
python3 wang_punch_hyperelastic/run_wang_punch.py \
  --methods NSRKPMDEV --levels 9 --pressures 80
```

Full paper-oriented sweep:

```bash
python3 wang_punch_hyperelastic/run_wang_punch.py \
  --methods NIRKPM,NSRKPM,NSRKPMDEV \
  --levels 9,17,33 --pressures 80,160,240,320
```

Each case writes nodal displacement, Cauchy pressure, Jacobian, Newton history,
a JSON summary, and axis-free displacement/pressure clouds. The result root
also receives `convergence_comparison.csv` and `convergence_comparison.png`.

The 33 x 33 x 17 case has 18,513 nodes and 55,539 nonlinear unknowns. The
current pure-Python consistent stabilization assembly is computationally
expensive, so production sweeps should be run case-by-case on a machine with
ample memory and the generated Newton histories retained.
