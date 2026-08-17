# Wang 3-D punch — updated Lagrangian half model

This directory is independent from `wang_punch_hyperelastic`, which keeps the
original Total-Lagrangian implementation unchanged.

The half structure is
`[0,1] x [-1,1] x [-0.5,0.5] mm`, with `u_x=0` on the symmetry plane `x=0`.
It uses Wang et al.'s compressible Neo-Hookean energy exactly.  The three
spatial RKPM modes are `NIRKPM`, `NSRKPM`, and `NSRKPMDEV`.

Example:

```bash
python wang_punch_updated_lagrangian_half/run_wang_punch_half_ul.py \
  --methods NIRKPM,NSRKPM,NSRKPMDEV \
  --levels 4 --pressures 80 --workers 3 \
  --boundary-enforcement penalty
```

`--workers 3` assigns the three methods to three independent processes.  Each
process keeps its small BLAS kernels single-threaded, while pressure values for
the same method and mesh stay sequential so load continuation is preserved.

`--levels 8,16,32` correspond to the paper's full-model node counts
`9x9x5`, `17x17x9`, and `33x33x17`; the half model retains only `x>=0`.

See `VALIDATION_REPORT_ZH.md` for the material/tangent tests and completed
half-model benchmark results.  Displacement and pressure contours are rendered
on the six deformed exterior surfaces.  Boundary nodes are projected to the
nearest integration layer before trilinear pressure interpolation, preventing
artificial extrapolation peaks; no point-cloud scatter is used.

Existing saved solutions can be replotted without repeating the nonlinear
solution:

```bash
python wang_punch_updated_lagrangian_half/run_wang_punch_half_ul.py \
  --replot-existing
```
