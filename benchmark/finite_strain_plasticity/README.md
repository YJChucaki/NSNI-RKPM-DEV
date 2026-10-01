# Finite-strain plasticity benchmark

This benchmark exercises the reference `P-F` assembler and committed-state
Newton solver with a background Gauss rule or direct nodal RKPM variants.
Both choices integrate the same affine field, so the example verifies the
material, assembly, continuation and restart interfaces. The real RKPM nodal
geometry and global tangent are covered separately by the test suite.

Run from the repository root:

```bash
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --case uniaxial --steps 20 --output-dir benchmark/finite_strain_plasticity/result
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --case shear --steps 20 --output-dir benchmark/finite_strain_plasticity/result
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --method NIRKPM --case nonproportional --steps 30 \
  --output-dir benchmark/finite_strain_plasticity/result
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --method NSRKPMDEV --case nonproportional --steps 30 \
  --output-dir benchmark/finite_strain_plasticity/result

# Restart from a committed checkpoint and continue to the final path.
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --method NIRKPM --case nonproportional \
  --restart benchmark/finite_strain_plasticity/result/nirkpm-nonproportional.npz \
  --final-path 1.0 --output-dir benchmark/finite_strain_plasticity/result/restarted
```

The same parameters can be supplied by a JSON object. Command-line values
override values from the file:

```json
{"method": "NIRKPM", "case": "shear", "steps": 20, "final_path": 1.0,
 "output_dir": "benchmark/finite_strain_plasticity/result"}
```

Set `--backend NUMBA` to use the compiled material-point and reference
assembly kernels. `--backend TAICHI` selects the optional Taichi material-point
kernel (CPU by default; CUDA is selected when constructing the material
directly). The same options apply to NIRKPM, NSRKPM and NSRKPMDEV; checkpoint
metadata records the backend so incompatible restarts cannot be mixed:

```bash
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --backend NUMBA --method NIRKPM --case nonproportional --steps 30 \
  --output-dir benchmark/finite_strain_plasticity/result/numba
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --backend NUMBA --method NSRKPMDEV --case nonproportional --steps 30 \
  --output-dir benchmark/finite_strain_plasticity/result/numba
```

Run it with `--config path/to/config.json`.

Each run writes an NPZ checkpoint and matching JSON metadata. Restarts verify
the method, case, material parameters and discretization signature, then
reconstruct deformation gradients and stress before continuing. The targeted
finite-strain suite runs in under one second on the development machine.

`NIRKPM` means direct nodal integration without Taylor stabilization.
`NSRKPM` and `NSRKPMDEV` add the `ns-subcell-v1` finite-strain plastic Taylor
channel. The Numba material-point/reference-assembly path is available through
`--backend NUMBA`; the Taichi material-point path is available through
`--backend TAICHI` (CPU validation is complete, CUDA still requires a suitable
driver). Plastic F-bar remains outside this benchmark.
