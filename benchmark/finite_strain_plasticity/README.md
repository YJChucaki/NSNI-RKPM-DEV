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

Run it with `--config path/to/config.json`.

Each run writes an NPZ checkpoint and matching JSON metadata. Restarts verify
the method, case, material parameters and discretization signature, then
reconstruct deformation gradients and stress before continuing. The targeted
finite-strain suite runs in under one second on the development machine.

`NIRKPM` means direct nodal integration without Taylor stabilization.
`NSRKPM` and `NSRKPMDEV` add the finite-strain plastic Taylor channel. F-bar
and compiled plasticity kernels remain outside this benchmark.
