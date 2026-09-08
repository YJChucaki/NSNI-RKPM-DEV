# Computational mechanics benchmarks

This directory contains executable verification cases, convergence studies,
reference results and case-specific post-processing scripts.  Reusable
implementations belong in the repository-level `src/` directory.

Each benchmark directory owns its input parameters and generated results.
Cross-benchmark imports should be limited to compatibility code; shared
algorithms must be moved into `src/`.

The `sin-cos` case is organized into five directories: `main/` (solvers and
tests), `plot/` (case-specific visualization), `result/` (numeric and image
outputs), `msh/` (Gmsh assets), and `generate_mesh/` (the Gmsh API generator).

The full 3-D punch case follows the same layout. Its canonical solver is
`punch_updated_lagrangian_full/main/run_punch.py`; plotting and summaries live
under `punch_updated_lagrangian_full/plot/` and consume only the new result
schema.

The 2-D updated-Lagrangian Cook case now uses the same layout. Its canonical
solver is `cook_membrane_updated_lagrangian/main/run_cook_membrane.py`; Gmsh
inputs, post-processing and new results are isolated in `msh/`, `plot/` and
`result/`. The active solver uses only typed `src` APIs.

## Cases

- Small deformation and approximation verification: `sin-cos`, `cantilever`,
  `driven-cavity`, `patch-test`, `shape-function-consistency`,
  `incompressible-block-3d`, `chen-2013-dni-poisson`, `complete-polynomial`,
  `polynomial-integration-accuracy`.
- Total Lagrangian: `cantilever_hyperelastic`, `cook_membrane_hyperelastic`,
  `punch_hyperelastic`.
- Updated Lagrangian: `cook_membrane_updated_lagrangian`,
  `punch_updated_lagrangian_full`, `twist_updated_lagrangian`.

Run commands from the repository root, for example:

```bash
venv/bin/python benchmark/punch_updated_lagrangian_full/main/run_punch.py
venv/bin/python benchmark/cook_membrane_updated_lagrangian/main/run_cook_membrane.py
```

The active methods, meshes, load path and solver controls are defined in each
runner's `CASE DEFINITION` block before execution.
