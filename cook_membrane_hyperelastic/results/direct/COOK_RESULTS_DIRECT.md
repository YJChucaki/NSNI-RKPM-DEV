# Cook membrane results — direct coefficient constraints

## Setup

- Method: `NSRKPMDEV` (isochoric/deviatoric stabilization, scale 1.0).
- Essential boundary: left-edge particle displacement coefficients are set to
  zero and eliminated directly; no multiplier or penalty is used.
- Right-edge reference dead traction: `6.25 N/mm`.
- Integrated vertical load: `100 N`.
- Material: `mu=80.1938 MPa`, `kappa=400942 MPa`.
- Reference tip displacement: `uy(C)=6.9253 mm`.
- Nonlinear tolerance used for this study: relative residual `1e-6`.

## Four-level, three-method convergence

| Method | Resolution | DOFs | `uy(C)` [mm] | Relative error |
| --- | ---: | ---: | ---: | ---: |
| NIRKPM | 4x4 | 50 | 6.708311 | 3.1333% |
| NIRKPM | 6x6 | 98 | 6.752190 | 2.4997% |
| NIRKPM | 8x8 | 162 | 6.805214 | 1.7340% |
| NIRKPM | 10x10 | 242 | 6.845620 | 1.1506% |
| NSRKPM | 4x4 | 50 | 4.792252 | 30.8008% |
| NSRKPM | 6x6 | 98 | 5.589012 | 19.2957% |
| NSRKPM | 8x8 | 162 | 6.023735 | 13.0184% |
| NSRKPM | 10x10 | 242 | 6.242654 | 9.8573% |
| NSRKPMDEV | 4x4 | 50 | 6.614938 | 4.4816% |
| NSRKPMDEV | 6x6 | 98 | 6.754642 | 2.4643% |
| NSRKPMDEV | 8x8 | 162 | 6.806837 | 1.7106% |
| NSRKPMDEV | 10x10 | 242 | 6.835151 | 1.3017% |

NIRKPM and NSRKPMDEV approach the reference response rapidly. NSRKPM uses the
complete material tensor in the Taylor stabilization and remains substantially
too stiff on all four levels, showing the expected near-incompressible
volumetric-locking trend. Because RKPM shape functions are not
Kronecker interpolants, directly eliminating boundary particle coefficients
does not make the reconstructed displacement exactly zero on the left edge;
the measured reconstructed clamp error is therefore reported explicitly.

## Files

- `Cook-method-convergence-comparison.csv`: unified machine-readable table.
- `Cook-method-convergence-comparison.png`: three-method comparison.
- Each `traction6.25` case folder contains displacement and pressure contours,
  nodal fields, Cauchy stress, Jacobian, Newton history, and `run_summary.txt`.

Folders ending in `traction100` are superseded trial results produced before
the benchmark traction was corrected from `100 N/mm` to `6.25 N/mm`; they are
not part of the convergence table above.
