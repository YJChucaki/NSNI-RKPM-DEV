# Cook membrane results — penalty boundary constraints

## Setup

- Left boundary: penalty on reconstructed RKPM displacement, `ux=uy=0`.
- Penalty parameter: `1e4*kappa = 4.00942e9`.
- Right dead traction: `6.25 N/mm`; integrated vertical load: `100 N`.
- Material: `mu=80.1938 MPa`, `kappa=400942 MPa`.
- Reference response: `uy(C)=6.9253 mm`.
- Levels: `4x4`, `8x8`, `16x16`, `32x32`.

## Convergence

| Method | 4x4 | 8x8 | 16x16 | 32x32 | 32x32 error |
| --- | ---: | ---: | ---: | ---: | ---: |
| NIRKPM | 5.990374 | 6.470019 | 6.746010 | 6.855965 | 1.0012% |
| NSRKPM | 4.222801 | 5.757924 | 6.407777 | 6.687867 | 3.4285% |
| NSRKPMDEV | 5.846014 | 6.478063 | 6.730983 | 6.841439 | 1.2109% |

Values are vertical tip displacements `uy(C)` in mm. NIRKPM and NSRKPMDEV
approach the reference closely. Full-material NSRKPM remains stiffer because
its stabilization includes the near-incompressible volumetric channel.

At 32x32, the maximum reconstructed clamp errors are `1.34e-8 mm` (NIRKPM),
`3.26e-8 mm` (NSRKPM), and `1.46e-8 mm` (NSRKPMDEV), confirming that the
chosen penalty parameter enforces the physical boundary to the intended
tolerance.

## Outputs

- `Cook-method-convergence-comparison.csv`: unified four-level data.
- `Cook-method-convergence-comparison.png`: three-method convergence plot.
- Each case folder contains displacement and pressure contours without mesh
  lines or coordinate axes, plus nodal fields, Newton history and a run summary.
