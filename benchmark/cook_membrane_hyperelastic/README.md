# Hyperelastic Cook membrane benchmark

This example implements the plane-strain Cook membrane variant specified in
`cook_membrane_hyperelastic_benchmark.tex`.

## Fixed benchmark definition

- Geometry: `A=(0,0)`, `B=(48,44)`, `C=(48,60)`, `D=(0,44)` mm.
- Left edge: both displacement components fixed.
- Right edge: upward reference dead traction `6.25 N/mm` over 16 mm, giving a
  total vertical force of `100 N` for unit thickness.
- Material: decoupled Neo-Hookean with `mu=80.1938 MPa` and
  `kappa=400942 MPa`.
- Volumetric energy:
  `U(J)=kappa/2 * [0.5*(J^2-1)-ln(J)]`.
- Plane strain uses the full three-dimensional invariant with `F33=1`.
- Reference response: vertical displacement at `C`, `uy(C)=6.9253 mm`.

The volumetric energy is intentionally implemented by `ElguedjNeoHookean` and
is not interchangeable with the logarithmic-squared volumetric energy of the
existing cantilever example.

## Run

Quick coarse run:

```bash
python3 benchmark/cook_membrane_hyperelastic/run_cook_membrane.py --resolutions 4
```

Default `8x8` run using deviatoric/isochoric stabilization:

```bash
python3 benchmark/cook_membrane_hyperelastic/run_cook_membrane.py
```

The default essential-boundary treatment is a penalty applied to the
reconstructed left-edge displacement. The default penalty parameter is
`1e4*kappa`; use `--boundary-enforcement direct` only when direct coefficient
elimination is specifically required.

Mesh convergence study:

```bash
python3 benchmark/cook_membrane_hyperelastic/run_cook_membrane.py \
  --resolutions 4,8,16,32 --method NSRKPMDEV
```

The three available methods are `NIRKPM`, `NSRKPM`, and `NSRKPMDEV`.

## Outputs

Each case writes:

- `nodes.txt`, `disp_coeff.txt`, and reconstructed `disp.txt`;
- `jacobian.txt`, `pressure.txt`, and `cauchy_stress.txt`;
- `newton_history.csv`;
- `displacement_contours.png` and `pressure_contour.png` on the deformed body;
- `run_summary.txt`, including `uy(C)`, its reference error, integrated load,
  minimum `J`, and RKPM reproduction diagnostics.

When several resolutions are requested, the runner also writes a convergence
CSV and `METHOD-Cook-convergence.png` in the output root.

The continuation driver is adaptive. `--load-steps` and
`--load-step-exponent` define its initial increment; a failed Newton step is
bisected automatically, while successful steps allow the increment to grow.
This is important for the benchmark ratio `kappa/mu`, which is approximately
5000 and can make the first load increment much harder than later increments.
