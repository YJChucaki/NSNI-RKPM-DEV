# Wang punch result status

## Implemented and verified

- Wang total PK2 stress and material tangent match their closed-form formula.
- NSRKPMDEV uses the two-dimensional program's isochoric PK2 channel extended
  to 3-D, `mu J^(-2/3) [I-I1 C^(-1)/3]`, rather than `dev(S)` or a deviatoric
  Cauchy stress. The equilibrium equation still uses the exact Wang stress.
- The isochoric stabilization tangent matches a centered finite difference.
- Global residual/tangent directional checks give relative errors between
  approximately `2e-9` and `5e-9` for NIRKPM, NSRKPM, and NSRKPMDEV channels.
- The no-ghost 9 x 9 x 5 geometry contains exactly 405 nodes. Its maximum
  RKPM moment condition number is approximately 185 and constant/linear/
  gradient reproduction errors are around machine precision.
- The loaded patch integrates to exactly 1 mm2; therefore 80 MPa integrates
  to 80 N downward.
- Mixed essential conditions are imposed only by a penalty on reconstructed
  boundary displacement. No ghost nodes or direct coefficient constraints
  are present.

## Formal benchmark results

Verified no-ghost, penalty-boundary results are stored under `formal/`. The
completed set includes all three methods on 9 x 9 x 5 at 80 MPa, NSRKPM on
17 x 17 x 9 at 80 MPa, and the four NSRKPM pressure levels on 9 x 9 x 5.
See `formal/TEST_REPORT_ZH.md` and `formal/completed_results.csv`.

The full 9/17/33 sweep for every method and pressure is not complete. Figure
28 values 21%, 42%, 58%, and 69% are included only as visually estimated
reference lines, not as exact numerical data. Earlier results produced before
ghost-node removal or with the discarded `dev(S)` channel are not included.
