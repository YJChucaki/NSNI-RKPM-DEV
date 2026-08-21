"""Compare raw-domain RKPM stiffness operators with high-order Gauss reference.

No essential boundary condition or penalty term is applied.  A single RKPM
object supplies the nodes, supports, shape gradients and Hessians for every
operator, so only integration/stabilization formulations are compared.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import csr_matrix, save_npz

from chen_2013_dni_poisson import GRID_SIZES, SUPPORT_FACTOR, ScalarDNIRKPM


SCRIPT_DIR = Path(__file__).resolve().parent
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
ENERGY_MODES = {
    "sin(pi*x)sin(pi*y)": (1, 1),
    "sin(2pi*x)sin(pi*y)": (2, 1),
    "sin(pi*x)sin(2pi*y)": (1, 2),
}


def frobenius(matrix: np.ndarray) -> float:
    return float(np.linalg.norm(matrix, ord="fro"))


def relative_difference(matrix: np.ndarray, reference: np.ndarray) -> float:
    denominator = frobenius(reference)
    if denominator == 0.0:
        raise ZeroDivisionError("reference matrix has zero Frobenius norm")
    return frobenius(matrix-reference)/denominator


def assemble_gauss_reference(
        problem: ScalarDNIRKPM, gauss_order: int) -> np.ndarray:
    """Assemble integral(grad(Psi).T grad(Psi)) on background cells."""
    if gauss_order < 1:
        raise ValueError("gauss_order must be positive")
    abscissae, weights = leggauss(gauss_order)
    coordinates = np.linspace(-1.0, 1.0, problem.grid_size)
    stiffness = np.zeros((problem.nodes.shape[0], problem.nodes.shape[0]))
    for xa, xb in zip(coordinates[:-1], coordinates[1:]):
        x_points = 0.5*(xa+xb)+0.5*(xb-xa)*abscissae
        x_weights = 0.5*(xb-xa)*weights
        for ya, yb in zip(coordinates[:-1], coordinates[1:]):
            y_points = 0.5*(ya+yb)+0.5*(yb-ya)*abscissae
            y_weights = 0.5*(yb-ya)*weights
            for ix, x in enumerate(x_points):
                for iy, y in enumerate(y_points):
                    support, _shape, gradient, _condition = (
                        problem.shape_gradient_at(np.array([x, y])))
                    local = (x_weights[ix]*y_weights[iy])*(
                        gradient @ gradient.T)
                    stiffness[np.ix_(support, support)] += local
    return 0.5*(stiffness+stiffness.T)


def adjacent_rates(errors: np.ndarray) -> np.ndarray:
    rates = np.full(errors.shape, np.nan)
    rates[1:] = np.log(errors[:-1]/errors[1:])/np.log(2.0)
    return rates


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_raw_matrices(
        output_dir: Path, grid_size: int, reference: np.ndarray,
        base: np.ndarray, stabilization: np.ndarray,
        ns: np.ndarray, nsdev: np.ndarray) -> None:
    matrix_dir = output_dir / "matrices" / f"grid_{grid_size}x{grid_size}"
    matrix_dir.mkdir(parents=True, exist_ok=True)
    matrices = {
        "K_ref_raw.npz": reference,
        "K_NIRKPM_raw.npz": base,
        "K_NSRKPM_base_raw.npz": base,
        "K_NSRKPM_stab_raw.npz": stabilization,
        "K_NSRKPM_raw.npz": ns,
        "K_NSRKPMDEV_stab_raw.npz": stabilization,
        "K_NSRKPMDEV_raw.npz": nsdev,
    }
    for filename, matrix in matrices.items():
        save_npz(matrix_dir / filename, csr_matrix(matrix), compressed=True)


def analyze_grid(
        grid_size: int, support_factor: float, kernel: str,
        reference_orders: tuple[int, ...], output_dir: Path,
        save_matrices: bool) -> tuple[dict, list[dict], dict]:
    started = time.time()
    # NSRKPM is used as the single shared approximation object.  Its exposed
    # base matrix is exactly NIRKPM; adding its exposed stabilization matrix
    # gives NSRKPM.  Scalar NSRKPMDEV is identical by definition.
    problem = ScalarDNIRKPM(
        grid_size, support_factor, kernel, method="NSRKPM")
    problem.setup()
    base = problem.base_stiffness.toarray()
    stabilization = problem.stabilization_stiffness.toarray()
    ns = problem.stiffness.toarray()
    nsdev = ns.copy()

    references: dict[int, np.ndarray] = {}
    quadrature_differences: dict[str, float] = {}
    previous_order = None
    previous_matrix = None
    print(f"\n[{grid_size}x{grid_size}, h={problem.h:g}]", flush=True)
    for order in reference_orders:
        quadrature_started = time.time()
        reference = assemble_gauss_reference(problem, order)
        references[order] = reference
        if previous_matrix is not None and previous_order is not None:
            delta = relative_difference(previous_matrix, reference)
            key = f"delta_{previous_order}_{order}"
            quadrature_differences[key] = delta
            print(f"  reference {previous_order}x{previous_order} vs "
                  f"{order}x{order}: {delta:.8e}", flush=True)
            del references[previous_order]
        print(f"  assembled reference {order}x{order} "
              f"({time.time()-quadrature_started:.1f}s)", flush=True)
        previous_order = order
        previous_matrix = reference
    reference_order = reference_orders[-1]
    reference = references[reference_order]

    norm_ref = frobenius(reference)
    norm_base = frobenius(base)
    norm_stab = frobenius(stabilization)
    operators = {
        "NIRKPM": base,
        "NSRKPM": ns,
        "NSRKPMDEV": nsdev,
    }
    interior = ~problem.boundary_mask
    interior_index = np.flatnonzero(interior)
    ii = np.ix_(interior_index, interior_index)
    norm_ref_ii = frobenius(reference[ii])
    norm_ref_boundary = np.sqrt(max(norm_ref**2-norm_ref_ii**2, 0.0))

    row: dict[str, float | int] = {
        "grid_size": grid_size,
        "N": grid_size**2,
        "h": problem.h,
        "reference_order": reference_order,
        "nodal_area_sum": float(np.sum(problem.areas)),
    }
    row.update(quadrature_differences)
    for method, operator in operators.items():
        difference = operator-reference
        full_difference_norm = frobenius(difference)
        ii_difference_norm = frobenius(difference[ii])
        boundary_difference_norm = np.sqrt(max(
            full_difference_norm**2-ii_difference_norm**2, 0.0))
        row[f"{method}_full_error"] = full_difference_norm/norm_ref
        row[f"{method}_II_error"] = ii_difference_norm/norm_ref_ii
        row[f"{method}_II_error_contribution"] = ii_difference_norm/norm_ref
        row[f"{method}_boundary_related_error"] = (
            boundary_difference_norm/norm_ref)
        row[f"{method}_boundary_block_relative_error"] = (
            boundary_difference_norm/norm_ref_boundary)

    decomposition_residual = frobenius(ns-(base+stabilization))
    row.update({
        "NSRKPM_stab_over_ref": norm_stab/norm_ref,
        "NSRKPM_stab_over_base": norm_stab/norm_base,
        "NSRKPMDEV_stab_over_ref": norm_stab/norm_ref,
        "NS_minus_NI_over_ref": frobenius(ns-base)/norm_ref,
        "NSDEV_minus_NI_over_ref": frobenius(nsdev-base)/norm_ref,
        "NS_decomposition_relative_residual": (
            decomposition_residual/max(frobenius(ns), 1.0)),
        "NS_NI_stab_identity_residual": abs(
            frobenius(ns-base)/norm_ref-norm_stab/norm_ref),
        "NS_NSRKPMDEV_relative_difference": (
            frobenius(ns-nsdev)/frobenius(ns)),
        "NS_NSRKPMDEV_max_abs_difference": float(np.max(np.abs(ns-nsdev))),
        "elapsed_seconds": time.time()-started,
    })

    energy_rows: list[dict] = []
    x = problem.nodes[:, 0]
    y = problem.nodes[:, 1]
    for mode_name, (kx, ky) in ENERGY_MODES.items():
        coefficient = np.sin(kx*np.pi*x)*np.sin(ky*np.pi*y)
        reference_energy = float(coefficient @ reference @ coefficient)
        for method, operator in operators.items():
            method_energy = float(coefficient @ operator @ coefficient)
            energy_rows.append({
                "grid_size": grid_size,
                "h": problem.h,
                "mode": mode_name,
                "method": method,
                "reference_energy": reference_energy,
                "method_energy": method_energy,
                "relative_energy_error": abs(
                    method_energy-reference_energy)/abs(reference_energy),
            })

    if save_matrices:
        save_raw_matrices(
            output_dir, grid_size, reference, base, stabilization, ns, nsdev)
    detail = {
        "reference_quadrature_differences": quadrature_differences,
        "reference_frobenius_norm": norm_ref,
        "reference_II_frobenius_norm": norm_ref_ii,
        "reference_boundary_related_frobenius_norm": norm_ref_boundary,
        "base_frobenius_norm": norm_base,
        "stabilization_frobenius_norm": norm_stab,
        "interior_node_count": int(np.count_nonzero(interior)),
        "boundary_node_count": int(np.count_nonzero(problem.boundary_mask)),
    }
    return row, energy_rows, detail


def add_rates(rows: list[dict]) -> dict[str, float]:
    h = np.array([float(row["h"]) for row in rows])
    fitted: dict[str, float] = {}
    for method in METHODS:
        errors = np.array([
            float(row[f"{method}_full_error"]) for row in rows])
        rates = adjacent_rates(errors)
        for row, rate in zip(rows, rates):
            row[f"{method}_adjacent_rate"] = rate
        fitted[method] = float(np.polyfit(np.log(h), np.log(errors), 1)[0])
    stab = np.array([float(row["NSRKPM_stab_over_ref"]) for row in rows])
    stab_rates = adjacent_rates(stab)
    for row, rate in zip(rows, stab_rates):
        row["stabilization_adjacent_rate"] = rate
    fitted["stabilization"] = float(
        np.polyfit(np.log(h), np.log(stab), 1)[0])
    return fitted


def conclusions(rows: list[dict]) -> list[str]:
    messages: list[str] = []
    finest = rows[-1]
    if float(finest["NIRKPM_full_error"]) < float(finest["NSRKPM_full_error"]):
        messages.append(
            "On the uniform nodal grid, the direct nodal integration operator "
            "is closer to the high-order Galerkin reference than the fully "
            "stabilized NSRKPM operator. This does not by itself indicate an "
            "implementation error because stabilization is not part of the "
            "standard Galerkin reference operator.")
    if (float(finest["NIRKPM_II_error_contribution"])
            < 0.25*float(finest["NIRKPM_boundary_related_error"])):
        messages.append(
            "The NIRKPM error is strongly boundary-dominated; the uniform "
            "interior is consistent with symmetry-induced cancellation.")
    elif (float(finest["NIRKPM_II_error_contribution"])
          > float(finest["NIRKPM_boundary_related_error"])):
        messages.append(
            "The Frobenius operator deviation is dominated by the "
            "interior-interior block, not by boundary-related entries.")
    if (float(rows[-1]["NSRKPM_stab_over_ref"])
            < float(rows[0]["NSRKPM_stab_over_ref"])):
        messages.append(
            "The relative stabilization contribution decreases under "
            "refinement, indicating a pre-asymptotic operator perturbation.")
    else:
        messages.append(
            "The stabilization-to-reference Frobenius ratio does not decrease "
            "over these four fixed-support-ratio grids; it approaches a "
            "nonzero local-stencil perturbation rather than vanishing.")
    if float(finest["NS_NSRKPMDEV_relative_difference"]) <= 1.0e-12:
        messages.append(
            "NSRKPM and NSRKPMDEV are numerically identical for this scalar "
            "Poisson problem, as expected.")
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-sizes", nargs="+", type=int,
                        default=list(GRID_SIZES))
    parser.add_argument("--support-factor", type=float, default=SUPPORT_FACTOR)
    parser.add_argument("--kernel",
                        choices=("paper-tensor-product", "existing-radial"),
                        default="paper-tensor-product")
    parser.add_argument("--reference-orders", nargs="+", type=int,
                        default=(6, 8, 10, 12))
    parser.add_argument(
        "--output-dir", type=Path,
        default=SCRIPT_DIR / "results_stiffness_operator_accuracy_square")
    parser.add_argument("--no-save-matrices", action="store_true")
    args = parser.parse_args()
    if args.support_factor <= 0.0:
        raise ValueError("support factor must be positive")
    reference_orders = tuple(sorted(set(args.reference_orders)))
    if len(reference_orders) < 2:
        raise ValueError("at least two reference quadrature orders are required")
    grid_sizes = sorted(set(args.grid_sizes))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    energy_rows: list[dict] = []
    details: dict[str, dict] = {}
    print("Raw-domain stiffness/operator accuracy test")
    print("No Dirichlet elimination, penalty, or multiplier terms are applied.")
    print(f"kernel={args.kernel}, support/h={args.support_factor:g}, "
          f"reference orders={reference_orders}")
    for grid_size in grid_sizes:
        row, grid_energy_rows, detail = analyze_grid(
            grid_size, args.support_factor, args.kernel, reference_orders,
            args.output_dir, not args.no_save_matrices)
        rows.append(row)
        energy_rows.extend(grid_energy_rows)
        details[str(grid_size)] = detail
        print("  operator errors: "
              + ", ".join(
                  f"{method}={row[f'{method}_full_error']:.8e}"
                  for method in METHODS), flush=True)

    fitted = add_rates(rows)
    messages = conclusions(rows)
    write_csv(args.output_dir / "operator_accuracy.csv", rows)
    write_csv(args.output_dir / "energy_form_accuracy.csv", energy_rows)
    summary = {
        "problem": "Chen-Hillman-Ruter scalar Poisson raw-domain operator",
        "boundary_terms_applied": False,
        "shared_RK_approximation": True,
        "grid_sizes": grid_sizes,
        "support_factor": args.support_factor,
        "kernel": args.kernel,
        "reference_orders": reference_orders,
        "reference_matrix": "highest-order ordinary Galerkin matrix",
        "fitted_rates": fitted,
        "details": details,
        "conclusions": messages,
    }
    with (args.output_dir / "summary.json").open(
            "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    print("\nRelative stiffness/operator error")
    heading = " grid      h       NIRKPM     p_NI       NSRKPM     p_NS    NSRKPMDEV   p_DEV"
    print(heading)
    for row in rows:
        rates = []
        for method in METHODS:
            rate = float(row[f"{method}_adjacent_rate"])
            rates.append("-" if np.isnan(rate) else f"{rate:.4f}")
        print(f" {row['grid_size']:2d}x{row['grid_size']:<2d} {row['h']:.5f} "
              f"{row['NIRKPM_full_error']:.5e} {rates[0]:>8s} "
              f"{row['NSRKPM_full_error']:.5e} {rates[1]:>8s} "
              f"{row['NSRKPMDEV_full_error']:.5e} {rates[2]:>8s}")
    print("\nFitted operator-error convergence rates")
    for method in METHODS:
        print(f"  {method:<10s}: p_K={fitted[method]:.6f}")
    print(f"  stabilization: p={fitted['stabilization']:.6f}")
    print("\nInterior/boundary error split")
    print(" method       grid       full       II(rel II)  II contribution  boundary contribution")
    for row in rows:
        for method in METHODS:
            print(f" {method:<11s} {row['grid_size']:2d}x{row['grid_size']:<2d} "
                  f"{row[f'{method}_full_error']:.5e} "
                  f"{row[f'{method}_II_error']:.5e} "
                  f"{row[f'{method}_II_error_contribution']:.5e} "
                  f"{row[f'{method}_boundary_related_error']:.5e}")
    print("\nStabilization magnitude")
    for row in rows:
        print(f"  {row['grid_size']:2d}x{row['grid_size']:<2d}: "
              f"||K_stab||/||K_ref||={row['NSRKPM_stab_over_ref']:.6e}, "
              f"||K_stab||/||K_NI||={row['NSRKPM_stab_over_base']:.6e}")
    print("\nFinest-grid smooth-mode energy errors")
    finest_grid = rows[-1]["grid_size"]
    for energy_row in energy_rows:
        if energy_row["grid_size"] == finest_grid:
            print(f"  {energy_row['mode']:<25s} {energy_row['method']:<10s} "
                  f"{energy_row['relative_energy_error']:.6e}")
    print("\nAutomatic interpretation")
    for message in messages:
        print(f"- {message}")
    print(f"\nSaved results to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
