"""Total-Lagrangian Neo-Hookean RKPM cantilever benchmark."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT.parent/"src"))

from approximation.meshfree import RKPM2D, RKPMOptions  # noqa: E402
from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from approximation.meshfree.nodal_cells import (  # noqa: E402
    clipped_voronoi_cells,
    mirrored_voronoi_particle_weights,
)
from assemble import TotalLagrangianRKPMAssembler  # noqa: E402
from core import ComputationalModel  # noqa: E402
from integration import NodalIntegrationData  # noqa: E402
from materials import NeoHookean  # noqa: E402
from solvers.constraints import NonlinearConstraintHandler
from solvers import (  # noqa: E402
    LoadSteppedNewtonSolver,
    NewtonOptions,
)
from assemble.elasticity import assemble_vector_load  # noqa: E402


LENGTH = 48.0
HALF_HEIGHT = 6.0
DEFAULT_LOAD = 1000.0
DEFAULT_YOUNG_MODULUS = 1.0e5
DEFAULT_POISSON_RATIO = 0.4999
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}


@dataclass(frozen=True)
class CantileverDiscretization:
    """Typed reference model and RKPM values for this benchmark."""

    model: ComputationalModel
    approximation: RkpmApproximationData
    spacing: float


def build_reference_problem(
        spacing: float,
        mesh_type: str,
        young_modulus: float,
        poisson_ratio: float):
    """Build the solver-neutral model and RKPM approximation."""
    perturbation = 0.0 if mesh_type == "uniform" else 0.25
    x = np.arange(0.0, LENGTH+0.5*spacing, spacing)
    y = np.arange(-HALF_HEIGHT, HALF_HEIGHT+0.5*spacing, spacing)
    grid = np.meshgrid(x, y, indexing="ij")
    nodes = np.column_stack([axis.ravel() for axis in grid])
    if perturbation:
        rng = np.random.default_rng(20260914)
        boundary = (
            np.isclose(nodes[:, 0], 0.0) | np.isclose(nodes[:, 0], LENGTH)
            | np.isclose(nodes[:, 1], -HALF_HEIGHT)
            | np.isclose(nodes[:, 1], HALF_HEIGHT))
        nodes[~boundary] += rng.uniform(
            -perturbation*spacing, perturbation*spacing,
            size=(np.count_nonzero(~boundary), 2))
    bounds = (0.0, LENGTH, -HALF_HEIGHT, HALF_HEIGHT)
    _, indices, volumes, first, second = clipped_voronoi_cells(
        nodes, bounds, (spacing, spacing))
    model = ComputationalModel(
        nodes=nodes,
        nodal_weights=mirrored_voronoi_particle_weights(nodes, bounds),
        integration_data=NodalIntegrationData(
            indices, volumes, first, second),
        metadata={
            "young_modulus": young_modulus,
            "poisson_ratio": poisson_ratio,
        },
    )
    approximation = RKPM2D(RKPMOptions(
        horizon=2.01*spacing, order=1)).evaluate(model)
    return CantileverDiscretization(model, approximation, spacing)


def boundary_nodes(discretization, x_coordinate: float) -> np.ndarray:
    tolerance = 1.0e-8*discretization.spacing
    nodes = discretization.model.nodes
    return np.flatnonzero(np.abs(nodes[:, 0]-x_coordinate) <= tolerance)


def build_direct_clamp_dofs(discretization) -> np.ndarray:
    """Return both coefficient DOFs at every particle on the left edge."""
    nodes = boundary_nodes(discretization, 0.0)
    dofs = np.empty(2*nodes.size, dtype=int)
    dofs[0::2] = 2*nodes
    dofs[1::2] = 2*nodes+1
    return dofs


def boundary_quadrature_weights(y_coordinates: np.ndarray) -> np.ndarray:
    """One-dimensional clipped Voronoi weights along the loaded edge."""
    order = np.argsort(y_coordinates)
    sorted_y = y_coordinates[order]
    faces = np.empty(sorted_y.size+1)
    faces[0] = -HALF_HEIGHT
    faces[-1] = HALF_HEIGHT
    faces[1:-1] = 0.5*(sorted_y[:-1]+sorted_y[1:])
    sorted_weights = np.diff(faces)
    weights = np.empty_like(sorted_weights)
    weights[order] = sorted_weights
    return weights


def build_end_traction(discretization, resultant: float):
    """Assemble the reference parabolic end shear into RKPM coefficients."""
    model = discretization.model
    approximation = discretization.approximation
    loaded_nodes = boundary_nodes(discretization, LENGTH)
    y = model.nodes[loaded_nodes, 1]
    weights = boundary_quadrature_weights(y)
    second_moment_area = 2.0*HALF_HEIGHT**3/3.0
    shear_traction = resultant/(2.0*second_moment_area)*(
        HALF_HEIGHT**2-y**2)
    raw_resultant = float(np.sum(shear_traction*weights))
    if abs(raw_resultant) <= np.finfo(float).eps:
        raise ValueError("discrete end-traction quadrature has zero resultant")
    # Preserve the analytical parabolic profile but normalize its discrete
    # quadrature so the applied resultant is exactly the requested P even on
    # a very coarse boundary discretization.
    shear_traction *= resultant/raw_resultant
    load_weights = np.zeros(model.number_of_nodes)
    load_values = np.zeros((model.number_of_nodes, 2))
    load_weights[loaded_nodes] = weights
    load_values[loaded_nodes, 1] = shear_traction
    external_force = assemble_vector_load(
        model.number_of_nodes, 2, approximation.supports, approximation.values,
        load_weights, load_values, loaded_nodes)
    return external_force, loaded_nodes, float(np.sum(shear_traction*weights))


def reconstruct_displacement(discretization, coefficients):
    approximation = discretization.approximation
    return np.asarray([
        shape @ coefficients[support]
        for support, shape in zip(
            approximation.supports, approximation.values)
    ])


def recover_cauchy_pressure(discretization, coefficients, material):
    """Recover compression-positive pressure ``-tr(sigma)/3`` at particles."""
    model = discretization.model
    approximation = discretization.approximation
    pressure = np.zeros(model.number_of_nodes)
    cauchy_stress = np.zeros((model.number_of_nodes, 3, 3))
    for node in model.integration_data.indices:
        support = approximation.supports[node]
        F2 = np.eye(2)+coefficients[support].T @ approximation.gradients[node]
        F = np.eye(3)
        F[:2, :2] = F2
        response = material.evaluate(F)
        sigma = F @ response.second_piola @ F.T/response.jacobian
        cauchy_stress[node] = sigma
        pressure[node] = -np.trace(sigma)/3.0
    return pressure, cauchy_stress


def write_history(path: Path, iterations):
    fields = [
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in iterations:
            writer.writerow({field: getattr(item, field) for field in fields})


def analyze_quadratic_convergence(iterations):
    """Analyze residual sequences using only accepted full Newton steps."""
    groups = defaultdict(list)
    for item in iterations:
        groups[item.load_step].append(item)
    reports = []
    for load_step, records in sorted(groups.items()):
        records.sort(key=lambda item: item.iteration)
        residuals = []
        for item in records:
            residuals.append(item.residual_norm)
            if item.step_length not in (0.0, 1.0):
                # A damped step breaks the standard local Newton order chain.
                residuals = [item.residual_norm]
        residuals = np.asarray(residuals, dtype=float)
        positive = residuals > 10.0*np.finfo(float).eps
        residuals = residuals[positive]
        # Discard iterations inside the floating-point/linear-solve residual
        # floor.  They no longer measure Newton convergence and otherwise turn
        # the reported order into a meaningless value near zero.
        if residuals.size >= 2:
            floor_start = None
            for index in range(1, residuals.size):
                if (residuals[index-1] < 1.0e-8*max(1.0, residuals[0])
                        and residuals[index] > 1.0e-2*residuals[index-1]):
                    floor_start = index
                    break
            if floor_start is not None:
                residuals = residuals[:floor_start]
        orders = []
        constants = []
        for index in range(2, residuals.size):
            denominator = np.log(residuals[index-1]/residuals[index-2])
            if abs(denominator) > 1.0e-14:
                orders.append(float(
                    np.log(residuals[index]/residuals[index-1])/denominator))
        for index in range(1, residuals.size):
            constants.append(float(residuals[index]/residuals[index-1]**2))
        asymptotic_order = float(orders[-1]) if orders else np.nan
        last_quadratic_constant = float(constants[-1]) if constants else np.nan
        # A three-residual order estimate needs two consecutive asymptotic
        # steps.  Many consistent-Newton sequences enter the asymptotic range
        # for only their final update before reaching the floating-point
        # residual floor.  In that case a strong final quadratic reduction is
        # reported separately instead of being mislabeled as non-quadratic.
        final_quadratic_reduction = bool(
            residuals.size >= 3
            and residuals[-1] < 1.0e-6*max(1.0, residuals[0])
            and np.isfinite(last_quadratic_constant)
            and last_quadratic_constant < 1.0)
        order_near_two = bool(
            np.isfinite(asymptotic_order) and 1.8 <= asymptotic_order <= 2.2)
        reports.append({
            "load_step": load_step,
            "load_factor": records[-1].load_factor,
            "residuals": residuals,
            "orders": np.asarray(orders),
            "quadratic_constants": np.asarray(constants),
            "asymptotic_order": asymptotic_order,
            "last_quadratic_constant": last_quadratic_constant,
            "order_near_two": order_near_two,
            "final_quadratic_reduction": final_quadratic_reduction,
            "quadratic_observed": order_near_two,
        })
    return reports


def write_quadratic_report(path: Path, reports):
    lines = [
        "Newton quadratic convergence check",
        "p_k = log(r_(k+1)/r_k) / log(r_k/r_(k-1))",
        "q_k = r_(k+1)/r_k^2",
        "Only uninterrupted full Newton steps are used.", ""]
    for report in reports:
        lines.extend([
            f"load_step = {report['load_step']}",
            f"load_factor = {report['load_factor']:.16e}",
            "residuals = " + ", ".join(
                f"{value:.16e}" for value in report["residuals"]),
            "orders = " + ", ".join(
                f"{value:.8f}" for value in report["orders"]),
            "quadratic_constants = " + ", ".join(
                f"{value:.16e}" for value in report["quadratic_constants"]),
            f"asymptotic_order = {report['asymptotic_order']:.8f}",
            f"last_quadratic_constant = {report['last_quadratic_constant']:.16e}",
            f"order_near_two = {report['order_near_two']}",
            f"final_quadratic_reduction = {report['final_quadratic_reduction']}",
            f"quadratic_observed = {report['quadratic_observed']}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def tangent_directional_error(
        assembler, fixed_dofs, coefficients, external_force,
        relative_steps=(1.0e-5, 3.0e-6, 1.0e-6, 3.0e-7, 1.0e-7)):
    """Check the reduced material+stabilization tangent on free DOFs."""
    vector = coefficients.ravel()
    free_dofs = np.setdiff1d(
        np.arange(vector.size), np.asarray(fixed_dofs, dtype=int),
        assume_unique=True)
    rng = np.random.default_rng(20260813)
    direction = rng.standard_normal(vector.size)
    direction[fixed_dofs] = 0.0
    direction /= np.linalg.norm(direction)
    base = assembler.assemble(
        coefficients, external_force=external_force, need_tangent=True)
    def total_residual(trial_vector):
        state = assembler.assemble(
            trial_vector.reshape(coefficients.shape),
            external_force=external_force, need_tangent=False)
        return state.residual

    tangent_action = base.tangent @ direction
    errors = []
    for relative_step in relative_steps:
        step = relative_step*max(1.0, np.linalg.norm(vector))
        finite_difference = (
            total_residual(vector+step*direction)
            - total_residual(vector-step*direction))/(2.0*step)
        error = float(
            np.linalg.norm((finite_difference-tangent_action)[free_dofs])
            / max(1.0, np.linalg.norm(tangent_action[free_dofs])))
        errors.append((relative_step, error))
    return min(errors, key=lambda item: item[1]), errors


def plot_displacement(discretization, displacement, output: Path, deformation_scale: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    physical = discretization.model.integration_data.active
    nodes = discretization.model.nodes[physical]
    values = displacement[physical]
    deformed = nodes+deformation_scale*values
    triangulation = mtri.Triangulation(deformed[:, 0], deformed[:, 1])
    magnitude = np.linalg.norm(values, axis=1)
    fields = [(values[:, 0], r"$u_x$"), (values[:, 1], r"$u_y$"), (magnitude, r"$|u|$")]
    figure, axes = plt.subplots(3, 1, figsize=(12, 8.5), constrained_layout=True)
    for axis, (field, title) in zip(axes, fields):
        contour = axis.tricontourf(triangulation, field, levels=31, cmap="viridis")
        axis.plot(nodes[:, 0], nodes[:, 1], color="0.75", linewidth=0.25, alpha=0.5)
        axis.set_aspect("equal")
        axis.set_title(f"{title} (deformation scale = {deformation_scale:g})")
        axis.set_xlabel("X")
        axis.set_ylabel("Y")
        figure.colorbar(contour, ax=axis, pad=0.015)
    figure.savefig(output, dpi=250)
    plt.close(figure)


def plot_residual_history(iterations, output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for item in iterations:
        groups[item.load_step].append(item)
    figure, axis = plt.subplots(figsize=(8, 5), constrained_layout=True)
    for load_step, records in sorted(groups.items()):
        records.sort(key=lambda item: item.iteration)
        axis.semilogy(
            [item.iteration for item in records],
            [max(item.residual_norm, np.finfo(float).tiny) for item in records],
            marker="o", markersize=3, label=f"step {load_step}")
    axis.set_xlabel("Newton iteration")
    axis.set_ylabel(r"$\|R\|_2$")
    axis.set_title("Neo-Hookean cantilever Newton residual")
    axis.grid(True, which="both", alpha=0.3)
    if len(groups) <= 12:
        axis.legend(ncol=2, fontsize=8)
    figure.savefig(output, dpi=250)
    plt.close(figure)


def plot_pressure(discretization, displacement, pressure, output, method, deformation_scale):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    physical = discretization.model.integration_data.active
    nodes = discretization.model.nodes[physical]
    deformed = nodes+deformation_scale*displacement[physical]
    triangulation = mtri.Triangulation(deformed[:, 0], deformed[:, 1])
    values = pressure[physical]
    limit = max(abs(float(np.min(values))), abs(float(np.max(values))), 1.0e-15)
    figure, axis = plt.subplots(figsize=(12, 3.8), constrained_layout=True)
    contour = axis.tricontourf(
        triangulation, values, levels=np.linspace(-limit, limit, 41),
        cmap="coolwarm", extend="both")
    axis.triplot(triangulation, color="0.65", linewidth=0.25, alpha=0.35)
    axis.set_aspect("equal")
    axis.set_xlabel("X")
    axis.set_ylabel("Y")
    axis.set_title(
        f"{method} Neo-Hookean Cauchy pressure, p=-tr(sigma)/3 "
        f"(deformation scale={deformation_scale:g})")
    figure.colorbar(contour, ax=axis, pad=0.015, label="pressure")
    figure.savefig(output, dpi=250)
    plt.close(figure)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--young-modulus", type=float, default=DEFAULT_YOUNG_MODULUS)
    parser.add_argument(
        "--poisson-ratio", type=float, default=0.3,
        help="compressible Poisson ratio (default: 0.3; must be < 0.5)")
    parser.add_argument("--load", type=float, default=DEFAULT_LOAD)
    parser.add_argument(
        "--method", choices=tuple(METHOD_MODES), default="NSRKPMDEV")
    parser.add_argument("--spacing", type=float, default=1.0)
    parser.add_argument("--mesh-type", choices=("uniform", "nonuniform"), default="uniform")
    parser.add_argument(
        "--load-steps", type=int, default=1,
        help="load steps (default: 1, chosen to expose the Newton residual sequence)")
    parser.add_argument(
        "--load-step-exponent", type=float, default=1.0,
        help="power-law load continuation exponent (default: 1; use >1 for small initial steps)")
    parser.add_argument(
        "--load-predictor", action="store_true",
        help="use a secant predictor between converged load steps")
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--residual-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--increment-tolerance", type=float, default=1.0e-11)
    parser.add_argument("--stabilization-scale", type=float, default=1.0)
    parser.add_argument(
        "--higher-tangent-step", type=float, default=1.0e-7,
        help="central-difference step for d(D_iso)/d(e) (default: 1e-7)")
    parser.add_argument("--deformation-scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR/"results")
    return parser


def main():
    arguments = argument_parser().parse_args()
    if arguments.spacing <= 0:
        raise ValueError("spacing must be positive")
    if not -1.0 < arguments.poisson_ratio < 0.5:
        raise ValueError(
            "Poisson ratio must satisfy -1 < nu < 0.5")
    start = time.time()
    discretization = build_reference_problem(
        arguments.spacing, arguments.mesh_type,
        arguments.young_modulus, arguments.poisson_ratio)
    material = NeoHookean.from_young_poisson(
        arguments.young_modulus, arguments.poisson_ratio)
    stabilization_mode, default_stabilization = METHOD_MODES[arguments.method]
    stabilization_scale = (
        0.0 if stabilization_mode == "none"
        else arguments.stabilization_scale*default_stabilization)
    assembler = TotalLagrangianRKPMAssembler(
        discretization.model, discretization.approximation, material,
        stabilization_scale=stabilization_scale,
        higher_tangent_step=arguments.higher_tangent_step,
        stabilization_mode=stabilization_mode)
    fixed_dofs = build_direct_clamp_dofs(discretization)
    external_force, loaded_nodes, integrated_load = build_end_traction(
        discretization, arguments.load)
    solver = LoadSteppedNewtonSolver(
        assembler,
        reference_external_force=external_force,
        constraints=NonlinearConstraintHandler(
            assembler.num_dofs,
            fixed_dofs=fixed_dofs,
        ),
        options=NewtonOptions(
        load_steps=arguments.load_steps,
        load_step_exponent=arguments.load_step_exponent,
        use_secant_predictor=arguments.load_predictor,
        maximum_iterations=arguments.max_iterations,
        residual_tolerance=arguments.residual_tolerance,
        increment_tolerance=arguments.increment_tolerance),
    )

    result = solver.solve()
    displacement = reconstruct_displacement(
        discretization, result.displacement_coefficients)
    pressure, cauchy_stress = recover_cauchy_pressure(
        discretization, result.displacement_coefficients, material)
    reports = analyze_quadratic_convergence(result.iterations)
    folder = arguments.output_root/(
        f"{arguments.method}-NeoHookean-cantilever-{arguments.mesh_type}"
        f"-h{arguments.spacing:g}-nu{arguments.poisson_ratio:g}"
        f"-P{arguments.load:g}-bc_direct")
    folder.mkdir(parents=True, exist_ok=True)
    physical = discretization.model.integration_data.active
    np.savetxt(folder/"nodes.txt", discretization.model.nodes[physical])
    np.savetxt(folder/"disp.txt", displacement[physical])
    np.savetxt(folder/"disp_coeff.txt", result.displacement_coefficients)
    np.savetxt(folder/"pressure.txt", pressure[physical])
    np.savetxt(folder/"cauchy_stress.txt", np.column_stack([
        cauchy_stress[physical, 0, 0],
        cauchy_stress[physical, 1, 1],
        cauchy_stress[physical, 2, 2],
        cauchy_stress[physical, 0, 1]]))
    write_history(folder/"newton_history.csv", result.iterations)
    write_quadratic_report(folder/"quadratic_convergence.txt", reports)
    plot_displacement(
        discretization, displacement, folder/"displacement_contours.png",
        arguments.deformation_scale)
    plot_residual_history(
        result.iterations, folder/"newton_residual_history.png")
    plot_pressure(
        discretization, displacement, pressure, folder/"pressure_contour.png",
        arguments.method, arguments.deformation_scale)

    final_state = assembler.assemble(
        result.displacement_coefficients,
        external_force=external_force,
        need_tangent=False)
    best_tangent_check, tangent_checks = tangent_directional_error(
        assembler, fixed_dofs, result.displacement_coefficients,
        external_force)
    tangent_step, tangent_error = best_tangent_check
    tip_nodes = loaded_nodes
    tip_vertical = float(np.mean(displacement[tip_nodes, 1]))
    left_nodes = boundary_nodes(discretization, 0.0)
    clamp_error = float(np.max(np.abs(displacement[left_nodes])))
    quadratic_steps = sum(report["quadratic_observed"] for report in reports)
    rapid_final_steps = sum(
        report["final_quadratic_reduction"] for report in reports)
    summary = {
        "young_modulus": arguments.young_modulus,
        "method": arguments.method,
        "stabilization_mode": stabilization_mode,
        "stabilization_scale": stabilization_scale,
        "poisson_ratio": arguments.poisson_ratio,
        "shear_modulus": material.shear_modulus,
        "bulk_modulus": material.bulk_modulus,
        "resultant_load_requested": arguments.load,
        "resultant_load_integrated": integrated_load,
        "spacing": arguments.spacing,
        "mesh_type": arguments.mesh_type,
        "physical_nodes": int(np.count_nonzero(physical)),
        "coefficient_nodes": discretization.model.number_of_nodes,
        "load_steps": arguments.load_steps,
        "load_step_exponent": arguments.load_step_exponent,
        "load_predictor": arguments.load_predictor,
        "boundary_enforcement": "direct coefficient elimination",
        "reconstructed_clamp_error": clamp_error,
        "newton_iterations_recorded": len(result.iterations),
        "quadratic_steps_observed": quadratic_steps,
        "rapid_final_reduction_steps": rapid_final_steps,
        "minimum_jacobian": final_state.minimum_jacobian,
        "global_tangent_directional_error": tangent_error,
        "global_tangent_best_fd_relative_step": tangent_step,
        "global_tangent_fd_step_scan": ", ".join(
            f"{step:.1e}:{error:.6e}" for step, error in tangent_checks),
        "tip_mean_vertical_displacement": tip_vertical,
        "maximum_displacement_magnitude": float(np.max(np.linalg.norm(displacement[physical], axis=1))),
        "minimum_pressure": float(np.min(pressure[physical])),
        "maximum_pressure": float(np.max(pressure[physical])),
        "elapsed_seconds": time.time()-start,
    }
    with (folder/"run_summary.txt").open("w", encoding="utf-8") as stream:
        for key, value in summary.items():
            stream.write(f"{key} = {value}\n")

    print(f"Results: {folder}")
    print(f"Integrated end load: {integrated_load:.12e}")
    print(f"Mean vertical tip displacement: {tip_vertical:.12e}")
    print(f"Minimum J: {final_state.minimum_jacobian:.12e}")
    print(f"Global tangent directional error: {tangent_error:.12e}")
    print(f"Load steps showing asymptotic order near 2: {quadratic_steps}/{len(reports)}")
    print(f"Load steps with rapid final quadratic-form reduction: {rapid_final_steps}/{len(reports)}")
    for report in reports:
        print(
            f"  step {report['load_step']:2d}: "
            f"p_asym={report['asymptotic_order']:.6f}, "
            f"q_last={report['last_quadratic_constant']:.3e}, "
            f"quadratic={report['quadratic_observed']}")


if __name__ == "__main__":
    main()
