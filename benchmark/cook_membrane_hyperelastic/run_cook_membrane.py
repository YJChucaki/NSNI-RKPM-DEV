"""Nearly incompressible hyperelastic Cook membrane RKPM benchmark.

The benchmark follows the Elguedj--Bazilevs--Calo--Hughes variant documented
in ``cook_membrane_hyperelastic_benchmark.tex``: plane strain, unit thickness,
mu=80.1938 MPa, kappa=400942 MPa, and a 6.25 N/mm upward dead traction.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from scipy.sparse import coo_matrix

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(ROOT.parent/"src"))

from approximation.meshfree import RKPM2D, RKPMOptions  # noqa: E402
from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from approximation.meshfree.nodal_cells import polygon_moments  # noqa: E402
from assemble import TotalLagrangianRKPMAssembler  # noqa: E402
from core import ComputationalModel  # noqa: E402
from integration import NodalIntegrationData  # noqa: E402
from materials import ElguedjNeoHookean  # noqa: E402
from solvers.constraints import NonlinearConstraintHandler
from solvers import (  # noqa: E402
    LoadSteppedNewtonSolver,
    NewtonOptions,
    PenaltyConstraints,
)
from assemble.elasticity import assemble_vector_load  # noqa: E402


MU = 80.1938
KAPPA = 400942.0
TRACTION = 6.25
REFERENCE_TIP_DISPLACEMENT = 6.9253
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}


def map_reference_coordinates(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    """Map the unit square to A(0,0), B(48,44), C(48,60), D(0,44)."""
    return np.column_stack((48.0*xi, 44.0*xi+44.0*eta-28.0*xi*eta))


@dataclass(frozen=True)
class CookMembraneDiscretization:
    """Typed Cook membrane model and its nodal RKPM evaluation."""

    nx: int
    ny: int
    model: ComputationalModel
    approximation: RkpmApproximationData

    def grid_node(self, i: int, j: int) -> int:
        return i*(self.ny+1)+j


def build_discretization(
        nx: int, ny: int,
        horizon_factor: float = 2.5) -> CookMembraneDiscretization:
    """Build the trapezoidal reference domain without solver-owned state."""
    if nx < 2 or ny < 2:
        raise ValueError("nx and ny must both be at least 2")
    if horizon_factor <= 0:
        raise ValueError("horizon_factor must be positive")
    dx = 48.0/nx
    dy = 44.0/ny
    horizon = horizon_factor*max(dx, dy)
    xi_grid, eta_grid = np.meshgrid(
        np.linspace(0.0, 1.0, nx+1),
        np.linspace(0.0, 1.0, ny+1), indexing="ij")
    parametric_nodes = np.column_stack((xi_grid.ravel(), eta_grid.ravel()))
    nodes = map_reference_coordinates(
        parametric_nodes[:, 0], parametric_nodes[:, 1])
    count = nodes.shape[0]
    volumes = np.zeros(count)
    first_moments = np.zeros((count, 2))
    second_moments = np.zeros((count, 2, 2))
    for node, (xi, eta) in enumerate(parametric_nodes):
        xi0 = max(0.0, xi-0.5/nx)
        xi1 = min(1.0, xi+0.5/nx)
        eta0 = max(0.0, eta-0.5/ny)
        eta1 = min(1.0, eta+0.5/ny)
        corners = np.array([
            [xi0, eta0], [xi1, eta0],
            [xi1, eta1], [xi0, eta1],
        ])
        polygon = map_reference_coordinates(corners[:, 0], corners[:, 1])
        area, first, second = polygon_moments(polygon, nodes[node])
        if area <= 0.0:
            raise ValueError(f"invalid Cook membrane nodal cell at {node}")
        volumes[node] = area
        first_moments[node] = first
        second_moments[node] = second
    integration = NodalIntegrationData(
        np.arange(count), volumes, first_moments, second_moments)
    model = ComputationalModel(
        nodes=nodes,
        nodal_weights=volumes,
        integration_data=integration,
    )
    approximation = RKPM2D(RKPMOptions(
        horizon=horizon, order=1)).evaluate(model)
    return CookMembraneDiscretization(nx, ny, model, approximation)


def boundary_nodes(problem: CookMembraneDiscretization, side: str) -> np.ndarray:
    if side == "left":
        return np.array([problem.grid_node(0, j) for j in range(problem.ny+1)])
    if side == "right":
        return np.array([
            problem.grid_node(problem.nx, j) for j in range(problem.ny+1)])
    raise ValueError("side must be left or right")


def build_clamp_dofs(problem: CookMembraneDiscretization) -> np.ndarray:
    nodes = boundary_nodes(problem, "left")
    dofs = np.empty(2*nodes.size, dtype=int)
    dofs[0::2] = 2*nodes
    dofs[1::2] = 2*nodes+1
    return dofs


def build_clamp_penalty_constraints(
        problem: CookMembraneDiscretization,
        penalty_parameter: float) -> PenaltyConstraints:
    """Penalize reconstructed ``ux=uy=0`` at all left-boundary particles."""
    nodes = boundary_nodes(problem, "left")
    rows, columns, values = [], [], []
    for boundary_index, node in enumerate(nodes):
        support = problem.approximation.supports[node]
        shape = problem.approximation.values[node]
        for component in range(2):
            row = 2*boundary_index+component
            rows.extend([row]*support.size)
            columns.extend((2*support+component).tolist())
            values.extend(shape.tolist())
    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(2*nodes.size, 2*problem.model.number_of_nodes)).tocsr()
    return PenaltyConstraints(
        matrix=matrix,
        values=np.zeros(matrix.shape[0]),
        penalty_parameter=penalty_parameter)


def build_right_traction(problem: CookMembraneDiscretization, traction: float):
    loaded = boundary_nodes(problem, "right")
    coordinates = problem.model.nodes[loaded, 1]
    faces = np.empty(coordinates.size+1)
    faces[0], faces[-1] = 44.0, 60.0
    faces[1:-1] = 0.5*(coordinates[:-1]+coordinates[1:])
    weights = np.diff(faces)
    load_weights = np.zeros(problem.model.number_of_nodes)
    load_values = np.zeros((problem.model.number_of_nodes, 2))
    load_weights[loaded] = weights
    load_values[loaded, 1] = traction
    external = assemble_vector_load(
        problem.model.number_of_nodes, 2,
        problem.approximation.supports, problem.approximation.values,
        load_weights, load_values, loaded)
    return external, loaded, float(traction*np.sum(weights))


def reconstruct_displacement(problem, coefficients):
    return np.asarray([
        shape @ coefficients[support]
        for support, shape in zip(
            problem.approximation.supports, problem.approximation.values)
    ])


def recover_fields(problem, coefficients, material):
    count = problem.model.number_of_nodes
    jacobian = np.zeros(count)
    pressure = np.zeros(count)
    cauchy = np.zeros((count, 3, 3))
    for node in problem.model.integration_data.indices:
        support = problem.approximation.supports[node]
        F2 = np.eye(2)+coefficients[support].T @ problem.approximation.gradients[node]
        F = np.eye(3)
        F[:2, :2] = F2
        response = material.evaluate(F)
        sigma = F @ response.second_piola @ F.T/response.jacobian
        jacobian[node] = response.jacobian
        cauchy[node] = sigma
        pressure[node] = -np.trace(sigma)/3.0
    return jacobian, pressure, cauchy


def write_history(path: Path, iterations) -> None:
    fields = [
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in iterations:
            writer.writerow({field: getattr(item, field) for field in fields})


def triangulation_for(problem, coordinates):
    triangles = []
    for i in range(problem.nx):
        for j in range(problem.ny):
            n00 = problem.grid_node(i, j)
            n10 = problem.grid_node(i+1, j)
            n11 = problem.grid_node(i+1, j+1)
            n01 = problem.grid_node(i, j+1)
            triangles.extend(((n00, n10, n11), (n00, n11, n01)))
    return mtri.Triangulation(
        coordinates[:, 0], coordinates[:, 1], np.asarray(triangles))


def plot_displacement(problem, displacement, output: Path) -> None:
    current = problem.model.nodes+displacement
    triangulation = triangulation_for(problem, current)
    magnitude = np.linalg.norm(displacement, axis=1)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    fields = ((displacement[:, 0], "$u_x$ [mm]"),
              (displacement[:, 1], "$u_y$ [mm]"),
              (magnitude, "$|u|$ [mm]"))
    for axis, (values, label) in zip(axes, fields):
        contour = axis.tricontourf(triangulation, values, levels=31, cmap="viridis")
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(label)
        figure.colorbar(contour, ax=axis, label=label)
    figure.suptitle("Cook membrane displacement on the deformed configuration")
    figure.savefig(output, dpi=220)
    plt.close(figure)


def plot_pressure(problem, displacement, pressure, output: Path) -> None:
    current = problem.model.nodes+displacement
    triangulation = triangulation_for(problem, current)
    figure, axis = plt.subplots(figsize=(8, 6), constrained_layout=True)
    contour = axis.tricontourf(triangulation, pressure, levels=31, cmap="coolwarm")
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.set_title("Cook membrane Cauchy pressure on the deformed configuration")
    figure.colorbar(contour, ax=axis, label="p = -tr(sigma)/3 [MPa]")
    figure.savefig(output, dpi=220)
    plt.close(figure)


def plot_convergence(summaries: list[dict], method: str, output: Path) -> None:
    resolutions = np.array([item["nx"] for item in summaries], dtype=float)
    tip = np.array([item["tip_vertical_displacement_mm"] for item in summaries])
    error = np.array([item["tip_relative_error_percent"] for item in summaries])
    order = np.argsort(resolutions)
    resolutions, tip, error = resolutions[order], tip[order], error[order]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    axes[0].plot(resolutions, tip, "o-", label=method)
    axes[0].axhline(
        REFERENCE_TIP_DISPLACEMENT, color="black", linestyle="--",
        label=f"reference {REFERENCE_TIP_DISPLACEMENT:g} mm")
    axes[0].set_xlabel("structured resolution $n_x=n_y$")
    axes[0].set_ylabel("$u_y(C)$ [mm]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].loglog(resolutions, error, "o-", label=method)
    axes[1].set_xlabel("structured resolution $n_x=n_y$")
    axes[1].set_ylabel("relative error in $u_y(C)$ [%]")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()
    figure.suptitle("Cook membrane mesh convergence (direct coefficient constraints)")
    figure.savefig(output, dpi=220)
    plt.close(figure)


def solve_with_adaptive_load_steps(
        assembler, external_force, fixed_dofs, penalty_constraints, arguments):
    """Advance to full load, bisecting increments that Newton cannot accept."""
    displacement = np.zeros((assembler.num_nodes, assembler.dimension))
    history = []
    factor = 0.0
    previous_factor = None
    previous_displacement = None
    increment = (1.0/arguments.load_steps)**arguments.load_step_exponent
    accepted_step = 0
    rejected_steps = 0
    while factor < 1.0-1.0e-14:
        target = min(1.0, factor+increment)
        initial = displacement
        if previous_displacement is not None and factor > previous_factor:
            ratio = (target-factor)/(factor-previous_factor)
            initial = displacement+ratio*(displacement-previous_displacement)
        local_solver = LoadSteppedNewtonSolver(
            assembler,
            reference_external_force=target*external_force,
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed_dofs,
                penalty_constraints=penalty_constraints,
            ),
            options=NewtonOptions(
                load_steps=1,
                maximum_iterations=arguments.max_iterations,
                residual_tolerance=arguments.residual_tolerance,
                increment_tolerance=arguments.increment_tolerance),
        )
        try:
            result = local_solver.solve(initial_coefficients=initial)
        except RuntimeError:
            increment *= 0.5
            rejected_steps += 1
            if increment < arguments.minimum_load_increment:
                raise RuntimeError(
                    "adaptive Cook membrane continuation reached the minimum "
                    f"load increment at factor {factor:.12g}")
            print(
                f"  rejected target lambda={target:.8f}; "
                f"retry increment={increment:.3e}", flush=True)
            continue
        accepted_step += 1
        previous_factor = factor
        previous_displacement = displacement.copy()
        displacement = result.displacement_coefficients
        for item in result.iterations:
            history.append(replace(
                item, load_step=accepted_step, load_factor=target))
        factor = target
        print(
            f"  accepted load step {accepted_step}: lambda={factor:.8f}, "
            f"Newton records={len(result.iterations)}", flush=True)
        increment = min(
            arguments.maximum_load_increment,
            increment*arguments.load_increment_growth)
    return displacement, tuple(history), accepted_step, rejected_steps


def solve_case(arguments, nx: int, ny: int) -> dict:
    start = time.time()
    problem = build_discretization(nx, ny, arguments.horizon_factor)
    material = ElguedjNeoHookean(MU, KAPPA)
    mode, default_scale = METHOD_MODES[arguments.method]
    scale = 0.0 if mode == "none" else arguments.stabilization_scale*default_scale
    assembler = TotalLagrangianRKPMAssembler(
        problem.model, problem.approximation, material,
        stabilization_scale=scale,
        higher_tangent_step=arguments.higher_tangent_step,
        stabilization_mode=mode)
    if arguments.boundary_enforcement == "direct":
        fixed_dofs = build_clamp_dofs(problem)
        penalty_constraints = None
        boundary_description = "direct coefficient elimination"
        penalty_parameter = 0.0
    else:
        fixed_dofs = np.empty(0, dtype=int)
        penalty_parameter = arguments.penalty_factor*KAPPA
        penalty_constraints = build_clamp_penalty_constraints(
            problem, penalty_parameter)
        boundary_description = "penalty on reconstructed boundary displacement"
    external, loaded_nodes, integrated_load = build_right_traction(
        problem, arguments.traction)
    coefficients, iterations, accepted_steps, rejected_steps = (
        solve_with_adaptive_load_steps(
            assembler, external, fixed_dofs, penalty_constraints, arguments))
    displacement = reconstruct_displacement(problem, coefficients)
    jacobian, pressure, cauchy = recover_fields(
        problem, coefficients, material)
    tip_node = problem.grid_node(problem.nx, problem.ny)
    tip_vertical = float(displacement[tip_node, 1])
    relative_error = abs(tip_vertical-REFERENCE_TIP_DISPLACEMENT)/(
        REFERENCE_TIP_DISPLACEMENT)*100.0
    final_state = assembler.assemble(
        coefficients, external_force=external,
        need_tangent=False)
    left = boundary_nodes(problem, "left")
    reconstructed_clamp_error = float(np.max(np.abs(displacement[left])))

    folder = arguments.output_root/(
        f"{arguments.method}-Cook-{nx}x{ny}-traction{arguments.traction:g}")
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder/"nodes.txt", problem.model.nodes)
    np.savetxt(folder/"disp_coeff.txt", coefficients)
    np.savetxt(folder/"disp.txt", displacement)
    np.savetxt(folder/"jacobian.txt", jacobian)
    np.savetxt(folder/"pressure.txt", pressure)
    np.savetxt(folder/"cauchy_stress.txt", np.column_stack([
        cauchy[:, 0, 0], cauchy[:, 1, 1], cauchy[:, 2, 2], cauchy[:, 0, 1]]))
    write_history(folder/"newton_history.csv", iterations)
    plot_displacement(problem, displacement, folder/"displacement_contours.png")
    plot_pressure(problem, displacement, pressure, folder/"pressure_contour.png")

    summary = {
        "method": arguments.method,
        "stabilization_mode": mode,
        "stabilization_scale": scale,
        "nx": nx,
        "ny": ny,
        "coefficient_nodes": problem.model.number_of_nodes,
        "displacement_dofs": 2*problem.model.number_of_nodes,
        "boundary_enforcement": boundary_description,
        "penalty_factor": arguments.penalty_factor,
        "penalty_parameter": penalty_parameter,
        "reconstructed_clamp_error_mm": reconstructed_clamp_error,
        "shear_modulus_mpa": MU,
        "bulk_modulus_mpa": KAPPA,
        "traction_n_per_mm": arguments.traction,
        "integrated_vertical_load_n": integrated_load,
        "reference_tip_vertical_displacement_mm": REFERENCE_TIP_DISPLACEMENT,
        "tip_vertical_displacement_mm": tip_vertical,
        "tip_relative_error_percent": relative_error,
        "minimum_jacobian": final_state.minimum_jacobian,
        "maximum_jacobian": float(np.max(jacobian)),
        "minimum_pressure_mpa": float(np.min(pressure)),
        "maximum_pressure_mpa": float(np.max(pressure)),
        "accepted_load_steps": accepted_steps,
        "rejected_load_steps": rejected_steps,
        "newton_iterations_recorded": len(iterations),
        "rkpm_partition_error": problem.approximation.diagnostics.partition,
        "rkpm_linear_reproduction_error": problem.approximation.diagnostics.linear,
        "rkpm_gradient_reproduction_error": problem.approximation.diagnostics.gradient,
        "maximum_rkpm_moment_condition": float(np.max(
            problem.approximation.moment_condition)),
        "elapsed_seconds": time.time()-start,
    }
    with (folder/"run_summary.txt").open("w", encoding="utf-8") as stream:
        for key, value in summary.items():
            stream.write(f"{key} = {value}\n")
    print(
        f"{arguments.method} {nx}x{ny}: uy(C)={tip_vertical:.8f} mm, "
        f"error={relative_error:.4f}%, min(J)={final_state.minimum_jacobian:.8f}")
    print(f"Results: {folder}")
    return summary


def parse_resolutions(value: str) -> list[tuple[int, int]]:
    resolutions = []
    for item in value.split(","):
        fields = item.lower().strip().split("x")
        if len(fields) == 1:
            nx = ny = int(fields[0])
        elif len(fields) == 2:
            nx, ny = map(int, fields)
        else:
            raise argparse.ArgumentTypeError(f"invalid resolution: {item}")
        if nx < 2 or ny < 2:
            raise argparse.ArgumentTypeError("resolutions must be at least 2x2")
        resolutions.append((nx, ny))
    return resolutions


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resolutions", type=parse_resolutions, default=[(8, 8)],
        help="comma-separated grids, e.g. 4,8,16 or 8x6 (default: 8x8)")
    parser.add_argument("--method", choices=tuple(METHOD_MODES), default="NSRKPMDEV")
    parser.add_argument("--traction", type=float, default=TRACTION)
    parser.add_argument("--horizon-factor", type=float, default=2.5)
    parser.add_argument("--stabilization-scale", type=float, default=1.0)
    parser.add_argument(
        "--boundary-enforcement", choices=("direct", "penalty"), default="penalty")
    parser.add_argument(
        "--penalty-factor", type=float, default=1.0e4,
        help="dimensionless factor multiplying kappa for penalty stiffness")
    parser.add_argument("--higher-tangent-step", type=float, default=1.0e-7)
    parser.add_argument(
        "--load-steps", type=int, default=20,
        help="sets the initial continuation increment together with its exponent")
    parser.add_argument("--load-step-exponent", type=float, default=2.0)
    parser.add_argument("--load-increment-growth", type=float, default=1.5)
    parser.add_argument("--maximum-load-increment", type=float, default=0.1)
    parser.add_argument("--minimum-load-increment", type=float, default=1.0e-8)
    parser.add_argument("--max-iterations", type=int, default=80)
    parser.add_argument("--residual-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--increment-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR/"results")
    return parser


def main() -> None:
    arguments = argument_parser().parse_args()
    if arguments.load_steps <= 0:
        raise ValueError("load_steps must be positive")
    if arguments.penalty_factor <= 0:
        raise ValueError("penalty_factor must be positive")
    if arguments.load_step_exponent <= 0:
        raise ValueError("load_step_exponent must be positive")
    if not 0.0 < arguments.load_increment_growth:
        raise ValueError("load_increment_growth must be positive")
    if not 0.0 < arguments.minimum_load_increment <= arguments.maximum_load_increment:
        raise ValueError("load increment bounds are invalid")
    summaries = [solve_case(arguments, nx, ny) for nx, ny in arguments.resolutions]
    if len(summaries) > 1:
        arguments.output_root.mkdir(parents=True, exist_ok=True)
        path = arguments.output_root/f"{arguments.method}-Cook-convergence.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        plot_convergence(
            summaries, arguments.method,
            arguments.output_root/f"{arguments.method}-Cook-convergence.png")
        print(f"Convergence summary: {path}")


if __name__ == "__main__":
    main()
