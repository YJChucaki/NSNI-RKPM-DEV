"""Shared setup and post-processing for the RKPM driven-cavity examples.

The problem is the plane-strain solid-mechanics analogue of a lid-driven
cavity.  A square domain ``[-L, L]^2`` is fixed on the left, right and bottom
walls.  Its top wall is translated by ``(u0, 0)``.  Both displacement
components are prescribed on every wall, with the moving-lid value taking
precedence at the two top corners.

This module is intentionally shared by the three small executable programs:
``nirkpm_driven_cavity.py``, ``nsrkpm_driven_cavity.py`` and
``nsrkpmdev_driven_cavity.py``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from approximation import meshfree as ns


SOLVERS = {
    "NIRKPM": lambda: ns.NIRKPM,
    "NSRKPM": lambda: ns.NSRKPM,
    "NSRKPMDEV": lambda: ns.NSRKPMDEV,
}


def build_wall_polygons(extent: float, ghost_layers: int, spacing: float):
    """Return ghost-layer strips used to mark all four cavity walls."""
    outer = extent+ghost_layers*spacing
    polygons = np.array([
        [(-outer, -outer), (-extent, -outer), (-extent, outer),
         (-outer, outer), (-outer, -outer)],
        [(extent, -outer), (outer, -outer), (outer, outer),
         (extent, outer), (extent, -outer)],
        [(-outer, -outer), (outer, -outer), (outer, -extent),
         (-outer, -extent), (-outer, -outer)],
        [(-outer, extent), (outer, extent), (outer, outer),
         (-outer, outer), (-outer, extent)],
    ], dtype=float)
    coordinates = np.tile(np.array([0, 1]), (4, 1))
    return polygons, coordinates


def build_problem(
        solver_name: str,
        refinement: int = 2,
        mesh_type: str = "uniform",
        extent: float = 1.0,
        base_spacing: float = 0.2,
        young_modulus: float = 1.0e5,
        poisson_ratio: float = 0.4999,
        lid_displacement: float = 0.1,
        basis_order: int = 1,
        stabilization_scale: float = 1.0):
    """Construct one of the three RKPM driven-cavity problems."""
    if solver_name not in SOLVERS:
        raise ValueError("Unknown RKPM solver: %s" % solver_name)
    if refinement < 0:
        raise ValueError("refinement must be non-negative")
    if mesh_type not in ("uniform", "nonuniform"):
        raise ValueError("mesh_type must be 'uniform' or 'nonuniform'")
    if extent <= 0 or base_spacing <= 0:
        raise ValueError("extent and base_spacing must be positive")
    if not 0.0 <= poisson_ratio < 0.5:
        raise ValueError("plane-strain Poisson ratio must satisfy 0 <= nu < 0.5")
    if basis_order not in (1, 2):
        raise ValueError("basis_order must be 1 or 2")

    spacing = base_spacing/2**refinement
    ghost_layers = basis_order+1
    horizon_factor = 2.01 if basis_order == 1 else 2.51
    polygons, coordinates = build_wall_polygons(
        extent, ghost_layers, spacing)
    kwargs = dict(
        square_length_x_negative=extent,
        square_length_x_positive=extent,
        square_length_y_negative=extent,
        square_length_y_positive=extent,
        base_grid_spacing_x=base_spacing,
        base_grid_spacing_y=base_spacing,
        Num_refinement=refinement,
        horizon=horizon_factor*spacing,
        Num_fictitious_layers_in_x_negative=ghost_layers,
        Num_fictitious_layers_in_x_positive=ghost_layers,
        Num_fictitious_layers_in_y_negative=ghost_layers,
        Num_fictitious_layers_in_y_positive=ghost_layers,
        Grid_perturbation_scale=0.0 if mesh_type == "uniform" else 0.25,
        Young_modulus=young_modulus,
        Poisson_ratio=poisson_ratio,
        Exact_problem_info=("driven-cavity", np.array([lid_displacement])),
        Influence_function="B-spline",
        Max_possible_neighbors=400,
        List_of_vertices_for_bc=polygons,
        List_of_coordinates_for_bc=coordinates,
        Convergence_criterion=1.0e-8,
        Max_solver_iterations=1,
        order_of_accuracy=basis_order,
        Steps_btw_jacobian_eval=1,
        Use_linearized_model=True,
    )
    if solver_name != "NIRKPM":
        kwargs["Stabilization_scale"] = stabilization_scale
    return SOLVERS[solver_name]()(**kwargs)


def boundary_errors(problem, extent: float, lid_displacement: float):
    """Measure reconstructed-displacement errors on the moving/fixed walls."""
    tolerance = 1.0e-8*(problem.dx+problem.dy)
    physical = problem.integration_node_flag
    x = problem.nodes[:, 0]
    y = problem.nodes[:, 1]
    top = physical & (np.abs(y-extent) <= tolerance)
    fixed = physical & ~top & (
        (np.abs(y+extent) <= tolerance)
        | (np.abs(x+extent) <= tolerance)
        | (np.abs(x-extent) <= tolerance))
    top_target = np.array([lid_displacement, 0.0])
    top_error = np.max(np.abs(problem.disp_eval[top]-top_target))
    fixed_error = np.max(np.abs(problem.disp_eval[fixed]))
    return float(top_error), float(fixed_error)


def pressure_from_stress(problem):
    """Return plane-strain hydrostatic pressure (compression positive)."""
    in_plane_trace = problem.stress[:, 0, 0]+problem.stress[:, 1, 1]
    return -(1.0+problem.poisson_ratio)*in_plane_trace/3.0


def save_results(problem, folder: Path, parameters: dict):
    """Write cavity fields and diagnostics without manufactured-solution errors."""
    folder.mkdir(parents=True, exist_ok=True)
    pressure = pressure_from_stress(problem)
    np.savetxt(folder/"nodes.txt", problem.ref_pos)
    np.savetxt(folder/"disp.txt", problem.disp_eval)
    np.savetxt(folder/"disp_coeff.txt", problem.disp_coeff)
    np.savetxt(folder/"stress.txt", np.column_stack([
        problem.stress[:, 0, 0],
        problem.stress[:, 1, 1],
        problem.stress[:, 0, 1],
    ]))
    np.savetxt(folder/"pressure.txt", pressure)
    np.savetxt(folder/"physical_node_flag.txt",
               problem.integration_node_flag.astype(int), fmt="%d")

    with (folder/"run_parameters.txt").open("w", encoding="utf-8") as output:
        for key, value in parameters.items():
            output.write("%s = %s\n" % (key, value))

    diagnostics = problem.shape_function_diagnostics()
    diagnostics.update({
        "relative_solver_residual": problem.relative_residual_norm,
        "top_lid_boundary_error": parameters["top_lid_boundary_error"],
        "fixed_wall_boundary_error": parameters["fixed_wall_boundary_error"],
    })
    with (folder/"RKPM_diagnostics.txt").open("w", encoding="utf-8") as output:
        for key, value in diagnostics.items():
            output.write("%s = %.16e\n" % (key, value))
    return pressure


def plot_results(problem, pressure, folder: Path, extent: float, solver_name: str):
    """Write a compact displacement/deformation/pressure overview figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    physical = problem.integration_node_flag
    x = problem.nodes[physical, 0]
    y = problem.nodes[physical, 1]
    displacement = problem.disp_eval[physical]
    magnitude = np.linalg.norm(displacement, axis=1)
    triangulation = mtri.Triangulation(x, y)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    fields = [
        (displacement[:, 0], r"$u_x$"),
        (displacement[:, 1], r"$u_y$"),
        (pressure[physical], "hydrostatic pressure"),
    ]
    for axis, (field, title) in zip(axes.ravel()[:3], fields):
        contour = axis.tricontourf(triangulation, field, levels=40, cmap="jet")
        fig.colorbar(contour, ax=axis)
        axis.set_title(title)
        axis.set_aspect("equal")
        axis.set_xlim(-extent, extent)
        axis.set_ylim(-extent, extent)

    deformed = problem.nodes[physical]+displacement
    scatter = axes[1, 1].scatter(
        deformed[:, 0], deformed[:, 1], c=magnitude, s=8, cmap="viridis")
    fig.colorbar(scatter, ax=axes[1, 1])
    axes[1, 1].set_title("deformed particles (colour: |u|)")
    axes[1, 1].set_aspect("equal")
    for axis in axes.ravel():
        axis.set_xlabel("x")
        axis.set_ylabel("y")
    fig.suptitle("%s near-incompressible driven cavity" % solver_name)
    fig.savefig(folder/"driven_cavity_solution.png", dpi=250)
    plt.close(fig)


def argument_parser(solver_name: str):
    parser = argparse.ArgumentParser(
        description=("Run the near-incompressible driven-cavity problem with "
                     +solver_name+"."))
    parser.add_argument("--level", type=int, default=2,
                        help="mesh refinement level (default: 2)")
    parser.add_argument("--mesh", choices=("uniform", "nonuniform"),
                        default="uniform", help="particle distribution")
    parser.add_argument("--extent", type=float, default=1.0,
                        help="half width/height of the square")
    parser.add_argument("--base-spacing", type=float, default=0.2)
    parser.add_argument("--young-modulus", type=float, default=1.0e5)
    parser.add_argument("--nu", type=float, default=0.4999,
                        help="Poisson ratio below 0.5 (default: 0.4999)")
    parser.add_argument("--lid-displacement", type=float, default=0.1,
                        help="horizontal top-lid displacement u0")
    parser.add_argument("--basis-order", type=int, choices=(1, 2), default=1)
    parser.add_argument("--stabilization-scale", type=float, default=1.0)
    parser.add_argument("--output-root", type=Path, default=Path("."))
    parser.add_argument("--no-plot", action="store_true",
                        help="do not generate the PNG overview")
    return parser


def main(solver_name: str):
    args = argument_parser(solver_name).parse_args()
    started = time.time()
    problem = build_problem(
        solver_name=solver_name,
        refinement=args.level,
        mesh_type=args.mesh,
        extent=args.extent,
        base_spacing=args.base_spacing,
        young_modulus=args.young_modulus,
        poisson_ratio=args.nu,
        lid_displacement=args.lid_displacement,
        basis_order=args.basis_order,
        stabilization_scale=args.stabilization_scale,
    )
    problem.setup_problem()
    problem.solve()
    top_error, fixed_error = boundary_errors(
        problem, args.extent, args.lid_displacement)
    order_name = "linear" if args.basis_order == 1 else "quadratic"
    nu_text = format(args.nu, ".8g")
    folder = args.output_root/(
        "%s-driven-cavity-%s-mesh_%d-%s_ghost_True_nu%s"
        % (solver_name, args.mesh, args.level, order_name, nu_text))
    parameters = {
        "solver": solver_name,
        "mesh": args.mesh,
        "refinement_level": args.level,
        "extent": args.extent,
        "base_spacing": args.base_spacing,
        "young_modulus": args.young_modulus,
        "poisson_ratio": args.nu,
        "lid_displacement": args.lid_displacement,
        "basis_order": args.basis_order,
        "stabilization_scale": (0.0 if solver_name == "NIRKPM"
                                else args.stabilization_scale),
        "number_of_nodes": problem.num_nodes,
        "number_of_physical_nodes": problem.integration_node_ind.size,
        "top_lid_boundary_error": top_error,
        "fixed_wall_boundary_error": fixed_error,
        "elapsed_seconds": time.time()-started,
    }
    pressure = save_results(problem, folder, parameters)
    if not args.no_plot:
        plot_results(problem, pressure, folder, args.extent, solver_name)

    print("\n%s driven-cavity result" % solver_name)
    print("  folder: %s" % folder)
    print("  nodes: %d (%d physical)" % (
        problem.num_nodes, problem.integration_node_ind.size))
    print("  relative residual: %.6e" % problem.relative_residual_norm)
    print("  top-lid boundary error: %.6e" % top_error)
    print("  fixed-wall boundary error: %.6e" % fixed_error)
