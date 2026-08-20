"""Updated-Lagrangian RKPM benchmark for a square bar in finite torsion.

The reference bar is ``[-.5,.5] x [-.5,.5] x [0,6]``.  Its bottom face is
fixed and the top face is prescribed to rotate through 360 degrees.  Units
are mm, N and MPa.  This case deliberately uses direct (strong) boundary
conditions because the top displacement is non-homogeneous.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import scipy.spatial
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "incompressible-block-3d"))

from rkpm3d_common import RKPM3DBase  # noqa: E402
from write_rkpm_vtk import validate_vtk, write_point_data_vtk_3d  # noqa: E402
from export_twist_vtk_series import (  # noqa: E402
    export_vtk_series,
    save_load_step_fields,
)
from updated_lagrangian import (  # noqa: E402
    ULNewtonOptions,
    ULPenaltyConstraints,
    UpdatedLagrangianNewtonSolver,
    UpdatedLagrangianRKPMAssembler,
    UpdatedLagrangianNeoHookean,
)


SHEAR_MODULUS = 5704.7
BULK_MODULUS = 283333.0
TWIST_RADIANS = 2.0 * np.pi
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}


class TwistGeometry(RKPM3DBase):
    """Centered-cell RKPM geometry for a non-cubic structured bar."""

    def __init__(self, nx: int, ny: int, nz: int, horizon_factor: float = 2.5):
        if min(nx, ny, nz) < 3:
            raise ValueError("node counts must all be at least 3")
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.lower = np.array([-0.5, -0.5, 0.0])
        self.upper = np.array([0.5, 0.5, 6.0])
        self.spacing_vector = np.array([
            1.0/(self.nx-1), 1.0/(self.ny-1), 6.0/(self.nz-1)])
        super().__init__(
            method_name="geometry", stabilization_mode="none",
            extent=1.0, base_spacing=float(np.min(self.spacing_vector)),
            refinement=0, ghost_layers=0, horizon_factor=horizon_factor,
            young_modulus=1.0, poisson_ratio=0.3, basis_order=1,
            problem="affine")
        self.horizon = float(horizon_factor) * float(np.max(self.spacing_vector))

    def create_grid(self):
        axes = [np.linspace(a, b, n) for a, b, n in zip(
            self.lower, self.upper, (self.nx, self.ny, self.nz))]
        grid = np.meshgrid(*axes, indexing="ij")
        self.nodes = np.column_stack([item.ravel() for item in grid])
        self.num_nodes = self.nodes.shape[0]
        self.physical_flag = np.ones(self.num_nodes, dtype=bool)
        self.physical_indices = np.arange(self.num_nodes, dtype=int)
        self.ghost_indices = np.empty(0, dtype=int)
        tol = 1.0e-10 * float(np.min(self.spacing_vector))
        self.boundary_flag = np.any(
            (np.abs(self.nodes-self.lower) <= tol)
            | (np.abs(self.nodes-self.upper) <= tol), axis=1)
        self.boundary_indices = np.flatnonzero(self.boundary_flag)
        self.particle_volume = np.full(
            self.num_nodes, float(np.prod(self.spacing_vector)))

    def compute_centered_cells(self):
        self.integration_points = np.zeros_like(self.nodes)
        self.integration_volume = np.zeros(self.num_nodes)
        self.centered_first_moment = np.zeros_like(self.nodes)
        self.centered_second_moment = np.zeros((self.num_nodes, 3, 3))
        half = 0.5*self.spacing_vector
        for node, point in enumerate(self.nodes):
            lower = np.maximum(point-half, self.lower)
            upper = np.minimum(point+half, self.upper)
            widths = upper-lower
            self.integration_points[node] = 0.5*(lower+upper)
            self.integration_volume[node] = float(np.prod(widths))
            self.centered_second_moment[node] = np.diag(widths**2/12.0)

    def _evaluate_points(self, points):
        tree = scipy.spatial.cKDTree(self.nodes)
        supports, shapes, gradients, hessians, conditions = [], [], [], [], []
        for point in points:
            support = np.asarray(tree.query_ball_point(
                point, self.horizon*(1.0+1.0e-12)), dtype=int)
            relative = self.nodes[support]-point
            support = support[self.kernel_with_derivatives(relative)[0] > 1.0e-14]
            shape, gradient, hessian, condition = self.shape_at(point, support)
            supports.append(support)
            shapes.append(shape)
            gradients.append(gradient)
            hessians.append(hessian)
            conditions.append(condition)
        return supports, shapes, gradients, hessians, np.asarray(conditions)

    def setup_geometry(self):
        self.create_grid()
        self.compute_centered_cells()
        self.compute_shape_functions()
        (
            self.integration_supports, self.integration_shapes,
            self.integration_gradients, self.integration_hessians,
            self.integration_moment_condition,
        ) = self._evaluate_points(self.integration_points)
        identity = np.eye(3)
        self.integration_partition_error = 0.0
        self.integration_linear_reproduction_error = 0.0
        self.integration_gradient_reproduction_error = 0.0
        for point, support, shape, gradient in zip(
                self.integration_points, self.integration_supports,
                self.integration_shapes, self.integration_gradients):
            self.integration_partition_error = max(
                self.integration_partition_error, abs(float(np.sum(shape)-1.0)))
            self.integration_linear_reproduction_error = max(
                self.integration_linear_reproduction_error,
                float(np.max(np.abs(shape @ self.nodes[support]-point))))
            self.integration_gradient_reproduction_error = max(
                self.integration_gradient_reproduction_error,
                float(np.max(np.abs(self.nodes[support].T @ gradient-identity))))
        self.reconstruction_supports = self.supports
        self.reconstruction_shapes = self.shapes
        self.reconstruction_gradients = self.gradients


def plane_nodes(problem, axis, coordinate):
    tol = 1.0e-9*float(np.min(problem.spacing_vector))
    return np.flatnonzero(np.abs(problem.nodes[:, axis]-coordinate) <= tol)


def boundary_specs(problem):
    specs = [(node, comp) for node in plane_nodes(problem, 2, 0.0)
             for comp in range(3)]
    specs += [(node, comp) for node in plane_nodes(problem, 2, 6.0)
              for comp in range(3)]
    return list(dict.fromkeys(specs))


def prescribed_values(problem, load_factor):
    theta = float(load_factor)*TWIST_RADIANS
    values = []
    top = set(plane_nodes(problem, 2, 6.0).tolist())
    for node, component in boundary_specs(problem):
        if node not in top:
            values.append(0.0)
            continue
        x, y, _ = problem.nodes[node]
        if component == 0:
            values.append(x*(np.cos(theta)-1.0)-y*np.sin(theta))
        elif component == 1:
            values.append(x*np.sin(theta)+y*(np.cos(theta)-1.0))
        else:
            values.append(0.0)
    return np.asarray(values, dtype=float)


def top_target_displacement(problem, load_factor):
    theta = float(load_factor)*TWIST_RADIANS
    top = plane_nodes(problem, 2, 6.0)
    result = np.zeros((top.size, 3))
    x = problem.nodes[top, 0]
    y = problem.nodes[top, 1]
    result[:, 0] = x*(np.cos(theta)-1.0)-y*np.sin(theta)
    result[:, 1] = x*np.sin(theta)+y*(np.cos(theta)-1.0)
    return result


def build_penalty_constraints(problem, penalty_parameter):
    specs = boundary_specs(problem)
    rows, columns, values = [], [], []
    for row, (node, component) in enumerate(specs):
        support = problem.reconstruction_supports[node]
        shape = problem.reconstruction_shapes[node]
        rows.extend([row]*support.size)
        columns.extend((3*support+component).tolist())
        values.extend(shape.tolist())
    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(len(specs), 3*problem.num_nodes)).tocsr()
    return ULPenaltyConstraints(
        matrix, lambda factor: prescribed_values(problem, factor),
        penalty_parameter)


def reconstruct_displacement(problem, coefficients):
    result = np.zeros_like(coefficients)
    for node, (support, shape) in enumerate(zip(
            problem.reconstruction_supports, problem.reconstruction_shapes)):
        result[node] = shape @ coefficients[support]
    return result


def recover_fields(problem, coefficients, material):
    displacement = np.zeros_like(problem.integration_points)
    jacobian = np.zeros(problem.num_nodes)
    pressure = np.zeros(problem.num_nodes)
    cauchy = np.zeros((problem.num_nodes, 3, 3))
    energy = np.zeros(problem.num_nodes)
    for point, (support, shape, gradient) in enumerate(zip(
            problem.integration_supports, problem.integration_shapes,
            problem.integration_gradients)):
        displacement[point] = shape @ coefficients[support]
        F = np.eye(3)+coefficients[support].T @ gradient
        response = material.evaluate(F)
        jacobian[point] = response.jacobian
        pressure[point] = -np.trace(response.cauchy)/3.0
        cauchy[point] = response.cauchy
        energy[point] = response.energy
    return (problem.integration_points+displacement, displacement,
            jacobian, pressure, cauchy, energy)


def solve_adaptively(assembler, penalty, problem, arguments):
    displacement = np.zeros((assembler.num_nodes, 3))
    history = []
    load_history = []
    factor = 0.0
    previous_factor = None
    previous_displacement = None
    increment = (arguments.initial_load_increment
                 if arguments.initial_load_increment is not None
                 else 1.0/arguments.load_steps)
    accepted = rejected = 0
    zero_force = np.zeros(assembler.num_dofs)
    while factor < 1.0-1.0e-14:
        target = min(1.0, factor+increment)
        guess = displacement.copy()
        if previous_displacement is not None and factor > previous_factor:
            ratio = (target-factor)/(factor-previous_factor)
            guess = displacement+ratio*(displacement-previous_displacement)

        def callback(item):
            print(
                f"[{arguments.method} pid={os.getpid()}] step={accepted+1:03d} "
                f"lambda={target:.8f} iter={item.iteration:02d} "
                f"|R|={item.residual_norm:.6e} "
                f"relative={item.relative_residual:.6e} "
                f"alpha={item.step_length:.3e} "
                f"min(J)={item.minimum_jacobian:.8f}", flush=True)

        solver = UpdatedLagrangianNewtonSolver(
            assembler, zero_force, fixed_dofs=np.empty(0, dtype=int),
            penalty_constraints=penalty,
            options=ULNewtonOptions(
                load_steps=1, maximum_iterations=arguments.max_iterations,
                residual_tolerance=arguments.residual_tolerance,
                increment_tolerance=arguments.increment_tolerance),
            iteration_callback=callback)
        try:
            result = solver.solve(guess, final_load_factor=target)
        except RuntimeError:
            increment *= 0.5
            rejected += 1
            if increment < arguments.minimum_load_increment:
                raise
            print(f"rejected lambda={target:.8f}; retry increment={increment:.3e}",
                  flush=True)
            continue
        accepted += 1
        previous_factor = factor
        previous_displacement = displacement.copy()
        displacement = result.displacement_coefficients
        history.extend(replace(item, load_step=accepted, load_factor=target)
                       for item in result.iterations)
        state = assembler.assemble(displacement, need_tangent=False)
        load_history.append((target, displacement.copy(), state))
        factor = target
        increment = min(arguments.maximum_load_increment,
                        increment*arguments.load_increment_growth)
    return displacement, tuple(history), load_history, accepted, rejected


def interpolate_to_nodes(problem, values):
    shape = (problem.nx, problem.ny, problem.nz)
    grid = np.asarray(values).reshape(shape+np.asarray(values).shape[1:])
    axes = tuple(np.linspace(a, b, n) for a, b, n in zip(
        problem.lower, problem.upper, shape))
    interpolator = RegularGridInterpolator(axes, grid, bounds_error=True)
    return np.asarray(interpolator(problem.nodes))


def write_history(path, history):
    fields = ["load_step", "load_factor", "iteration", "residual_norm",
              "relative_residual", "increment_norm", "step_length",
              "minimum_jacobian"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in history:
            writer.writerow({field: getattr(item, field) for field in fields})


def write_load_history(path, rows):
    fields = ["load_factor", "twist_angle_degrees", "reaction_torque_n_mm",
              "strain_energy_n_mm", "minimum_jacobian", "maximum_jacobian"]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_surface_cloud(coordinates, values, shape, label, path, cmap):
    coordinates = np.asarray(coordinates).reshape(shape+(3,))
    values = np.asarray(values).reshape(shape)
    lower, upper = float(np.min(values)), float(np.max(values))
    if np.isclose(lower, upper):
        padding = max(1.0, abs(lower))*1.0e-12
        lower, upper = lower-padding, upper+padding
    norm = Normalize(vmin=lower, vmax=upper)
    color_map = plt.get_cmap(cmap)
    figure = plt.figure(figsize=(8.2, 5.4), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    coordinates = coordinates
    faces = ((coordinates[0], values[0]), (coordinates[-1], values[-1]),
             (coordinates[:, 0], values[:, 0]), (coordinates[:, -1], values[:, -1]),
             (coordinates[:, :, 0], values[:, :, 0]),
             (coordinates[:, :, -1], values[:, :, -1]))
    for points, face_values in faces:
        axis.plot_surface(points[..., 0], points[..., 1], points[..., 2],
                          facecolors=color_map(norm(face_values)),
                          linewidth=0.0, antialiased=True, shade=False)
    axis.set_box_aspect((1, 1, 6), zoom=1.0)
    axis.view_init(elev=18.0, azim=34.0)
    axis.set_axis_off()
    scalar_map = ScalarMappable(norm=norm, cmap=color_map)
    scalar_map.set_array(values)
    figure.colorbar(scalar_map, ax=axis, shrink=0.72, pad=0.01, label=label)
    figure.savefig(path, dpi=220, transparent=True)
    plt.close(figure)


def write_vtk(folder, problem, displacement, pressure, stress):
    path = folder/"displacement_pressure_fields.vtk"
    write_point_data_vtk_3d(path, problem.nodes, displacement, pressure, stress,
                            f"square bar torsion: {folder.name}")
    validate_vtk(path, cell_data=False)


def solve_case(arguments):
    started = time.time()
    problem = TwistGeometry(arguments.nx, arguments.ny, arguments.nz,
                            arguments.horizon_factor)
    problem.setup_geometry()
    material = UpdatedLagrangianNeoHookean(SHEAR_MODULUS, BULK_MODULUS)
    mode, scale = METHOD_MODES[arguments.method]
    assembler = UpdatedLagrangianRKPMAssembler.from_centered_3d_geometry(
        problem, material, stabilization_mode=mode,
        stabilization_scale=scale*arguments.stabilization_scale,
        higher_tangent_step=arguments.higher_tangent_step)
    penalty_parameter = arguments.penalty_factor*BULK_MODULUS*float(np.max(problem.spacing_vector))
    penalty = build_penalty_constraints(problem, penalty_parameter)
    print(f"Starting {arguments.method} square-bar torsion: "
          f"grid={arguments.nx}x{arguments.ny}x{arguments.nz}, "
          f"nodes={problem.num_nodes}, dofs={assembler.num_dofs}, "
          f"twist=360 deg, boundary=penalty, penalty={penalty_parameter:.6e}", flush=True)
    coefficients, history, load_states, accepted, rejected = solve_adaptively(
        assembler, penalty, problem, arguments)
    current, integration_displacement, jacobian, pressure, cauchy, energy = (
        recover_fields(problem, coefficients, material))
    state = assembler.assemble(coefficients, need_tangent=False)
    residual = state.residual.reshape((-1, 3))
    top = plane_nodes(problem, 2, 6.0)
    displacement = reconstruct_displacement(problem, coefficients)
    current_nodes = problem.nodes+displacement
    reaction = -residual[top]
    torque = float(np.sum(current_nodes[top, 0]*reaction[:, 1]
                          -current_nodes[top, 1]*reaction[:, 0]))
    final_energy = float(np.sum(problem.integration_volume*energy))
    nodal_pressure = interpolate_to_nodes(problem, pressure)
    nodal_stress = interpolate_to_nodes(problem, np.column_stack((
        cauchy[:, 0, 0], cauchy[:, 1, 1], cauchy[:, 2, 2],
        cauchy[:, 0, 1], cauchy[:, 1, 2], cauchy[:, 0, 2])))
    folder = arguments.output_root/(
        f"{arguments.method}-UL-twist-{arguments.nx}x{arguments.ny}x{arguments.nz}"
        f"-360deg-penalty")
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder/"nodes_mm.txt", problem.nodes)
    np.savetxt(folder/"integration_points_mm.txt", problem.integration_points)
    np.savetxt(folder/"displacement_mm.txt", displacement)
    np.savetxt(folder/"displacement_coefficients_mm.txt", coefficients)
    np.savetxt(folder/"integration_displacement_mm.txt", integration_displacement)
    np.savetxt(folder/"integration_jacobian.txt", jacobian)
    np.savetxt(folder/"integration_pressure_mpa.txt", pressure)
    integration_stress = np.column_stack((
        cauchy[:, 0, 0], cauchy[:, 1, 1], cauchy[:, 2, 2],
        cauchy[:, 0, 1], cauchy[:, 1, 2], cauchy[:, 0, 2]))
    np.savetxt(folder/"integration_cauchy_stress_mpa.txt", integration_stress)
    np.savetxt(folder/"surface_pressure_mpa.txt", nodal_pressure)
    np.savetxt(folder/"surface_cauchy_stress_mpa.txt", nodal_stress)
    write_history(folder/"newton_history.csv", history)
    load_rows = []
    series_factors = [0.0]
    series_displacement = [np.zeros_like(problem.nodes)]
    series_pressure = [np.zeros(problem.num_nodes)]
    series_stress = [np.zeros((problem.num_nodes, 6))]
    for load_factor, load_coefficients, load_state in load_states:
        load_disp = reconstruct_displacement(problem, load_coefficients)
        load_current = problem.nodes+load_disp
        load_residual = load_state.residual.reshape((-1, 3))
        load_reaction = -load_residual[top]
        load_torque = float(np.sum(load_current[top, 0]*load_reaction[:, 1]
                                   -load_current[top, 1]*load_reaction[:, 0]))
        load_fields = recover_fields(problem, load_coefficients, material)
        load_energy = float(np.sum(problem.integration_volume*load_fields[-1]))
        load_pressure = interpolate_to_nodes(problem, load_fields[3])
        load_cauchy = load_fields[4]
        load_stress = interpolate_to_nodes(problem, np.column_stack((
            load_cauchy[:, 0, 0], load_cauchy[:, 1, 1], load_cauchy[:, 2, 2],
            load_cauchy[:, 0, 1], load_cauchy[:, 1, 2], load_cauchy[:, 0, 2])))
        series_factors.append(float(load_factor))
        series_displacement.append(load_disp)
        series_pressure.append(load_pressure)
        series_stress.append(load_stress)
        load_rows.append({
            "load_factor": load_factor,
            "twist_angle_degrees": 360.0*load_factor,
            "reaction_torque_n_mm": load_torque,
            "strain_energy_n_mm": load_energy,
            "minimum_jacobian": float(load_state.minimum_jacobian),
            "maximum_jacobian": float(np.max(load_fields[2])),
        })
    write_load_history(folder/"torque_twist_history.csv", load_rows)
    save_load_step_fields(
        folder, np.asarray(series_factors), np.asarray(series_displacement),
        np.asarray(series_pressure), np.asarray(series_stress))
    if arguments.write_load_step_vtk:
        export_vtk_series(folder)
    write_vtk(folder, problem, displacement, nodal_pressure, nodal_stress)
    shape = (problem.nx, problem.ny, problem.nz)
    plot_surface_cloud(current_nodes, displacement[:, 2], shape,
                       "$u_z$ [mm]", folder/"axial_displacement_cloud.png", "viridis")
    plot_surface_cloud(current_nodes, nodal_pressure, shape,
                       "pressure [MPa]", folder/"pressure_cloud.png", "coolwarm")
    max_bottom = float(np.max(np.abs(displacement[plane_nodes(problem, 2, 0.0)])))
    top_error = float(np.max(np.abs(
        displacement[top]-top_target_displacement(problem, 1.0))))
    summary = {
        "formulation": "updated_lagrangian_spatial_3d",
        "benchmark": "square_bar_finite_torsion",
        "method": arguments.method,
        "stabilization_mode": mode,
        "boundary_enforcement": "penalty",
        "penalty_parameter_n_per_mm": penalty_parameter,
        "grid_nx_ny_nz": [arguments.nx, arguments.ny, arguments.nz],
        "nodes": problem.num_nodes,
        "dofs": assembler.num_dofs,
        "length_mm": 6.0,
        "cross_section_mm": [1.0, 1.0],
        "twist_angle_degrees": 360.0,
        "twist_angle_radians": TWIST_RADIANS,
        "shear_modulus_mpa": SHEAR_MODULUS,
        "bulk_modulus_mpa": BULK_MODULUS,
        "poisson_ratio": (3.0*BULK_MODULUS-2.0*SHEAR_MODULUS)
        /(2.0*(3.0*BULK_MODULUS+SHEAR_MODULUS)),
        "reaction_torque_n_mm": torque,
        "strain_energy_n_mm": final_energy,
        "minimum_integration_jacobian": float(np.min(jacobian)),
        "maximum_integration_jacobian": float(np.max(jacobian)),
        "mean_integration_jacobian": float(np.average(jacobian, weights=problem.integration_volume)),
        "minimum_integration_pressure_mpa": float(np.min(pressure)),
        "maximum_integration_pressure_mpa": float(np.max(pressure)),
        "maximum_bottom_displacement_error_mm": max_bottom,
        "maximum_top_prescribed_displacement_error_mm": top_error,
        "accepted_load_steps": accepted,
        "rejected_load_steps": rejected,
        "vtk_time_series_frames": len(series_factors),
        "vtk_time_series_written": bool(arguments.write_load_step_vtk),
        "newton_records": len(history),
        "integration_partition_error": problem.integration_partition_error,
        "integration_linear_reproduction_error": problem.integration_linear_reproduction_error,
        "integration_gradient_reproduction_error": problem.integration_gradient_reproduction_error,
        "maximum_integration_moment_condition": float(np.max(problem.integration_moment_condition)),
        "elapsed_seconds": time.time()-started,
    }
    (folder/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(f"Results: {folder}; torque={torque:.8e} N mm, "
          f"energy={final_energy:.8e} N mm, min(J)={np.min(jacobian):.8f}", flush=True)
    return summary


def parse_nodes(value):
    try:
        parts = tuple(int(item) for item in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("nodes must have form NxNyNz") from error
    if len(parts) != 3 or min(parts) < 3:
        raise argparse.ArgumentTypeError("nodes must have three counts >= 3")
    return parts


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=tuple(METHOD_MODES), default="NSRKPMDEV")
    parser.add_argument("--nodes", type=parse_nodes, default=(5, 5, 30))
    parser.add_argument("--horizon-factor", type=float, default=2.5)
    parser.add_argument("--stabilization-scale", type=float, default=1.0)
    parser.add_argument("--penalty-factor", type=float, default=100.0)
    parser.add_argument("--higher-tangent-step", type=float, default=1.0e-6)
    parser.add_argument("--load-steps", type=int, default=100)
    parser.add_argument("--initial-load-increment", type=float, default=None)
    parser.add_argument("--load-increment-growth", type=float, default=1.4)
    parser.add_argument("--maximum-load-increment", type=float, default=0.025)
    parser.add_argument("--minimum-load-increment", type=float, default=1.0e-7)
    parser.add_argument("--max-iterations", type=int, default=40)
    parser.add_argument("--residual-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--increment-tolerance", type=float, default=1.0e-10)
    parser.add_argument(
        "--write-load-step-vtk", action=argparse.BooleanOptionalAction,
        default=True,
        help="write every converged load step as VTK plus a ParaView PVD series")
    parser.add_argument("--output-root", type=Path, default=HERE/"results_updated_lagrangian")
    return parser


def main():
    arguments = argument_parser().parse_args()
    arguments.nx, arguments.ny, arguments.nz = arguments.nodes
    if arguments.load_steps < 1 or arguments.maximum_load_increment <= 0.0:
        raise ValueError("load-step settings must be positive")
    if arguments.minimum_load_increment <= 0.0:
        raise ValueError("minimum load increment must be positive")
    if arguments.horizon_factor <= 0.0:
        raise ValueError("horizon factor must be positive")
    if arguments.penalty_factor <= 0.0:
        raise ValueError("penalty factor must be positive")
    solve_case(arguments)


if __name__ == "__main__":
    main()
