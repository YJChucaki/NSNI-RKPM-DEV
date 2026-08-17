"""Half-symmetry Wang 3-D punch benchmark in an updated-Lagrangian form.

Internal units are mm, N and MPa.  The half model occupies
``[0,1] x [-1,1] x [-0.5,0.5]`` and uses the Wang et al. compressible
Neo-Hookean energy without replacing it by a decoupled material model.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

# Each nonlinear case is assigned to one process.  Keep tiny BLAS operations
# single-threaded so several method processes do not oversubscribe the CPU.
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
from scipy.interpolate import RegularGridInterpolator
import scipy.spatial
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"common"))
sys.path.insert(0, str(ROOT/"incompressible-block-3d"))

from rkpm3d_common import RKPM3DBase  # noqa: E402
from write_rkpm_vtk import (  # noqa: E402
    validate_vtk,
    write_point_data_vtk_3d,
)
from updated_lagrangian import (  # noqa: E402
    ULNewtonOptions,
    ULPenaltyConstraints,
    UpdatedLagrangianNewtonSolver,
    UpdatedLagrangianRKPMAssembler,
    UpdatedLagrangianWangNeoHookean,
)


MU = 80.194
KAPPA = 400889.806
REFERENCE_COMPRESSION = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}


class WangPunchHalfUpdatedGeometry(RKPM3DBase):
    """Centered-cell RKPM geometry for the x>=0 half structure."""

    def __init__(self, full_level: int, horizon_factor: float = 1.7):
        if full_level < 4 or full_level % 2:
            raise ValueError("full_level must be an even integer >= 4")
        self.full_level = int(full_level)
        self.half_x_intervals = self.full_level//2
        self.y_intervals = self.full_level
        self.z_intervals = self.full_level//2
        self.domain_lower = np.array([0.0, -1.0, -0.5])
        self.domain_upper = np.array([1.0, 1.0, 0.5])
        self.punch_lower = np.array([0.0, -0.5])
        self.punch_upper = np.array([0.5, 0.5])
        spacing = 2.0/self.full_level
        super().__init__(
            method_name="geometry", stabilization_mode="none",
            extent=1.0, base_spacing=spacing, refinement=0,
            ghost_layers=0, horizon_factor=horizon_factor,
            young_modulus=1.0, poisson_ratio=0.3,
            basis_order=1, problem="affine")

    def create_grid(self):
        h = self.spacing
        x = np.linspace(0.0, 1.0, self.half_x_intervals+1)
        y = np.linspace(-1.0, 1.0, self.y_intervals+1)
        z = np.linspace(-0.5, 0.5, self.z_intervals+1)
        grid = np.meshgrid(x, y, z, indexing="ij")
        self.nodes = np.column_stack([item.ravel() for item in grid])
        self.num_nodes = self.nodes.shape[0]
        self.physical_flag = np.ones(self.num_nodes, dtype=bool)
        self.physical_indices = np.arange(self.num_nodes, dtype=int)
        self.ghost_indices = np.empty(0, dtype=int)
        tolerance = 1.0e-10*h
        self.boundary_flag = np.any(
            (np.abs(self.nodes-self.domain_lower) <= tolerance)
            | (np.abs(self.nodes-self.domain_upper) <= tolerance), axis=1)
        self.boundary_indices = np.flatnonzero(self.boundary_flag)
        self.particle_volume = np.full(self.num_nodes, h**3)

    def compute_centered_cells(self):
        half = self.spacing/2.0
        self.integration_points = np.zeros_like(self.nodes)
        self.integration_volume = np.zeros(self.num_nodes)
        self.centered_first_moment = np.zeros_like(self.nodes)
        self.centered_second_moment = np.zeros((self.num_nodes, 3, 3))
        for node, point in enumerate(self.nodes):
            lower = np.maximum(point-half, self.domain_lower)
            upper = np.minimum(point+half, self.domain_upper)
            widths = upper-lower
            if np.any(widths <= 0.0):
                raise ValueError(f"invalid centered cell at node {node}")
            self.integration_points[node] = 0.5*(lower+upper)
            self.integration_volume[node] = float(np.prod(widths))
            self.centered_second_moment[node] = np.diag(widths**2/12.0)

    def evaluate_points(self, points):
        tree = scipy.spatial.cKDTree(self.nodes)
        supports, shapes, gradients, hessians = [], [], [], []
        conditions = np.zeros(len(points))
        for index, point in enumerate(points):
            support = np.asarray(tree.query_ball_point(
                point, self.horizon*(1.0+1.0e-12)), dtype=int)
            relative = self.nodes[support]-point
            kernel = self.kernel_with_derivatives(relative)[0]
            support = support[kernel > 1.0e-14]
            shape, gradient, hessian, condition = self.shape_at(point, support)
            supports.append(support)
            shapes.append(shape)
            gradients.append(gradient)
            hessians.append(hessian)
            conditions[index] = condition
        return supports, shapes, gradients, hessians, conditions

    def setup_geometry(self):
        self.create_grid()
        self.compute_shape_functions()
        self.reconstruction_supports = self.supports
        self.reconstruction_shapes = self.shapes
        self.reconstruction_gradients = self.gradients
        self.compute_centered_cells()
        (
            self.integration_supports,
            self.integration_shapes,
            self.integration_gradients,
            self.integration_hessians,
            self.integration_moment_condition,
        ) = self.evaluate_points(self.integration_points)
        partition = linear = gradient_error = 0.0
        identity = np.eye(3)
        for point, support, shape, gradient in zip(
                self.integration_points, self.integration_supports,
                self.integration_shapes, self.integration_gradients):
            partition = max(partition, abs(float(np.sum(shape))-1.0))
            linear = max(linear, float(np.max(np.abs(
                shape @ self.nodes[support]-point))))
            gradient_error = max(gradient_error, float(np.max(np.abs(
                self.nodes[support].T @ gradient-identity))))
        self.integration_partition_error = partition
        self.integration_linear_reproduction_error = linear
        self.integration_gradient_reproduction_error = gradient_error


def plane_nodes(problem, axis: int, coordinate: float) -> np.ndarray:
    tolerance = 1.0e-9*problem.spacing
    return np.flatnonzero(
        np.abs(problem.nodes[:, axis]-coordinate) <= tolerance)


def boundary_specifications(problem):
    specifications = [
        (node, 2) for node in plane_nodes(problem, 2, -0.5)]
    specifications += [
        (node, component)
        for node in plane_nodes(problem, 2, 0.5) for component in (0, 1)]
    specifications += [
        (node, 0) for node in plane_nodes(problem, 0, 0.0)]
    return list(dict.fromkeys(specifications))


def build_boundary_penalty(problem, penalty_parameter):
    rows, columns, values = [], [], []
    specifications = boundary_specifications(problem)
    for row, (node, component) in enumerate(specifications):
        support = problem.reconstruction_supports[node]
        shape = problem.reconstruction_shapes[node]
        rows.extend([row]*support.size)
        columns.extend((3*support+component).tolist())
        values.extend(shape.tolist())
    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(len(specifications), 3*problem.num_nodes)).tocsr()
    return ULPenaltyConstraints(
        matrix, np.zeros(matrix.shape[0]), penalty_parameter)


def build_direct_boundary_dofs(problem):
    return np.asarray(sorted({
        3*node+component
        for node, component in boundary_specifications(problem)}), dtype=int)


def build_punch_load(problem, pressure_mpa):
    external = np.zeros(3*problem.num_nodes)
    loaded_nodes = []
    loaded_area = 0.0
    half = problem.spacing/2.0
    for node in plane_nodes(problem, 2, 0.5):
        x, y, _ = problem.nodes[node]
        wx = max(0.0, min(x+half, problem.punch_upper[0])
                 - max(x-half, problem.punch_lower[0]))
        wy = max(0.0, min(y+half, problem.punch_upper[1])
                 - max(y-half, problem.punch_lower[1]))
        area = wx*wy
        if area <= 0.0:
            continue
        support = problem.reconstruction_supports[node]
        shape = problem.reconstruction_shapes[node]
        external[3*support+2] -= pressure_mpa*area*shape
        loaded_nodes.append(node)
        loaded_area += area
    return external, np.asarray(loaded_nodes, dtype=int), loaded_area


def reconstruct_displacement(problem, coefficients):
    displacement = np.zeros_like(coefficients)
    for node, (support, shape) in enumerate(zip(
            problem.reconstruction_supports,
            problem.reconstruction_shapes)):
        displacement[node] = shape @ coefficients[support]
    return displacement


def recover_integration_fields(problem, coefficients, material):
    displacement = np.zeros_like(problem.integration_points)
    jacobian = np.zeros(problem.num_nodes)
    pressure = np.zeros(problem.num_nodes)
    cauchy = np.zeros((problem.num_nodes, 3, 3))
    for point, (support, shape, gradient) in enumerate(zip(
            problem.integration_supports,
            problem.integration_shapes,
            problem.integration_gradients)):
        displacement[point] = shape @ coefficients[support]
        F = np.eye(3)+coefficients[support].T @ gradient
        response = material.evaluate(F)
        jacobian[point] = response.jacobian
        cauchy[point] = response.cauchy
        pressure[point] = -np.trace(response.cauchy)/3.0
    return (problem.integration_points+displacement, displacement,
            jacobian, pressure, cauchy)


def solve_adaptively(
        assembler, external, fixed, penalty, arguments, initial=None,
        initial_factor=0.0, progress_label="solver"):
    displacement = (
        np.zeros((assembler.num_nodes, 3)) if initial is None
        else np.asarray(initial, dtype=float).copy())
    history = []
    factor = float(initial_factor)
    if not 0.0 <= factor < 1.0:
        raise ValueError("initial_factor must lie in [0,1)")
    previous_factor = None
    previous_displacement = None
    if arguments.initial_load_increment is not None:
        increment = arguments.initial_load_increment
    elif factor > 0.0:
        increment = min(arguments.maximum_load_increment, 1.0-factor)
    else:
        increment = min(
            1.0/arguments.load_steps,
            0.05*assembler.material.shear_modulus
            / assembler.material.bulk_modulus)
    accepted = rejected = 0
    while factor < 1.0-1.0e-14:
        target = min(1.0, factor+increment)
        guess = displacement
        if previous_displacement is not None and factor > previous_factor:
            ratio = (target-factor)/(factor-previous_factor)
            guess = displacement+ratio*(displacement-previous_displacement)

        def print_iteration(item):
            print(
                f"[{progress_label} pid={os.getpid()}] "
                f"Newton step={accepted+1:03d} lambda={target:.8f} "
                f"iter={item.iteration:02d} |R|={item.residual_norm:.6e} "
                f"relative={item.relative_residual:.6e} "
                f"alpha={item.step_length:.3e} "
                f"min(J)={item.minimum_jacobian:.8f}", flush=True)

        solver = UpdatedLagrangianNewtonSolver(
            assembler, target*external, fixed_dofs=fixed,
            penalty_constraints=penalty,
            options=ULNewtonOptions(
                load_steps=1,
                maximum_iterations=arguments.max_iterations,
                residual_tolerance=arguments.residual_tolerance,
                increment_tolerance=arguments.increment_tolerance),
            iteration_callback=print_iteration)
        try:
            result = solver.solve(guess)
        except RuntimeError:
            increment *= 0.5
            rejected += 1
            if increment < arguments.minimum_load_increment:
                raise
            print(
                f"[{progress_label} pid={os.getpid()}] "
                f"rejected lambda={target:.8f}; "
                f"retry increment={increment:.3e}", flush=True)
            continue
        accepted += 1
        previous_factor = factor
        previous_displacement = displacement.copy()
        displacement = result.displacement_coefficients
        history.extend(replace(
            item, load_step=accepted, load_factor=target)
            for item in result.iterations)
        factor = target
        print(
            f"[{progress_label} pid={os.getpid()}] "
            f"accepted step {accepted}: lambda={factor:.8f}", flush=True)
        increment = min(
            arguments.maximum_load_increment,
            increment*arguments.load_increment_growth)
    return displacement, tuple(history), accepted, rejected


def top_center_node(problem):
    target = np.array([0.0, 0.0, 0.5])
    return int(np.argmin(np.linalg.norm(problem.nodes-target, axis=1)))


def structured_grid_shape(problem):
    return (
        problem.half_x_intervals+1,
        problem.y_intervals+1,
        problem.z_intervals+1,
    )


def project_integration_field_to_surface_nodes(problem, integration_values):
    """Interpolate after projecting boundary nodes onto the integration grid.

    Constant extension normal to the outermost integration layer avoids the
    artificial extrema caused by extrapolating nearly incompressible pressure.
    """
    shape = structured_grid_shape(problem)
    points = problem.integration_points.reshape(shape+(3,))
    axes = (
        points[:, 0, 0, 0],
        points[0, :, 0, 1],
        points[0, 0, :, 2],
    )
    integration_values = np.asarray(integration_values, dtype=float)
    if integration_values.ndim == 0 or integration_values.shape[0] != np.prod(shape):
        raise ValueError(
            "integration field must have one leading entry per integration point")
    grid_values = integration_values.reshape(shape+integration_values.shape[1:])
    interpolator = RegularGridInterpolator(
        axes, grid_values,
        method="linear", bounds_error=True)
    projected_nodes = np.asarray(problem.nodes, dtype=float).copy()
    for component, coordinates in enumerate(axes):
        projected_nodes[:, component] = np.clip(
            projected_nodes[:, component], coordinates[0], coordinates[-1])
    return np.asarray(interpolator(projected_nodes), dtype=float)


def write_case_vtk(
        folder, nodes, displacement, surface_pressure, surface_stress,
        title):
    """Write one structured punch result through the common 3-D VTK API."""
    output = Path(folder)/"displacement_pressure_fields.vtk"
    write_point_data_vtk_3d(
        output,
        np.asarray(nodes, dtype=float),
        np.asarray(displacement, dtype=float),
        np.asarray(surface_pressure, dtype=float),
        np.asarray(surface_stress, dtype=float),
        title)
    validate_vtk(output, cell_data=False)
    return output


def plot_surface_cloud(
        coordinates, values, grid_shape, label, path, cmap,
        view_elevation=20.0, view_azimuth=32.0):
    """Render a scalar field on all six faces of a structured 3-D grid."""
    coordinates = np.asarray(coordinates, dtype=float).reshape(grid_shape+(3,))
    values = np.asarray(values, dtype=float).reshape(grid_shape)
    lower = float(np.nanmin(values))
    upper = float(np.nanmax(values))
    if np.isclose(lower, upper):
        padding = max(1.0, abs(lower))*1.0e-12
        lower -= padding
        upper += padding
    normalization = Normalize(vmin=lower, vmax=upper)
    color_map = plt.get_cmap(cmap)
    figure = plt.figure(figsize=(8.2, 5.4), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")

    faces = (
        (coordinates[0, :, :, :], values[0, :, :]),
        (coordinates[-1, :, :, :], values[-1, :, :]),
        (coordinates[:, 0, :, :], values[:, 0, :]),
        (coordinates[:, -1, :, :], values[:, -1, :]),
        (coordinates[:, :, 0, :], values[:, :, 0]),
        (coordinates[:, :, -1, :], values[:, :, -1]),
    )
    for face_coordinates, face_values in faces:
        axis.plot_surface(
            face_coordinates[..., 0],
            face_coordinates[..., 1],
            face_coordinates[..., 2],
            facecolors=color_map(normalization(face_values)),
            linewidth=0.0, antialiased=True, shade=False)

    axis.set_box_aspect((1, 2, 1), zoom=1.08)
    axis.view_init(elev=view_elevation, azim=view_azimuth)
    axis.set_axis_off()
    scalar_map = ScalarMappable(norm=normalization, cmap=color_map)
    scalar_map.set_array(values)
    figure.colorbar(
        scalar_map, ax=axis, shrink=0.72, pad=0.01, label=label)
    figure.savefig(path, dpi=240, transparent=True)
    plt.close(figure)


def write_history(path, history):
    fields = [
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in history:
            writer.writerow({field: getattr(item, field) for field in fields})


def solve_case(
        arguments, method, level, pressure, initial=None,
        initial_pressure=0.0):
    started = time.time()
    problem = WangPunchHalfUpdatedGeometry(level, arguments.horizon_factor)
    problem.setup_geometry()
    material = UpdatedLagrangianWangNeoHookean(MU, KAPPA)
    mode, method_scale = METHOD_MODES[method]
    assembler = UpdatedLagrangianRKPMAssembler.from_centered_3d_geometry(
        problem, material,
        stabilization_mode=mode,
        stabilization_scale=method_scale*arguments.stabilization_scale,
        higher_tangent_step=arguments.higher_tangent_step)
    if arguments.boundary_enforcement == "direct":
        fixed = build_direct_boundary_dofs(problem)
        penalty = None
        penalty_parameter = 0.0
    else:
        fixed = np.empty(0, dtype=int)
        penalty_parameter = arguments.penalty_factor*KAPPA*problem.spacing
        penalty = build_boundary_penalty(problem, penalty_parameter)
    external, loaded_nodes, loaded_area = build_punch_load(problem, pressure)
    print(
        f"\nStarting {method} Wang punch half model: full-level={level}, "
        f"grid={problem.half_x_intervals+1}x{problem.y_intervals+1}x"
        f"{problem.z_intervals+1}, nodes={problem.num_nodes}, "
        f"dofs={assembler.num_dofs}, pressure={pressure:g} MPa, "
        f"pid={os.getpid()}", flush=True)
    initial_factor = (
        float(initial_pressure)/float(pressure)
        if initial is not None and 0.0 < initial_pressure < pressure else 0.0)
    coefficients, history, accepted, rejected = solve_adaptively(
        assembler, external, fixed, penalty, arguments, initial,
        initial_factor=initial_factor, progress_label=method)
    displacement = reconstruct_displacement(problem, coefficients)
    current_integration, integration_displacement, jacobian, recovered_pressure, cauchy = (
        recover_integration_fields(problem, coefficients, material))
    center = top_center_node(problem)
    center_uz = float(displacement[center, 2])
    compression = -100.0*center_uz
    bottom = plane_nodes(problem, 2, -0.5)
    top = plane_nodes(problem, 2, 0.5)
    symmetry = plane_nodes(problem, 0, 0.0)
    case_name = (
        f"{method}-half-level{level}-"
        f"{problem.half_x_intervals+1}x{problem.y_intervals+1}x"
        f"{problem.z_intervals+1}-p{pressure:g}MPa-"
        f"{arguments.boundary_enforcement}")
    folder = arguments.output_root/case_name
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder/"nodes_mm.txt", problem.nodes)
    np.savetxt(folder/"integration_points_mm.txt", problem.integration_points)
    np.savetxt(folder/"displacement_mm.txt", displacement)
    np.savetxt(folder/"displacement_coefficients_mm.txt", coefficients)
    np.savetxt(folder/"integration_displacement_mm.txt", integration_displacement)
    np.savetxt(folder/"integration_jacobian.txt", jacobian)
    np.savetxt(folder/"integration_pressure_mpa.txt", recovered_pressure)
    integration_stress = np.column_stack((
        cauchy[:, 0, 0], cauchy[:, 1, 1], cauchy[:, 2, 2],
        cauchy[:, 0, 1], cauchy[:, 1, 2], cauchy[:, 0, 2]))
    np.savetxt(folder/"integration_cauchy_stress_mpa.txt", integration_stress)
    write_history(folder/"newton_history.csv", history)
    surface_pressure = project_integration_field_to_surface_nodes(
        problem, recovered_pressure)
    surface_stress = project_integration_field_to_surface_nodes(
        problem, integration_stress)
    np.savetxt(folder/"surface_pressure_mpa.txt", surface_pressure)
    np.savetxt(folder/"surface_cauchy_stress_mpa.txt", surface_stress)
    write_case_vtk(
        folder, problem.nodes, displacement, surface_pressure, surface_stress,
        f"Wang punch half: {case_name}")
    grid_shape = structured_grid_shape(problem)
    plot_surface_cloud(
        problem.nodes+displacement, displacement[:, 2], grid_shape,
        "$u_z$ [mm]",
        folder/"vertical_displacement_cloud.png", "viridis")
    plot_surface_cloud(
        problem.nodes+displacement, surface_pressure, grid_shape,
        "pressure [MPa]",
        folder/"pressure_cloud.png", "coolwarm")
    summary = {
        "formulation": "updated_lagrangian_spatial_3d",
        "model_fraction": "half_x_symmetry",
        "method": method,
        "stabilization_mode": mode,
        "full_level": level,
        "grid_nx_ny_nz": [
            problem.half_x_intervals+1,
            problem.y_intervals+1,
            problem.z_intervals+1],
        "nodes": problem.num_nodes,
        "dofs": assembler.num_dofs,
        "pressure_mpa": pressure,
        "continued_from_pressure_mpa": (
            initial_pressure if initial_factor > 0.0 else 0.0),
        "loaded_half_area_mm2": loaded_area,
        "half_model_resultant_n": pressure*loaded_area,
        "shear_modulus_mpa": MU,
        "bulk_modulus_mpa": KAPPA,
        "lame_lambda_mpa": material.lame_lambda,
        "top_center_uz_mm": center_uz,
        "compression_percent": compression,
        "figure_28_visual_reference_percent": REFERENCE_COMPRESSION.get(pressure),
        "minimum_integration_jacobian": float(np.min(jacobian)),
        "maximum_integration_jacobian": float(np.max(jacobian)),
        "minimum_integration_pressure_mpa": float(np.min(recovered_pressure)),
        "maximum_integration_pressure_mpa": float(np.max(recovered_pressure)),
        "loaded_surface_nodes": int(loaded_nodes.size),
        "boundary_enforcement": arguments.boundary_enforcement,
        "penalty_parameter_n_per_mm": penalty_parameter,
        "maximum_bottom_uz_error_mm": float(np.max(np.abs(displacement[bottom, 2]))),
        "maximum_top_tangent_error_mm": float(np.max(np.abs(displacement[top, :2]))),
        "maximum_symmetry_ux_error_mm": float(np.max(np.abs(displacement[symmetry, 0]))),
        "accepted_load_steps": accepted,
        "rejected_load_steps": rejected,
        "newton_records": len(history),
        "integration_partition_error": problem.integration_partition_error,
        "integration_linear_reproduction_error": (
            problem.integration_linear_reproduction_error),
        "integration_gradient_reproduction_error": (
            problem.integration_gradient_reproduction_error),
        "maximum_integration_moment_condition": float(np.max(
            problem.integration_moment_condition)),
        "elapsed_seconds": time.time()-started,
    }
    (folder/"summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)+"\n",
        encoding="utf-8")
    print(
        f"{method} half level={level} p={pressure:g}: "
        f"compression={compression:.6f}%, min(J)={np.min(jacobian):.8f}",
        flush=True)
    print(f"Results: {folder}", flush=True)
    return summary, coefficients


def write_comparison(rows, output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    completed = {}
    for path in output_root.glob("*/summary.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        key = (
            row.get("method"), row.get("full_level"),
            row.get("pressure_mpa"), row.get("boundary_enforcement"))
        completed[key] = row
    for row in rows:
        key = (
            row.get("method"), row.get("full_level"),
            row.get("pressure_mpa"), row.get("boundary_enforcement"))
        completed[key] = row
    rows = sorted(
        completed.values(),
        key=lambda row: (
            row["pressure_mpa"], row["method"], row["full_level"]))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output_root/"half_model_comparison.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pressures = sorted(set(row["pressure_mpa"] for row in rows))
    figure, axes = plt.subplots(
        1, len(pressures), figsize=(5.0*len(pressures), 4.5),
        squeeze=False, constrained_layout=True)
    for axis, pressure in zip(axes[0], pressures):
        for method in METHOD_MODES:
            selected = sorted(
                (row for row in rows if row["method"] == method
                 and row["pressure_mpa"] == pressure),
                key=lambda row: row["full_level"])
            if selected:
                axis.plot(
                    [row["full_level"]+1 for row in selected],
                    [row["compression_percent"] for row in selected],
                    "o-", label=method)
        reference = REFERENCE_COMPRESSION.get(pressure)
        if reference is not None:
            axis.axhline(
                reference, color="black", linestyle="--",
                label="_nolegend_")
        axis.set_title(f"p = {pressure:g} MPa")
        axis.set_xlabel("full-model nodes per 2 mm side")
        axis.set_ylabel("compression [%]")
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.savefig(output_root/"half_model_comparison.png", dpi=230)
    plt.close(figure)


def replot_saved_cases(output_root, levels=None):
    """Regenerate surface contours from saved solutions without re-solving."""
    summaries = sorted(Path(output_root).glob("*/summary.json"))
    if not summaries:
        raise FileNotFoundError(f"no saved cases found below {output_root}")
    for summary_path in summaries:
        folder = summary_path.parent
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if levels is not None and int(summary["full_level"]) not in levels:
            continue
        problem = WangPunchHalfUpdatedGeometry(int(summary["full_level"]))
        problem.create_grid()
        problem.compute_centered_cells()
        nodes = np.loadtxt(folder/"nodes_mm.txt")
        displacement = np.loadtxt(folder/"displacement_mm.txt")
        pressure = np.loadtxt(folder/"integration_pressure_mpa.txt")
        surface_pressure = project_integration_field_to_surface_nodes(
            problem, pressure)
        np.savetxt(folder/"surface_pressure_mpa.txt", surface_pressure)
        grid_shape = structured_grid_shape(problem)
        current_nodes = nodes+displacement
        plot_surface_cloud(
            current_nodes, displacement[:, 2], grid_shape, "$u_z$ [mm]",
            folder/"vertical_displacement_cloud.png", "viridis")
        plot_surface_cloud(
            current_nodes, surface_pressure, grid_shape, "pressure [MPa]",
            folder/"pressure_cloud.png", "coolwarm")
        print(f"Replotted surface contours: {folder}", flush=True)


def export_saved_vtk_cases(output_root, levels=None):
    """Backfill common-interface VTK files from saved punch solutions."""
    summaries = sorted(Path(output_root).glob("*/summary.json"))
    if not summaries:
        raise FileNotFoundError(f"no saved cases found below {output_root}")
    written = []
    for summary_path in summaries:
        folder = summary_path.parent
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        level = int(summary["full_level"])
        if levels is not None and level not in levels:
            continue
        problem = WangPunchHalfUpdatedGeometry(level)
        problem.create_grid()
        problem.compute_centered_cells()
        nodes = np.atleast_2d(np.loadtxt(folder/"nodes_mm.txt"))
        displacement = np.atleast_2d(np.loadtxt(folder/"displacement_mm.txt"))
        integration_pressure = np.atleast_1d(
            np.loadtxt(folder/"integration_pressure_mpa.txt"))
        integration_stress = np.atleast_2d(
            np.loadtxt(folder/"integration_cauchy_stress_mpa.txt"))
        surface_pressure = project_integration_field_to_surface_nodes(
            problem, integration_pressure)
        surface_stress = project_integration_field_to_surface_nodes(
            problem, integration_stress)
        np.savetxt(folder/"surface_pressure_mpa.txt", surface_pressure)
        np.savetxt(folder/"surface_cauchy_stress_mpa.txt", surface_stress)
        output = write_case_vtk(
            folder, nodes, displacement, surface_pressure, surface_stress,
            f"Wang punch half: {folder.name}")
        written.append(output)
        print(f"Wrote VTK fields: {output}", flush=True)
    if not written:
        raise FileNotFoundError(
            f"no saved cases matching levels {sorted(levels)} below {output_root}")
    print(f"Wrote {len(written)} VTK file(s) below {output_root}", flush=True)
    return written


def comma_values(text, cast):
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def solve_method_level(task):
    """Solve one method/mesh group; pressures remain sequential for continuation."""
    arguments, method, level, pressures = task
    print(
        f"[scheduler] started {method} level={level} on pid={os.getpid()}",
        flush=True)
    rows = []
    previous = None
    previous_pressure = 0.0
    for pressure in pressures:
        if arguments.resume_existing:
            pattern = (
                f"{method}-half-level{level}-*-p{pressure:g}MPa-"
                f"{arguments.boundary_enforcement}")
            completed = sorted(arguments.output_root.glob(pattern))
            completed = [
                folder for folder in completed
                if (folder/"summary.json").is_file()
                and (folder/"displacement_coefficients_mm.txt").is_file()]
            if len(completed) > 1:
                raise RuntimeError(
                    f"multiple completed cases match {pattern}: {completed}")
            if completed:
                folder = completed[0]
                summary = json.loads(
                    (folder/"summary.json").read_text(encoding="utf-8"))
                previous = np.loadtxt(folder/"displacement_coefficients_mm.txt")
                previous_pressure = pressure
                rows.append(summary)
                print(
                    f"[scheduler] resumed {method} level={level} "
                    f"p={pressure:g} MPa from {folder}", flush=True)
                continue
        summary, previous = solve_case(
            arguments, method, level, pressure, initial=previous,
            initial_pressure=previous_pressure)
        rows.append(summary)
        previous_pressure = pressure
    print(
        f"[scheduler] finished {method} level={level} on pid={os.getpid()}",
        flush=True)
    return rows


def parallel_tasks(arguments, methods, levels, pressures):
    """Build deterministic groups that preserve per-method pressure continuation."""
    return [
        (arguments, method, level, tuple(pressures))
        for level in levels for method in methods
    ]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--methods", default="NSRKPMDEV")
    result.add_argument("--levels", default="4")
    result.add_argument("--pressures", default="80")
    result.add_argument("--horizon-factor", type=float, default=1.7)
    result.add_argument("--stabilization-scale", type=float, default=1.0)
    result.add_argument(
        "--boundary-enforcement", choices=("penalty", "direct"),
        default="penalty")
    result.add_argument("--penalty-factor", type=float, default=1.0e4)
    result.add_argument("--load-steps", type=int, default=20)
    result.add_argument("--initial-load-increment", type=float)
    result.add_argument("--load-increment-growth", type=float, default=4.0)
    result.add_argument("--maximum-load-increment", type=float, default=0.1)
    result.add_argument("--minimum-load-increment", type=float, default=1.0e-8)
    result.add_argument("--max-iterations", type=int, default=60)
    result.add_argument("--residual-tolerance", type=float, default=1.0e-8)
    result.add_argument("--increment-tolerance", type=float, default=1.0e-10)
    result.add_argument("--higher-tangent-step", type=float, default=1.0e-6)
    result.add_argument(
        "--workers", type=int, default=3,
        help="independent method/mesh processes (default: 3)")
    result.add_argument("--output-root", type=Path, default=HERE/"results_half_ul")
    result.add_argument(
        "--replot-existing", action="store_true",
        help="regenerate surface contours from saved results without solving")
    result.add_argument(
        "--export-vtk-existing", action="store_true",
        help="write VTK fields from saved results without solving")
    result.add_argument(
        "--resume-existing", action="store_true",
        help="reuse completed cases and continue only missing pressures")
    return result


def main():
    arguments = parser().parse_args()
    levels = comma_values(arguments.levels, int)
    if arguments.export_vtk_existing:
        export_saved_vtk_cases(arguments.output_root, set(levels))
        return
    if arguments.replot_existing:
        replot_saved_cases(arguments.output_root, set(levels))
        return
    methods = list(dict.fromkeys(comma_values(arguments.methods, str)))
    if any(method not in METHOD_MODES for method in methods):
        raise ValueError("unknown method in --methods")
    pressures = sorted(comma_values(arguments.pressures, float))
    if arguments.workers < 1:
        raise ValueError("--workers must be positive")
    tasks = parallel_tasks(arguments, methods, levels, pressures)
    worker_count = min(arguments.workers, len(tasks), os.cpu_count() or 1)
    rows = []
    started = time.time()
    print(
        f"Scheduling {len(tasks)} method/mesh groups on {worker_count} "
        f"processes; OPENBLAS_NUM_THREADS={os.environ['OPENBLAS_NUM_THREADS']}",
        flush=True)
    if worker_count == 1:
        grouped_rows = map(solve_method_level, tasks)
        for group in grouped_rows:
            rows.extend(group)
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
                max_workers=worker_count, mp_context=context) as executor:
            for group in executor.map(solve_method_level, tasks):
                rows.extend(group)
    print(
        f"All method/mesh groups completed in {time.time()-started:.3f} s",
        flush=True)
    if rows:
        write_comparison(rows, arguments.output_root)


if __name__ == "__main__":
    main()
