"""Shared field archives, histories and plots for all twist discretizations."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault("MPLCONFIGDIR", "/tmp/nsni-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from twist_geometry import top_target_displacement
from data_io.vtk import validate_vtu, write_point_data_vtu_3d
from export_twist_vtk_series import export_vtk_series, save_load_step_fields


def stress_to_voigt(stress: np.ndarray) -> np.ndarray:
    return np.column_stack((
        stress[:, 0, 0], stress[:, 1, 1], stress[:, 2, 2],
        stress[:, 0, 1], stress[:, 1, 2], stress[:, 0, 2],
    ))


def write_history(path: Path, history: tuple[ULNewtonIteration, ...]) -> None:
    fields = (
        "load_step", "load_factor", "iteration", "residual_norm",
        "relative_residual", "increment_norm", "step_length",
        "minimum_jacobian",
    )
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {name: getattr(item, name) for name in fields} for item in history)


def plot_surface_cloud(
        coordinates: np.ndarray,
        values: np.ndarray,
        shape: tuple[int, int, int] | None,
        grid_indices: np.ndarray | None,
        label: str,
        path: Path,
        cmap: str,
        cells: tuple[object, ...] = (),
        ) -> None:
    lower = float(np.min(values))
    upper = float(np.max(values))
    if np.isclose(lower, upper):
        padding = max(1.0, abs(lower)) * 1.0e-12
        lower, upper = lower - padding, upper + padding
    norm = Normalize(vmin=lower, vmax=upper)
    color_map = plt.get_cmap(cmap)
    figure = plt.figure(figsize=(8.2, 5.4), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    if shape is not None:
        if grid_indices is None:
            raise RuntimeError("structured grid indices are missing")
        coordinate_grid = np.empty(shape + (3,))
        value_grid = np.empty(shape)
        coordinate_grid[tuple(grid_indices.T)] = np.asarray(coordinates)
        value_grid[tuple(grid_indices.T)] = np.asarray(values)
        faces = (
            (coordinate_grid[0], value_grid[0]),
            (coordinate_grid[-1], value_grid[-1]),
            (coordinate_grid[:, 0], value_grid[:, 0]),
            (coordinate_grid[:, -1], value_grid[:, -1]),
            (coordinate_grid[:, :, 0], value_grid[:, :, 0]),
            (coordinate_grid[:, :, -1], value_grid[:, :, -1]),
        )
        for points, face_values in faces:
            axis.plot_surface(
                points[..., 0], points[..., 1], points[..., 2],
                facecolors=color_map(norm(face_values)), linewidth=0.0,
                antialiased=True, shade=False)
    else:
        face_templates = {
            "tetra": ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0)),
            "hexahedron": (
                (0, 1, 2, 3), (4, 7, 6, 5),
                (0, 4, 5, 1), (1, 5, 6, 2),
                (2, 6, 7, 3), (3, 7, 4, 0),
            ),
        }
        face_counts: dict[tuple[int, ...], tuple[int, np.ndarray]] = {}
        for block in cells:
            templates = face_templates.get(block.cell_type)
            if templates is None:
                continue
            for connectivity in block.connectivity:
                for template in templates:
                    face = np.asarray(connectivity[list(template)], dtype=int)
                    key = tuple(sorted(int(node) for node in face))
                    count, _ = face_counts.get(key, (0, face))
                    face_counts[key] = (count+1, face)
        triangles = []
        for count, face in face_counts.values():
            if count != 1:
                continue
            if len(face) == 3:
                triangles.append(face)
            else:
                triangles.extend((face[[0, 1, 2]], face[[0, 2, 3]]))
        if not triangles:
            raise ValueError("mesh has no supported exterior surface faces")
        triangles = np.asarray(triangles, dtype=int)
        face_values = np.mean(np.asarray(values)[triangles], axis=1)
        collection = Poly3DCollection(
            np.asarray(coordinates)[triangles],
            facecolors=color_map(norm(face_values)),
            linewidths=0.0, antialiased=True)
        axis.add_collection3d(collection)
        coordinate_array = np.asarray(coordinates)
        axis.auto_scale_xyz(
            coordinate_array[:, 0], coordinate_array[:, 1],
            coordinate_array[:, 2])
    axis.set_box_aspect((1, 1, 6), zoom=1.0)
    axis.view_init(elev=18.0, azim=34.0)
    axis.set_axis_off()
    scalar_map = ScalarMappable(norm=norm, cmap=color_map)
    scalar_map.set_array(values)
    figure.colorbar(scalar_map, ax=axis, shrink=0.72, pad=0.01, label=label)
    figure.savefig(path, dpi=220, transparent=True)
    plt.close(figure)


def save_case_result(result, output_root=None, *, recover, project, measure,
                     integration_points, integration_weights, metadata):
    """Write compact fields, histories, VTK, plots, and reproducibility data."""
    config = result.config
    root = config.output_root if output_root is None else Path(output_root)
    angle_degrees = np.degrees(config.twist_radians)
    folder = root / (
        f"{config.method}-UL-{config.mesh_path.stem}-"
        f"{result.setup.discretization.resolution_label}-"
        f"{angle_degrees:g}deg-{config.boundary_enforcement}"
    )
    folder.mkdir(parents=True, exist_ok=True)
    stress_ip = stress_to_voigt(result.sigma)
    pressure_node = project(result.setup, result.pressure)
    stress_node = project(result.setup, stress_ip)
    np.savez_compressed(
        folder / "fields.npz",
        nodes=result.setup.model.nodes,
        integration_points=integration_points,
        displacement_coefficients=result.u,
        displacement=result.u_node,
        integration_displacement=result.u_ip,
        integration_jacobian=result.J,
        integration_pressure=result.pressure,
        integration_cauchy_stress=stress_ip,
    )
    np.savetxt(folder / "nodes_mm.txt", result.setup.model.nodes)
    write_history(folder / "newton_history.csv", result.history)
    vtk = folder / "displacement_pressure_fields.vtu"
    write_point_data_vtu_3d(
        vtk,
        result.setup.model.nodes,
        result.u_node,
        pressure_node,
        stress_node,
        f"square bar finite torsion: {folder.name}",
        cells=result.setup.discretization.geometry.cells,
    )
    validate_vtu(vtk)

    factors = [0.0]
    displacements = [np.zeros_like(result.setup.model.nodes)]
    pressures = [np.zeros(result.setup.model.number_of_nodes)]
    stresses = [np.zeros((result.setup.model.number_of_nodes, 6))]
    load_rows = []
    for state in result.load_states:
        u_node, _, jacobian, sigma, pressure, energy = recover(
            result.setup, state.coefficients)
        factors.append(state.load_factor)
        displacements.append(u_node)
        pressures.append(project(result.setup, pressure))
        stresses.append(project(result.setup, stress_to_voigt(sigma)))
        torque, strain_energy = measure(result.setup, state.coefficients, state.load_factor)
        load_rows.append({
            "load_factor": state.load_factor,
            "twist_angle_degrees": angle_degrees * state.load_factor,
            "reaction_torque_n_mm": torque,
            "strain_energy_n_mm": strain_energy,
            "minimum_jacobian": float(np.min(jacobian)),
            "maximum_jacobian": float(np.max(jacobian)),
        })
    save_load_step_fields(
        folder,
        np.asarray(factors),
        np.asarray(displacements),
        np.asarray(pressures),
        np.asarray(stresses),
        cells=result.setup.discretization.geometry.cells,
    )
    with (folder / "torque_twist_history.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        fields = (
            "load_factor", "twist_angle_degrees", "reaction_torque_n_mm",
            "strain_energy_n_mm", "minimum_jacobian", "maximum_jacobian",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(load_rows)
    if config.write_load_step_vtk:
        export_vtk_series(folder, angle_degrees)

    current = result.setup.model.nodes + result.u_node
    plot_surface_cloud(
        current, result.u_node[:, 2], result.setup.discretization.grid_shape,
        result.setup.discretization.grid_indices,
        "$u_z$ [mm]", folder / "axial_displacement_cloud.png", "viridis",
        cells=result.setup.discretization.geometry.cells)
    plot_surface_cloud(
        current, pressure_node, result.setup.discretization.grid_shape,
        result.setup.discretization.grid_indices,
        "pressure [MPa]", folder / "pressure_cloud.png", "coolwarm",
        cells=result.setup.discretization.geometry.cells)

    torque, strain_energy = measure(result.setup, result.u, 1.0)
    top = result.setup.model.node_sets["z_max"]
    bottom = result.setup.model.node_sets["z_min"]
    target = top_target_displacement(
        result.setup.model, 1.0, config.twist_radians)
    summary = {
        "framework": "src-only",
        "formulation": "updated_lagrangian_spatial_3d",
        "benchmark": "square_bar_finite_torsion",
        "method": config.method,
        "boundary_enforcement": config.boundary_enforcement,
        "linear_solver": "PardisoLinearSystemSolver",
        "linear_solver_threads": config.linear_solver_threads,
        "assembly_backend": result.setup.assembler.assembly_backend_used,
        "assembly_threads": result.setup.assembler.assembly_threads,
        "assembly_calls": getattr(
            result.setup.assembler, "assembly_call_count", None),
        "assembly_seconds": getattr(
            result.setup.assembler, "assembly_seconds", None),
        "mesh": str(config.mesh_path),
        "mesh_layout": ("structured" if result.setup.discretization.is_structured
                        else "unstructured"),
        "grid_nx_ny_nz": (None if result.setup.discretization.grid_shape is None
                           else list(result.setup.discretization.grid_shape)),
        "nodes": result.setup.model.number_of_nodes,
        "dofs": result.setup.assembler.num_dofs,
        "length_mm": 6.0,
        "cross_section_mm": [1.0, 1.0],
        "twist_angle_degrees": angle_degrees,
        "twist_angle_radians": config.twist_radians,
        "shear_modulus_mpa": config.shear_modulus,
        "bulk_modulus_mpa": config.bulk_modulus,
        "poisson_ratio": (
            (3.0 * config.bulk_modulus - 2.0 * config.shear_modulus)
            / (2.0 * (3.0 * config.bulk_modulus + config.shear_modulus))),
        "penalty_parameter_n_per_mm": result.setup.alpha_pen,
        "reaction_torque_n_mm": torque,
        "strain_energy_n_mm": strain_energy,
        "minimum_integration_jacobian": float(np.min(result.J)),
        "maximum_integration_jacobian": float(np.max(result.J)),
        "mean_integration_jacobian": float(np.average(
            result.J,
            weights=integration_weights)),
        "minimum_integration_pressure_mpa": float(np.min(result.pressure)),
        "maximum_integration_pressure_mpa": float(np.max(result.pressure)),
        "maximum_bottom_displacement_error_mm": float(np.max(
            np.abs(result.u_node[bottom]))),
        "maximum_top_prescribed_displacement_error_mm": float(np.max(
            np.abs(result.u_node[top] - target))),
        "accepted_load_steps": result.accepted_steps,
        "rejected_load_steps": result.rejected_steps,
        "nominal_load_steps": config.load_steps,
        "initial_load_increment": config.initial_load_increment,
        "minimum_load_increment": config.minimum_load_increment,
        "maximum_load_increment": config.maximum_load_increment,
        "target_newton_iterations": config.target_newton_iterations,
        "minimum_load_growth": config.minimum_load_growth,
        "maximum_load_growth": config.maximum_load_growth,
        "load_failure_reduction": config.load_failure_reduction,
        "newton_records": len(result.history),
    }
    summary.update(metadata)
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return folder
