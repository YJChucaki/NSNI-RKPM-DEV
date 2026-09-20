"""3-D nearly-incompressible hyperelastic punch benchmark.

Internal units are mm, N and MPa.  NSRKPMDEV stabilizes the decoupled
isochoric PK2 channel used by the project's 2-D formulation, extending that
idea to three dimensions; it does not use Wang et al.'s Cauchy-stress split.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent/"src"))
sys.path.insert(0, str(ROOT/"incompressible-block-3d"))

from approximation.meshfree import RKPM3D, RKPM3DOptions  # noqa: E402
from assemble import TotalLagrangianRKPMAssembler  # noqa: E402
from core import ComputationalModel  # noqa: E402
from integration import NodalIntegrationData  # noqa: E402
from materials import PunchNeoHookean  # noqa: E402
from solvers.constraints import NonlinearConstraintHandler
from solvers import (  # noqa: E402
    LoadSteppedNewtonSolver,
    NewtonOptions,
    PenaltyConstraints,
)
from assemble.elasticity import assemble_vector_load  # noqa: E402


MU = 80.194
KAPPA = 400889.806
REFERENCE_COMPRESSION = {80.0: 21.0, 160.0: 42.0, 240.0: 58.0, 320.0: 69.0}
METHOD_MODES = {
    "NIRKPM": ("none", 0.0),
    "NSRKPM": ("full", 1.0),
    "NSRKPMDEV": ("isochoric", 1.0),
}


class PunchReference:
    """Structured 2 x 2 x 1 mm physical-node block without ghost nodes."""

    def __init__(self, nodes_per_side: int, horizon_factor: float = 1.7):
        if nodes_per_side < 3 or nodes_per_side % 2 == 0:
            raise ValueError("nodes_per_side must be an odd integer >= 3")
        self.nodes_per_side = int(nodes_per_side)
        self.nodes_through_thickness = (self.nodes_per_side+1)//2
        self.mesh_level = self.nodes_per_side-1
        self.is_quarter_model = False
        self.domain_lower = np.array([-1.0, -1.0, -0.5])
        self.domain_upper = np.array([1.0, 1.0, 0.5])
        self.punch_lower = np.array([-0.5, -0.5])
        self.punch_upper = np.array([0.5, 0.5])
        spacing = 2.0/(self.nodes_per_side-1)
        self.spacing = spacing
        self.horizon = horizon_factor*spacing

    def create_grid(self):
        h = self.spacing
        x = np.linspace(-1.0, 1.0, self.nodes_per_side)
        y = np.linspace(-1.0, 1.0, self.nodes_per_side)
        z = np.linspace(-0.5, 0.5, self.nodes_through_thickness)
        grid = np.meshgrid(x, y, z, indexing="ij")
        self.nodes = np.column_stack([item.ravel() for item in grid])
        self.num_nodes = self.nodes.shape[0]
        tolerance = 1.0e-10*h
        bounds = np.array([1.0, 1.0, 0.5])
        self.physical_flag = np.ones(self.num_nodes, dtype=bool)
        self.physical_indices = np.arange(self.num_nodes, dtype=int)
        self.ghost_indices = np.empty(0, dtype=int)
        self.boundary_flag = self.physical_flag & np.any(
            np.abs(np.abs(self.nodes)-bounds) <= tolerance, axis=1)
        self.boundary_indices = np.flatnonzero(self.boundary_flag)
        self.particle_volume = np.full(self.num_nodes, h**3)

    def compute_integration_cells(self):
        self.integration_volume = np.zeros(self.num_nodes)
        self.integration_first_moment = np.zeros((self.num_nodes, 3))
        self.integration_second_moment = np.zeros((self.num_nodes, 3, 3))
        bounds = np.array([1.0, 1.0, 0.5])
        half = self.spacing/2.0
        for node in self.physical_indices:
            point = self.nodes[node]
            lower = np.maximum(-half, -bounds-point)
            upper = np.minimum(half, bounds-point)
            widths = upper-lower
            first = (lower+upper)/2.0
            diagonal = (lower**2+lower*upper+upper**2)/3.0
            second = np.outer(first, first)
            np.fill_diagonal(second, diagonal)
            self.integration_volume[node] = np.prod(widths)
            self.integration_first_moment[node] = first
            self.integration_second_moment[node] = second

    def setup_geometry(self):
        self.create_grid()
        self.compute_integration_cells()
        integration = NodalIntegrationData(
            self.physical_indices,
            self.integration_volume,
            self.integration_first_moment,
            self.integration_second_moment,
        )
        self.model = ComputationalModel(
            nodes=self.nodes,
            nodal_weights=self.particle_volume,
            integration_data=integration,
        )
        self.approximation = RKPM3D(RKPM3DOptions(
            horizon=self.horizon, order=1)).evaluate(self.model)


class PunchQuarterReference(PunchReference):
    """One-quarter model on [0,1] x [0,1] x [-0.5,0.5] mm."""

    def __init__(self, mesh_level: int, horizon_factor: float = 1.7):
        if mesh_level < 2:
            raise ValueError("quarter-model mesh_level must be at least 2")
        self.quarter_level = int(mesh_level)
        # This initializes h=1/level and level+1 points through thickness.
        super().__init__(2*self.quarter_level+1, horizon_factor)
        self.mesh_level = self.quarter_level
        self.is_quarter_model = True
        self.domain_lower = np.array([0.0, 0.0, -0.5])
        self.domain_upper = np.array([1.0, 1.0, 0.5])
        self.punch_lower = np.array([0.0, 0.0])
        self.punch_upper = np.array([0.5, 0.5])
        self.nodes_per_side = self.quarter_level+1
        self.nodes_through_thickness = self.quarter_level+1

    def create_grid(self):
        h = self.spacing
        x = np.linspace(0.0, 1.0, self.quarter_level+1)
        y = np.linspace(0.0, 1.0, self.quarter_level+1)
        z = np.linspace(-0.5, 0.5, self.quarter_level+1)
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

    def compute_integration_cells(self):
        self.integration_volume = np.zeros(self.num_nodes)
        self.integration_first_moment = np.zeros((self.num_nodes, 3))
        self.integration_second_moment = np.zeros((self.num_nodes, 3, 3))
        half = self.spacing/2.0
        for node in self.physical_indices:
            point = self.nodes[node]
            lower = np.maximum(-half, self.domain_lower-point)
            upper = np.minimum(half, self.domain_upper-point)
            widths = upper-lower
            first = (lower+upper)/2.0
            diagonal = (lower**2+lower*upper+upper**2)/3.0
            second = np.outer(first, first)
            np.fill_diagonal(second, diagonal)
            self.integration_volume[node] = np.prod(widths)
            self.integration_first_moment[node] = first
            self.integration_second_moment[node] = second


def plane_nodes(problem: PunchReference, z: float) -> np.ndarray:
    tolerance = 1.0e-9*problem.spacing
    return problem.physical_indices[
        np.abs(problem.nodes[problem.physical_indices, 2]-z) <= tolerance]


def coordinate_plane_nodes(problem, axis: int, coordinate: float) -> np.ndarray:
    tolerance = 1.0e-9*problem.spacing
    return problem.physical_indices[
        np.abs(problem.nodes[problem.physical_indices, axis]-coordinate)
        <= tolerance]


def build_boundary_penalty(problem, penalty_parameter: float):
    """Bottom uz=0 and top ux=uy=0 on reconstructed RKPM displacement."""
    specifications = [(node, 2) for node in plane_nodes(problem, -0.5)]
    specifications += [
        (node, component)
        for node in plane_nodes(problem, 0.5) for component in (0, 1)]
    if problem.is_quarter_model:
        specifications += [
            (node, 0) for node in coordinate_plane_nodes(problem, 0, 0.0)]
        specifications += [
            (node, 1) for node in coordinate_plane_nodes(problem, 1, 0.0)]
    # Intersections such as top/x-symmetry prescribe the same component twice.
    specifications = list(dict.fromkeys(specifications))
    rows, columns, values = [], [], []
    for row, (node, component) in enumerate(specifications):
        support = problem.approximation.supports[node]
        rows.extend([row]*support.size)
        columns.extend((3*support+component).tolist())
        values.extend(problem.approximation.values[node].tolist())
    matrix = coo_matrix(
        (values, (rows, columns)),
        shape=(len(specifications), 3*problem.num_nodes)).tocsr()
    return PenaltyConstraints(matrix, np.zeros(matrix.shape[0]), penalty_parameter)


def build_punch_load(problem, pressure_mpa: float):
    loaded = []
    integrated_area = 0.0
    load_weights = np.zeros(problem.num_nodes)
    load_values = np.zeros((problem.num_nodes, 3))
    half = problem.spacing/2.0
    for node in plane_nodes(problem, 0.5):
        x, y, _ = problem.nodes[node]
        wx = max(0.0, min(x+half, problem.punch_upper[0])
                 - max(x-half, problem.punch_lower[0]))
        wy = max(0.0, min(y+half, problem.punch_upper[1])
                 - max(y-half, problem.punch_lower[1]))
        area = wx*wy
        if area <= 0.0:
            continue
        load_weights[node] = area
        load_values[node, 2] = -pressure_mpa
        loaded.append(node)
        integrated_area += area
    loaded = np.asarray(loaded, dtype=int)
    external = assemble_vector_load(
        problem.num_nodes, 3,
        problem.approximation.supports, problem.approximation.values,
        load_weights, load_values, loaded)
    return external, loaded, integrated_area


def reconstruct(problem, coefficients):
    values = np.zeros_like(coefficients)
    for node in problem.physical_indices:
        support = problem.approximation.supports[node]
        values[node] = problem.approximation.values[node] @ coefficients[support]
    return values


def prolong_initial_field(problem, result_folder: Path):
    """Interpolate a completed coarse displacement field to new coefficients."""
    folder = Path(result_folder)
    nodes = np.loadtxt(folder/"nodes_mm.txt")
    displacement = np.loadtxt(folder/"displacement_mm.txt")
    if nodes.shape != displacement.shape or nodes.shape[1] != 3:
        raise ValueError("initial field nodes/displacement must both be n-by-3")
    axes = [np.unique(np.round(nodes[:, axis], 12)) for axis in range(3)]
    if np.prod([item.size for item in axes]) != nodes.shape[0]:
        raise ValueError("initial field must be a complete structured grid")
    lookup = {tuple(np.round(point, 12)): value
              for point, value in zip(nodes, displacement)}
    field = np.empty(tuple(item.size for item in axes)+(3,))
    for i, x in enumerate(axes[0]):
        for j, y in enumerate(axes[1]):
            for k, z in enumerate(axes[2]):
                field[i, j, k] = lookup[(x, y, z)]
    interpolator = RegularGridInterpolator(
        tuple(axes), field, method="linear", bounds_error=True)
    target = np.asarray(interpolator(problem.nodes), dtype=float)
    rows, columns, values = [], [], []
    for node in problem.physical_indices:
        support = problem.approximation.supports[node]
        rows.extend([node]*support.size)
        columns.extend(support.tolist())
        values.extend(problem.approximation.values[node].tolist())
    reconstruction = coo_matrix(
        (values, (rows, columns)),
        shape=(problem.num_nodes, problem.num_nodes)).tocsr()
    coefficients = np.column_stack([
        spsolve(reconstruction, target[:, component])
        for component in range(3)])
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("coarse-field prolongation produced non-finite coefficients")
    return coefficients


def recover_fields(problem, coefficients, material):
    pressure = np.full(problem.num_nodes, np.nan)
    jacobian = np.full(problem.num_nodes, np.nan)
    for node in problem.physical_indices:
        support = problem.approximation.supports[node]
        F = np.eye(3)+coefficients[support].T @ problem.approximation.gradients[node]
        response = material.evaluate(F)
        sigma = F @ response.second_piola @ F.T/response.jacobian
        pressure[node] = -np.trace(sigma)/3.0
        jacobian[node] = response.jacobian
    return pressure, jacobian


def solve_adaptive(assembler, load, fixed, penalty, args, initial=None,
                   initial_factor: float = 0.0):
    """Adaptively load the case from ``initial_factor`` toward 1.

    ``initial_factor`` aligns the starting load factor with an optional
    initial displacement field: when continuing from a lower-pressure
    solution, the field balances ``initial_factor`` times the current load,
    so starting the factor there (instead of 0) keeps the first Newton
    guess consistent with its target.
    """
    if initial is None:
        initial_factor = 0.0
    if not 0.0 <= initial_factor < 1.0:
        raise ValueError("initial_factor must lie in [0, 1)")
    displacement = (np.zeros((assembler.num_nodes, 3)) if initial is None
                    else initial.copy())
    history, factor, increment = [], initial_factor, 1.0/args.load_steps
    accepted = rejected = 0
    while factor < 1.0-1.0e-14:
        target = min(1.0, factor+increment)
        solver = LoadSteppedNewtonSolver(
            assembler,
            target*load,
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed,
                penalty_constraints=penalty,
            ),
            options=NewtonOptions(
                load_steps=1, maximum_iterations=args.max_iterations,
                residual_tolerance=args.residual_tolerance,
                increment_tolerance=args.increment_tolerance),
        )
        try:
            result = solver.solve(displacement)
        except RuntimeError:
            increment *= 0.5
            rejected += 1
            if increment < args.minimum_load_increment:
                raise
            print(
                f"  rejected target {target:.6f}; "
                f"retry increment={increment:.3e}", flush=True)
            continue
        displacement = result.displacement_coefficients
        accepted += 1
        history.extend(replace(item, load_step=accepted, load_factor=target)
                       for item in result.iterations)
        factor = target
        increment = min(args.maximum_load_increment, 1.4*increment)
        print(f"  accepted {factor:.6f}; records={len(result.iterations)}", flush=True)
    return displacement, tuple(history), accepted, rejected


def center_top_node(problem):
    target = np.array([0.0, 0.0, 0.5])
    return int(np.argmin(np.linalg.norm(problem.nodes-target, axis=1)))


def plot_cloud(problem, displacement, field, label, path, cmap="viridis"):
    indices = problem.physical_indices
    current = problem.nodes[indices]+displacement[indices]
    values = field[indices]
    figure = plt.figure(figsize=(7.0, 6.0), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    dots = axis.scatter(
        current[:, 0], current[:, 1], current[:, 2], c=values,
        cmap=cmap, s=max(3, 5000/indices.size), depthshade=False)
    axis.set_box_aspect((2, 2, 1))
    axis.set_axis_off()
    figure.colorbar(dots, ax=axis, shrink=0.72, pad=0.01, label=label)
    figure.savefig(path, dpi=240, transparent=True)
    plt.close(figure)


def write_history(path, history):
    fields = tuple(history[0].__dataclass_fields__) if history else ()
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows({key: getattr(item, key) for key in fields}
                             for item in history)


def solve_case(args, method, nodes_per_side, pressure, initial=None,
               initial_factor=None):
    started = time.time()
    problem = (
        PunchQuarterReference(nodes_per_side, args.horizon_factor)
        if args.quarter else
        PunchReference(nodes_per_side, args.horizon_factor))
    problem.setup_geometry()
    if initial is None and args.initial_field is not None:
        initial = prolong_initial_field(problem, args.initial_field)
    if initial_factor is None:
        # First case of a chain: align the starting load factor with the
        # pressure of the supplied initial field (if any), otherwise 0.
        initial_factor = (
            args.initial_pressure/pressure
            if (initial is not None and args.initial_pressure is not None)
            else 0.0)
    if args.poisson_ratio is None:
        bulk_modulus = KAPPA
    else:
        nu = args.poisson_ratio
        if not 0.0 < nu < 0.5:
            raise ValueError("poisson_ratio must lie in (0, 0.5)")
        bulk_modulus = (
            2.0*MU*(1.0+nu)/(3.0*(1.0-2.0*nu)))
    material = PunchNeoHookean(MU, bulk_modulus)
    mode, scale = METHOD_MODES[method]
    assembler = TotalLagrangianRKPMAssembler(
        problem.model, problem.approximation, material,
        stabilization_mode=mode,
        stabilization_scale=scale*args.stabilization_scale,
        higher_tangent_step=args.higher_tangent_step)
    # penalty has units N/mm; kappa*h supplies the correct scale.
    penalty_parameter = args.penalty_factor*KAPPA*problem.spacing
    penalty = build_boundary_penalty(problem, penalty_parameter)
    load, loaded, loaded_area = build_punch_load(problem, pressure)
    coefficients, history, accepted, rejected = solve_adaptive(
        assembler, load, np.empty(0, dtype=int), penalty, args, initial,
        initial_factor)
    displacement = reconstruct(problem, coefficients)
    recovered_pressure, jacobian = recover_fields(problem, coefficients, material)
    center = center_top_node(problem)
    uz = float(displacement[center, 2])
    compression = -100.0*uz  # initial height is 1 mm
    bottom = plane_nodes(problem, -0.5)
    top = plane_nodes(problem, 0.5)
    bottom_uz_error = float(np.max(np.abs(displacement[bottom, 2])))
    top_tangent_error = float(np.max(np.abs(displacement[top, :2])))
    case_name = (
        f"{method}-quarter-level{problem.mesh_level}-"
        f"{problem.nodes_per_side}x{problem.nodes_per_side}x"
        f"{problem.nodes_through_thickness}-p{pressure:g}MPa"
        if args.quarter else
        f"{method}-{nodes_per_side}x{nodes_per_side}x"
        f"{problem.nodes_through_thickness}-p{pressure:g}MPa")
    if args.poisson_ratio is not None:
        case_name += f"-nu{args.poisson_ratio:g}"
    folder = args.output_root/case_name
    folder.mkdir(parents=True, exist_ok=True)
    physical = problem.physical_indices
    np.savetxt(folder/"nodes_mm.txt", problem.nodes[physical])
    np.savetxt(folder/"displacement_mm.txt", displacement[physical])
    np.savetxt(folder/"displacement_coefficients_mm.txt", coefficients[physical])
    np.savetxt(folder/"pressure_mpa.txt", recovered_pressure[physical])
    np.savetxt(folder/"jacobian.txt", jacobian[physical])
    write_history(folder/"newton_history.csv", history)
    plot_cloud(problem, displacement, displacement[:, 2], "$u_z$ [mm]",
               folder/"vertical_displacement_cloud.png")
    plot_cloud(problem, displacement, recovered_pressure, "pressure [MPa]",
               folder/"pressure_cloud.png", cmap="coolwarm")
    summary = {
        "method": method, "nodes_per_side": nodes_per_side,
        "mesh_level": problem.mesh_level,
        "model_fraction": "quarter" if args.quarter else "full",
        "nodes_through_thickness": problem.nodes_through_thickness,
        "physical_nodes": int(physical.size), "pressure_mpa": pressure,
        "loaded_area_mm2": loaded_area,
        "resultant_force_n": pressure*loaded_area,
        "top_center_uz_mm": uz, "compression_percent": compression,
        "reference_compression_percent": REFERENCE_COMPRESSION.get(pressure),
        "minimum_jacobian": float(np.nanmin(jacobian)),
        "maximum_jacobian": float(np.nanmax(jacobian)),
        "minimum_pressure_mpa": float(np.nanmin(recovered_pressure)),
        "maximum_pressure_mpa": float(np.nanmax(recovered_pressure)),
        "boundary_enforcement": "penalty on reconstructed displacement",
        "symmetry_boundary_enforcement": (
            "penalty: x=0 ux=0; y=0 uy=0" if args.quarter else "none"),
        "ghost_nodes": 0,
        "maximum_bottom_uz_error_mm": bottom_uz_error,
        "maximum_top_tangential_error_mm": top_tangent_error,
        "penalty_parameter_n_per_mm": penalty_parameter,
        "stabilization_channel": (
            "none" if method == "NIRKPM" else
            "full PK2" if method == "NSRKPM" else
            "decoupled isochoric PK2: mu*J^(-2/3)*(I-I1*Cinv/3)"),
        "accepted_load_steps": accepted, "rejected_load_steps": rejected,
        "newton_records": len(history), "elapsed_seconds": time.time()-started,
    }
    (folder/"summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"{method} level={problem.mesh_level} p={pressure:g}: "
          f"compression={compression:.6g}%")
    return summary, coefficients


def plot_convergence(rows, output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root/"convergence_comparison.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pressures = sorted(set(row["pressure_mpa"] for row in rows))
    figure, axes = plt.subplots(1, len(pressures), figsize=(5*len(pressures), 4.4),
                               squeeze=False, constrained_layout=True)
    for axis, pressure in zip(axes[0], pressures):
        for method in METHOD_MODES:
            selected = sorted(
                (row for row in rows if row["method"] == method
                 and row["pressure_mpa"] == pressure),
                key=lambda row: row["nodes_per_side"])
            if selected:
                axis.plot([row["nodes_per_side"] for row in selected],
                          [row["compression_percent"] for row in selected],
                          "o-", label=method)
        if pressure in REFERENCE_COMPRESSION:
            axis.axhline(REFERENCE_COMPRESSION[pressure], color="black",
                         linestyle="--", label="Figure 28 visual reference")
        axis.set_title(f"p = {pressure:g} MPa")
        axis.set_xlabel("nodes per side")
        axis.set_ylabel("compression [%]")
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.savefig(output_root/"convergence_comparison.png", dpi=220)
    plt.close(figure)


def comma_numbers(text, cast=float):
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--methods", default="NIRKPM,NSRKPM,NSRKPMDEV")
    result.add_argument("--levels", default="9,17,33")
    result.add_argument("--pressures", default="80,160,240,320")
    result.add_argument("--horizon-factor", type=float, default=1.7)
    result.add_argument(
        "--poisson-ratio", type=float, default=None,
        help="override the bulk modulus using this nu while holding the "
             "shear modulus fixed (default None = kappa=400889.806 MPa, "
             "the near-incompressible benchmark); result folders then get a "
             "-nu<value> suffix")
    result.add_argument("--stabilization-scale", type=float, default=1.0)
    result.add_argument("--penalty-factor", type=float, default=1.0e4)
    result.add_argument("--load-steps", type=int, default=20)
    result.add_argument("--maximum-load-increment", type=float, default=0.1)
    result.add_argument("--minimum-load-increment", type=float, default=1.0e-7)
    result.add_argument("--max-iterations", type=int, default=60)
    result.add_argument("--residual-tolerance", type=float, default=1.0e-8)
    result.add_argument("--increment-tolerance", type=float, default=1.0e-10)
    result.add_argument("--higher-tangent-step", type=float, default=1.0e-7)
    result.add_argument("--output-root", type=Path, default=HERE/"results")
    result.add_argument(
        "--quarter", action="store_true",
        help="use the x>=0, y>=0 one-quarter symmetry model; --levels then "
             "means intervals per 1 mm side")
    result.add_argument(
        "--initial-field", type=Path,
        help="completed coarse result folder used to interpolate an initial "
             "displacement field for mesh continuation")
    result.add_argument(
        "--initial-pressure", type=float, default=None,
        help="pressure (MPa) of --initial-field; used to align the starting "
             "load factor of the first pressure case as "
             "initial_pressure/pressure so the seeded field is consistent "
             "with its first target load step")
    return result


def main():
    args = parser().parse_args()
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if any(item not in METHOD_MODES for item in methods):
        raise ValueError("unknown method in --methods")
    levels = comma_numbers(args.levels, int)
    pressures = comma_numbers(args.pressures, float)
    rows = []
    for method in methods:
        for level in levels:
            previous = None
            previous_pressure = None
            for pressure in pressures:
                # Continuing from a lower-pressure solution: its field
                # balances previous_pressure/pressure of the current load,
                # so the adaptive factor must start there, not at 0.
                initial_factor = (
                    None if previous is None
                    else previous_pressure/pressure)
                summary, previous = solve_case(
                    args, method, level, pressure, initial=previous,
                    initial_factor=initial_factor)
                previous_pressure = pressure
                rows.append(summary)
    if len(rows) > 1:
        plot_convergence(rows, args.output_root)


if __name__ == "__main__":
    main()
