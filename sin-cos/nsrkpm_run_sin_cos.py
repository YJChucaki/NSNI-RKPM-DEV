"""Sinusoidal manufactured-solution example for NIRKPM / NSRKPM / NSRKPMDEV.

Uniform meshes on ``[-1, 1]^2`` with ghost layers, linear basis, sinusoidal
manufactured solution and a selectable Poisson ratio (default 0.4999).  Result
folders are named ``<method>-uniform-mesh_<level>-linear_ghost_True_nu<nu>`` so
that runs with different Poisson ratios do not overwrite each other.
"""

import argparse
import json
import os
import re
import time

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
import nsni_pd_libs as ns


dx_base = 0.2
num_refinement_list = [0, 1, 2, 3]
solver_list = ['NIRKPM', 'NSRKPM', 'NSRKPMDEV']
N_order = 1
order = 'linear'
with_ghost_layer = True
E = 1e5
nu = 0.4999
influence_function = 'B-spline'
max_possible_neighbors = 400


def build_bc_polygons(num_fictitious_layers, h):
    """Ghost-layer strips around the four edges plus the four corners."""
    if num_fictitious_layers == 0:
        tolerance = h/3.0
        polygons = np.array([
            [(-1.0-tolerance, -1.0-tolerance),
             (-1.0+tolerance, -1.0-tolerance),
             (-1.0+tolerance, 1.0+tolerance),
             (-1.0-tolerance, 1.0+tolerance),
             (-1.0-tolerance, -1.0-tolerance)],
            [(1.0-tolerance, -1.0-tolerance),
             (1.0+tolerance, -1.0-tolerance),
             (1.0+tolerance, 1.0+tolerance),
             (1.0-tolerance, 1.0+tolerance),
             (1.0-tolerance, -1.0-tolerance)],
            [(-1.0-tolerance, -1.0-tolerance),
             (1.0+tolerance, -1.0-tolerance),
             (1.0+tolerance, -1.0+tolerance),
             (-1.0-tolerance, -1.0+tolerance),
             (-1.0-tolerance, -1.0-tolerance)],
            [(-1.0-tolerance, 1.0-tolerance),
             (1.0+tolerance, 1.0-tolerance),
             (1.0+tolerance, 1.0+tolerance),
             (-1.0-tolerance, 1.0+tolerance),
             (-1.0-tolerance, 1.0-tolerance)],
        ])
        coordinates = np.tile(np.array([0, 1]), (4, 1))
        return polygons, coordinates
    gx = num_fictitious_layers*h
    gy = num_fictitious_layers*h
    BC_xN = [(-1.0-gx, -1.0), (-1.0, -1.0), (-1.0, 1.0), (-1.0-gx, 1.0), (-1.0-gx, -1.0)]
    BC_xP = [(1.0, -1.0), (1.0+gx, -1.0), (1.0+gx, 1.0), (1.0, 1.0), (1.0, -1.0)]
    BC_yN = [(-1.0, -1.0-gy), (1.0, -1.0-gy), (1.0, -1.0), (-1.0, -1.0), (-1.0, -1.0-gy)]
    BC_yP = [(-1.0, 1.0), (1.0, 1.0), (1.0, 1.0+gy), (-1.0, 1.0+gy), (-1.0, 1.0)]
    BC_xNyN = [(-1.0-gx, -1.0-gy), (-1.0, -1.0-gy), (-1.0, -1.0), (-1.0-gx, -1.0), (-1.0-gx, -1.0-gy)]
    BC_xPyN = [(1.0, -1.0-gy), (1.0+gx, -1.0-gy), (1.0+gx, -1.0), (1.0, -1.0), (1.0, -1.0-gy)]
    BC_xNyP = [(-1.0-gx, 1.0), (-1.0, 1.0), (-1.0, 1.0+gy), (-1.0-gx, 1.0+gy), (-1.0-gx, 1.0)]
    BC_xPyP = [(1.0, 1.0), (1.0+gx, 1.0), (1.0+gx, 1.0+gy), (1.0, 1.0+gy), (1.0, 1.0)]
    polygons = np.array([BC_xN, BC_xP, BC_yN, BC_yP,
                         BC_xNyN, BC_xPyN, BC_xNyP, BC_xPyP])
    coordinates = np.tile(np.array([0, 1]), (8, 1))
    return polygons, coordinates


def build_problem(
        solver_class, refinement, nu_value, horizon_factor=1.7,
        ghost_layer=True, gradient_mode='explicit'):
    num_fictitious_layers = N_order+1 if ghost_layer else 0
    h = dx_base/2**refinement
    horizon = horizon_factor*h
    polygons, coordinates = build_bc_polygons(num_fictitious_layers, h)
    kwargs = dict(
        square_length_x_negative=1.0, square_length_x_positive=1.0,
        square_length_y_negative=1.0, square_length_y_positive=1.0,
        base_grid_spacing_x=dx_base, base_grid_spacing_y=dx_base,
        Num_refinement=refinement, horizon=horizon,
        Num_fictitious_layers_in_x_negative=num_fictitious_layers,
        Num_fictitious_layers_in_x_positive=num_fictitious_layers,
        Num_fictitious_layers_in_y_negative=num_fictitious_layers,
        Num_fictitious_layers_in_y_positive=num_fictitious_layers,
        Grid_perturbation_scale=0.0, Young_modulus=E, Poisson_ratio=nu_value,
        Exact_problem_info=('sinusoidal', np.array([1.0])),
        Influence_function=influence_function,
        Max_possible_neighbors=max_possible_neighbors,
        List_of_vertices_for_bc=polygons,
        List_of_coordinates_for_bc=coordinates,
        Convergence_criterion=1e-8, Max_solver_iterations=1,
        order_of_accuracy=N_order, Steps_btw_jacobian_eval=1,
        Use_linearized_model=True)
    if solver_class is not ns.NIRKPM:
        kwargs['Stabilization_scale'] = 1.0
        kwargs['Gradient_mode'] = gradient_mode
    return solver_class(**kwargs)


def main():
    parser = argparse.ArgumentParser(
        description='Run the sinusoidal manufactured-solution example.')
    parser.add_argument('--levels', type=int, nargs='+', default=None,
                        help='Refinement levels to run (default: all).')
    parser.add_argument('--methods', nargs='+', choices=solver_list, default=None,
                        help='Methods to run (default: all).')
    parser.add_argument('--nu', type=float, default=nu,
                        help='Poisson ratio (default: %g).' % nu)
    parser.add_argument('--horizon-factor', type=float, default=1.7,
                        help='Interaction-horizon radius divided by h (default: 1.7).')
    parser.add_argument('--boundary-enforcement', choices=('lagrange', 'penalty', 'direct'),
                        default='lagrange', help='Dirichlet enforcement method.')
    parser.add_argument('--penalty-factor', type=float, default=1.0e4,
                        help='Dimensionless factor multiplying E (default: 1e4).')
    parser.add_argument('--output-root', type=Path, default=Path('.'),
                        help='Directory receiving result folders (default: current directory).')
    parser.add_argument('--ghost-layer', action=argparse.BooleanOptionalAction,
                        default=with_ghost_layer,
                        help='Use exterior ghost particles (default: true).')
    parser.add_argument('--stabilization-gradient', choices=('implicit', 'explicit'),
                        default='explicit',
                        help='Gradient used by NSNI Taylor stabilization (default: explicit).')
    arguments = parser.parse_args()
    levels = arguments.levels if arguments.levels is not None else num_refinement_list
    methods = arguments.methods if arguments.methods is not None else solver_list
    nu_value = arguments.nu
    if arguments.horizon_factor <= 0.0:
        raise ValueError('horizon factor must be positive')
    if arguments.penalty_factor <= 0.0:
        raise ValueError('penalty factor must be positive')
    output_root = arguments.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    penalty_parameter = arguments.penalty_factor*E

    print('Sinusoidal manufactured solution '
          '(E=%g, nu=%g, dx_base=%g, horizon/h=%g, boundary=%s, ghost=%s)'
          % (E, nu_value, dx_base, arguments.horizon_factor,
             arguments.boundary_enforcement, arguments.ghost_layer))
    results = {}
    for refinement in levels:
        h = dx_base/2**refinement
        for solver_class, name in [
                (ns.NIRKPM, 'NIRKPM'),
                (ns.NSRKPM, 'NSRKPM'),
                (ns.NSRKPMDEV, 'NSRKPMDEV')]:
            if name not in methods:
                continue
            t0 = time.time()
            problem = build_problem(
                solver_class, refinement, nu_value, arguments.horizon_factor,
                arguments.ghost_layer, arguments.stabilization_gradient)
            problem.setup_problem()
            if arguments.boundary_enforcement == 'penalty':
                problem.solve_penalty(penalty_parameter)
            elif arguments.boundary_enforcement == 'direct':
                problem.solve_direct()
            else:
                problem.solve()
            l2 = problem.eval_L2_error_disp()
            rms = problem.eval_RMS_error_disp()
            folder = output_root/('%s-uniform-mesh_%d-%s_ghost_%s_nu%s' % (
                name, refinement, order, arguments.ghost_layer, nu_value))
            if not os.path.exists(folder):
                os.makedirs(folder)
            problem.save_data_to_file(str(folder))
            results.setdefault(name, []).append((h, l2))
            print('%-10s mesh_%d  h=%.5f  L2=%.6e  RMS=%.6e  (%.1fs)'
                  % (name, refinement, h, l2, rms, time.time()-t0), flush=True)
    print('')
    for name, entries in results.items():
        h = np.array([entry[0] for entry in entries])
        l2 = np.array([entry[1] for entry in entries])
        if len(entries) >= 2:
            fitted_order = np.polyfit(np.log(h), np.log(l2), 1)[0]
            print('%-10s fitted L2 convergence order: %.4f' % (name, fitted_order))
        else:
            print('%-10s fitted L2 convergence order: needs at least two levels'
                  % name)
    available_levels = set()
    available_methods = set()
    folder_pattern = re.compile(
        r'^(NIRKPM|NSRKPM|NSRKPMDEV)-uniform-mesh_(\d+)-')
    for folder in output_root.iterdir():
        match = folder_pattern.match(folder.name) if folder.is_dir() else None
        if match is not None:
            available_methods.add(match.group(1))
            available_levels.add(int(match.group(2)))
    with (output_root/'run_parameters.json').open('w', encoding='utf-8') as stream:
        json.dump({
            'mesh_type': 'uniform',
            'levels': sorted(available_levels) if available_levels else levels,
            'methods': ([name for name in solver_list if name in available_methods]
                        if available_methods else methods),
            'poisson_ratio': nu_value,
            'base_spacing': dx_base,
            'horizon_factor': arguments.horizon_factor,
            'ghost_layer': arguments.ghost_layer,
            'boundary_enforcement': arguments.boundary_enforcement,
            'stabilization_gradient': arguments.stabilization_gradient,
            'penalty_factor': (arguments.penalty_factor
                               if arguments.boundary_enforcement == 'penalty'
                               else None),
            'penalty_parameter': (penalty_parameter
                                  if arguments.boundary_enforcement == 'penalty'
                                  else None),
        }, stream, indent=2)


if __name__ == '__main__':
    main()
