"""Classic 2-D plane-strain cantilever beam example for the three RKPM solvers.

The beam occupies ``x in [0, L]``, ``y in [-c, c]``.  The exact Timoshenko
solution (end shear of resultant ``P``) is prescribed as the displacement on
all four edges and enforced with boundary Lagrange multipliers; no ghost
layer is used and the body force is zero.  ``NIRKPM``, ``NSRKPM`` and
``NSRKPMDEV`` are solved on uniform meshes with refinement levels 0-3 and
their L2/RMS displacement errors are reported.

Results are stored in
``<method>-cantilever-mesh_<level>-linear_ghost_False_nu<value>`` folders, in
the same format as the manufactured-solution runs. ``NSRKPMDEV_PPS`` adds
the linear pressure-projection stabilization term.
"""

import os
import argparse
import time

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from approximation import meshfree as ns
from postprocessing.metrics import field_error_metrics
from data_io.legacy_text import write_legacy_2d_results


#Problem parameters
L = 48.0       # beam length
c = 6.0        # half height
P = -1000.0    # resultant end shear (downward)
E = 1e5        # Young's modulus
nu = 0.4999    # Poisson's ratio (default)
dx_base = 1.0  # base grid spacing
num_refinement_list = [0, 1, 2, 3]
solver_list = [
    'NIRKPM', 'NSRKPM', 'NSRKPMDEV', 'NSRKPMDEV_PPS']
N_order = 1
order = 'linear'
with_ghost_layer = False
influence_function = 'B-spline'
max_possible_neighbors = 400


def build_bc_polygons(num_fictitious_layers, h):
    """Strips around the four edges plus the four corners.

    With a ghost layer the strips cover the outer ghost region and the
    physical boundary is their inner edge; without a ghost layer the strips
    still get a finite thickness ``h/3`` so that the polygon test captures
    the boundary nodes.
    """
    gx = num_fictitious_layers*h
    gy = num_fictitious_layers*h
    tol = h/3.0 if gx == 0.0 else 0.0
    BC_xN = [(-gx-tol, -c-tol), (0.0+tol, -c-tol), (0.0+tol, c+tol),
             (-gx-tol, c+tol), (-gx-tol, -c-tol)]
    BC_xP = [(L-tol, -c-tol), (L+gx+tol, -c-tol), (L+gx+tol, c+tol),
             (L-tol, c+tol), (L-tol, -c-tol)]
    BC_yN = [(0.0-tol, -c-gy-tol), (L+tol, -c-gy-tol), (L+tol, -c+tol),
             (0.0-tol, -c+tol), (0.0-tol, -c-gy-tol)]
    BC_yP = [(0.0-tol, c-tol), (L+tol, c-tol), (L+tol, c+gy+tol),
             (0.0-tol, c+gy+tol), (0.0-tol, c-tol)]
    BC_xNyN = [(-gx-tol, -c-gy-tol), (0.0+tol, -c-gy-tol), (0.0+tol, -c+tol),
               (-gx-tol, -c+tol), (-gx-tol, -c-gy-tol)]
    BC_xPyN = [(L-tol, -c-gy-tol), (L+gx+tol, -c-gy-tol), (L+gx+tol, -c+tol),
               (L-tol, -c+tol), (L-tol, -c-gy-tol)]
    BC_xNyP = [(-gx-tol, c-tol), (0.0+tol, c-tol), (0.0+tol, c+gy+tol),
               (-gx-tol, c+gy+tol), (-gx-tol, c-tol)]
    BC_xPyP = [(L-tol, c-tol), (L+gx+tol, c-tol), (L+gx+tol, c+gy+tol),
               (L-tol, c+gy+tol), (L-tol, c-tol)]
    polygons = np.array([BC_xN, BC_xP, BC_yN, BC_yP,
                         BC_xNyN, BC_xPyN, BC_xNyP, BC_xPyP])
    coordinates = np.tile(np.array([0, 1]), (8, 1))
    return polygons, coordinates


def build_problem(solver_class, refinement, nu_value, grid_perturbation_scale):
    num_fictitious_layers = (N_order+1) if with_ghost_layer else 0
    h = dx_base/2**refinement
    horizon = 2.01*h
    polygons, coordinates = build_bc_polygons(num_fictitious_layers, h)
    kwargs = dict(
        square_length_x_negative=0.0, square_length_x_positive=L,
        square_length_y_negative=c, square_length_y_positive=c,
        base_grid_spacing_x=dx_base, base_grid_spacing_y=dx_base,
        Num_refinement=refinement, horizon=horizon,
        Num_fictitious_layers_in_x_negative=num_fictitious_layers,
        Num_fictitious_layers_in_x_positive=num_fictitious_layers,
        Num_fictitious_layers_in_y_negative=num_fictitious_layers,
        Num_fictitious_layers_in_y_positive=num_fictitious_layers,
        Grid_perturbation_scale=grid_perturbation_scale,
        Young_modulus=E, Poisson_ratio=nu_value,
        Exact_problem_info=('cantilever', np.array([P])),
        Influence_function=influence_function,
        Max_possible_neighbors=max_possible_neighbors,
        List_of_vertices_for_bc=polygons,
        List_of_coordinates_for_bc=coordinates,
        Convergence_criterion=1e-8, Max_solver_iterations=1,
        order_of_accuracy=N_order, Steps_btw_jacobian_eval=1,
        Use_linearized_model=True)
    if solver_class is not ns.NIRKPM:
        kwargs['Stabilization_scale'] = 1.0
    return solver_class(**kwargs)


def main():
    parser = argparse.ArgumentParser(
        description='Run the classic cantilever beam example.')
    parser.add_argument('--levels', type=int, nargs='+', default=None,
                        help='Refinement levels to run (default: all).')
    parser.add_argument('--methods', nargs='+', choices=solver_list, default=None,
                        help='Methods to run (default: all).')
    parser.add_argument('--nu', type=float, default=nu,
                        help='Poisson ratio (default: %g).' % nu)
    parser.add_argument('--mesh-type', choices=['uniform', 'nonuniform'],
                        default='uniform',
                        help='Mesh type (default: uniform; nonuniform '
                             'perturbs interior nodes by 0.25 h).')
    arguments = parser.parse_args()
    levels = arguments.levels if arguments.levels is not None else num_refinement_list
    methods = arguments.methods if arguments.methods is not None else solver_list
    nu_value = arguments.nu
    mesh_type = arguments.mesh_type
    grid_perturbation_scale = 0.0 if mesh_type == 'uniform' else 0.25

    print('Classic 2-D plane-strain cantilever beam (L=%g, c=%g, P=%g, '
          'E=%g, nu=%g, mesh=%s)' % (L, c, P, E, nu_value, mesh_type))
    results = {}
    for refinement in levels:
        h = dx_base/2**refinement
        for solver_class, name in [
                (ns.NIRKPM, 'NIRKPM'),
                (ns.NSRKPM, 'NSRKPM'),
                (ns.NSRKPMDEV, 'NSRKPMDEV'),
                (ns.NSRKPMDEV_PPS, 'NSRKPMDEV_PPS')]:
            if name not in methods:
                continue
            t0 = time.time()
            problem = build_problem(
                solver_class, refinement, nu_value, grid_perturbation_scale)
            problem.setup_problem()
            problem.solve()
            indices = np.asarray(problem.integration_node_ind, dtype=int)
            errors = field_error_metrics(
                problem.disp_eval[indices], problem.disp_ex[indices],
                problem.integration_volume[indices])
            l2, rms = errors['l2'], errors['rms']
            folder = '%s-cantilever-%s-mesh_%d-%s_ghost_%s_nu%s' % (
                name, mesh_type, refinement, order,
                with_ghost_layer, nu_value)
            if not os.path.exists(folder):
                os.makedirs(folder)
            write_legacy_2d_results(problem, folder)
            results.setdefault(name, []).append((h, l2))
            print('%-10s mesh_%d  h=%.5f  L2=%.6e  RMS=%.6e  (%.1fs)'
                  % (name, refinement, h, l2, rms, time.time()-t0), flush=True)
    print('')
    for name, entries in results.items():
        h = np.array([entry[0] for entry in entries])
        l2 = np.array([entry[1] for entry in entries])
        fitted_order = np.polyfit(np.log(h), np.log(l2), 1)[0]
        print('%-10s fitted L2 convergence order: %.4f' % (name, fitted_order))


if __name__ == '__main__':
    main()
