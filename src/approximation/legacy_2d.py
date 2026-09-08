"""Shared historical infrastructure for two-dimensional approximations.

``QSsolver2D`` owns the compatibility-facing state for grid construction,
nodal volumes and neighbourhoods.  Boundary, solver, verification and output
operations live in their respective packages and are exposed here only through
historical method names.  The class is deliberately neutral: both the legacy
PD family and the modern small-strain RKPM family depend on it, but neither
depends on the other.

Conventions: plane-strain linear elasticity with material matrices built
from ``E`` and ``nu``; the manufactured (exact) problems currently used are
the 2-D sinusoidal displacement field

.. math::

   u_1 = C\\sin\\left(\\frac{\\pi x}{2}\\right)\\cos\\left(\\frac{\\pi y}{2}\\right),
   \\qquad
   u_2 = C\\cos\\left(\\frac{\\pi x}{2}\\right)\\sin\\left(\\frac{\\pi y}{2}\\right),

and the Timoshenko cantilever field, with body forces obtained from the
equilibrium ``div(P) + b = 0``.

The ``complete-quadratic`` and ``complete-cubic`` manufactured fields use a
complete polynomial basis independently for both displacement components.
Their body forces are evaluated analytically from the plane-strain Navier
equations.
"""

import numpy as np
from approximation.kernels import evaluate_legacy_influence_state
from preprocessing.legacy_2d_geometry import (
    build_legacy_bond_state,
    create_structured_grid_2d,
    legacy_family_table,
    update_legacy_voronoi_volumes,
)
import sys # for writing output to std


#A 2-D quasi-static solver

class QSsolver2D:
    """Two-dimensional quasi-static meshfree solver (legacy base class).

    Responsibilities:

    * retain the historical grid, volume and neighbour attributes through
      preprocessing helpers;
    * evaluate influence (kernel) functions and their derivatives;
    * expose compatibility wrappers for solver, verification and output
      operations owned by their dedicated modules.

    The RKPM subclasses in ``sin-cos/`` replace the assembly/solve stage with
    their own stabilized nodal-integration stiffness while reusing all grid,
    neighbour and post-processing machinery here.
    """
    
    def __init__(self, square_length_x_negative, square_length_x_positive, 
                 square_length_y_negative, square_length_y_positive,
                 base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon, 
                 Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                 Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                 Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                 Influence_function, Max_possible_neighbors, List_of_vertices_for_bc, 
                 List_of_coordinates_for_bc, Convergence_criterion, Max_solver_iterations, 
                 Steps_btw_jacobian_eval, Use_linearized_model):
        
        self.LxN = square_length_x_negative
        self.LxP = square_length_x_positive
        self.LyN = square_length_y_negative
        self.LyP = square_length_y_positive
        self.dx_base = base_grid_spacing_x
        self.dy_base = base_grid_spacing_y
        self.num_refinement = Num_refinement
        self.horizon = horizon 
        self.num_fictitious_layers_in_x_negative = Num_fictitious_layers_in_x_negative
        self.num_fictitious_layers_in_x_positive = Num_fictitious_layers_in_x_positive
        self.num_fictitious_layers_in_y_negative = Num_fictitious_layers_in_y_negative
        self.num_fictitious_layers_in_y_positive = Num_fictitious_layers_in_y_positive
        self.grid_perturbation_scale = Grid_perturbation_scale
        self.young_modulus = Young_modulus
        self.poisson_ratio = Poisson_ratio
        self.bulk_modulus = Young_modulus / (3*(1-2*Poisson_ratio))
        self.shear_modulus = Young_modulus / (2*(1+Poisson_ratio))
        self.exact_problem_info = Exact_problem_info
        self.influence_function = Influence_function
        self.max_possible_neighbors = Max_possible_neighbors
        self.list_of_vertices_for_bc = List_of_vertices_for_bc
        self.list_of_coordinates_for_bc = List_of_coordinates_for_bc
        self.convergence_criterion = Convergence_criterion
        self.max_solver_iterations = Max_solver_iterations
        self.steps_btw_jacobian_eval = Steps_btw_jacobian_eval
        self.use_linearized_model = Use_linearized_model
        
        
        #2-D solver
        self.nDim = 2
        
        self.write = sys.stdout.write

        
    #Calculate the area of a polygen using coordinates of its vertices
    def compute_poly_area(self, x, y):
        return 0.5*np.abs(np.dot(x,np.roll(y,1))-np.dot(y,np.roll(x,1)))
    
    
    #Create grid 
    #a uniform, coarse grid is created first, then perturbed if desired, then is refined on a structured manner
    def create_grid(self):
        geometry = create_structured_grid_2d(
            bounds=(self.LxN, self.LxP, self.LyN, self.LyP),
            base_spacing=(self.dx_base, self.dy_base),
            refinement=self.num_refinement,
            fictitious_layers=(
                self.num_fictitious_layers_in_x_negative,
                self.num_fictitious_layers_in_x_positive,
                self.num_fictitious_layers_in_y_negative,
                self.num_fictitious_layers_in_y_positive),
            perturbation_scale=self.grid_perturbation_scale)
        self.grid = geometry.grid
        self.nodes = geometry.nodes
        self.dx, self.dy = geometry.dx, geometry.dy
        self.num_nodes = self.nodes.shape[0]
        
   
    #Initialize node-associated data arrays
    def initialize_nodal_data(self):
        
        #Node-associated values
        self.ref_pos = self.nodes # reference positions
        self.vol = np.zeros(self.num_nodes) # volumes
        self.disp = np.zeros_like(self.nodes) # displacements
        
        #Initialize volumes assuming uniform spacing, then update using Voronoi technique
        self.vol[:] = self.dx*self.dy 
        
        
    #VORONOI technique (for nonuniform grid spacing)
    def calculate_volumes_by_voronoi(self):
        update_legacy_voronoi_volumes(
            self.vol, nodes=self.nodes, grid=self.grid,
            bounds=(self.LxN, self.LxP, self.LyN, self.LyP),
            spacing=(self.dx, self.dy),
            fictitious_layers=(
                self.num_fictitious_layers_in_x_negative,
                self.num_fictitious_layers_in_x_positive,
                self.num_fictitious_layers_in_y_negative,
                self.num_fictitious_layers_in_y_positive))
        
    #VORONOI technique (for nonuniform grid spacing)
    def calculate_volumes_by_voronoi_half_boundary(self):
        update_legacy_voronoi_volumes(
            self.vol, nodes=self.nodes, grid=self.grid,
            bounds=(self.LxN, self.LxP, self.LyN, self.LyP),
            spacing=(self.dx, self.dy),
            fictitious_layers=(
                self.num_fictitious_layers_in_x_negative,
                self.num_fictitious_layers_in_x_positive,
                self.num_fictitious_layers_in_y_negative,
                self.num_fictitious_layers_in_y_positive),
            half_boundary=True)
        
    def set_bc(self):
        """Build essential/free DOF bookkeeping through preprocessing."""
        from preprocessing.boundaries import build_essential_dof_data
        data = build_essential_dof_data(
            self.nodes, self.nDim, self.list_of_vertices_for_bc,
            self.list_of_coordinates_for_bc)
        self.essential_bc_flag = data.essential_bc_flag
        self.dof_node_flag = data.dof_node_flag
        self.nondof_ind = data.nondof_ind
        self.dof_ind = data.dof_ind
        self.num_dof = self.dof_ind.shape[0]
        self.dof_node_ind = data.dof_node_ind
        
    #Find the neighbors and form families
    def find_neighbors(self):
        self.families, self.familiesdx = legacy_family_table(
            self.nodes, self.horizon, self.max_possible_neighbors)
        self.num_neighbors = self.families.shape[0]
        
        
    #Initialize bond-associated data arrays
    def initialize_bond_data(self):
        """Build padded-neighbour bond state through preprocessing."""
        state = build_legacy_bond_state(
            self.ref_pos, self.families, self.familiesdx, self.vol)
        self.ref_pos_state = state.ref_pos_state
        self.ref_pos_state_dx = state.ref_pos_state_dx
        self.ref_pos_state_dy = state.ref_pos_state_dy
        self.ref_mag_state = state.ref_mag_state
        self.ref_mag_state_inv = state.ref_mag_state_inv
        self.neighbor_vol = state.neighbor_vol
        
    
    #Compute influence function
    def evaluate_influence_state(self):
        """Evaluate the shared radial B-spline on legacy bond states."""
        self.influence_state, gradient = evaluate_legacy_influence_state(
            self.ref_pos_state, self.horizon, self.influence_function)
        self.influence_statedx = gradient[:, :, 0]
        self.influence_statedy = gradient[:, :, 1]
        
    #What problem are we solving
    #Set body forces
    def set_exact_sol_and_body_forces(self):
        """Populate verification fields through the dedicated verification module."""
        from verification.legacy_2d import apply_manufactured_solution
        apply_manufactured_solution(self)

    #Find the rows and columns of the non-zero elements of the jacobian matrix
    #Needed for the sparse matrix
    def find_non_zero_elements_of_jacobian(self):
        """Build the linearized sparse pattern through the solver module."""
        from solvers.legacy_2d import build_linearized_jacobian_sparsity
        build_linearized_jacobian_sparsity(self)
        
      
    #Find the rows and columns of the non-zero elements of the jacobian matrix
    #Needed for the sparse matrix
    def find_non_zero_elements_of_jacobian2(self):
        """Build the finite-difference sparse pattern through the solver module."""
        from solvers.legacy_2d import build_finite_difference_jacobian_sparsity
        build_finite_difference_jacobian_sparsity(self)
        
          
    #Set up the problem (initial settings)
    def setup_problem(self):
        """Prepare legacy geometry, then attach verification/solver stages.

        Geometry, volume, family, bond, and boundary-DOF construction is
        performed by :mod:`preprocessing`; this method remains only as the
        compatibility entry point used by the legacy PD classes.
        """
        from preprocessing.legacy_2d_state import prepare_legacy_problem_2d
        self.legacy_preprocessed_problem = prepare_legacy_problem_2d(self)
        self.evaluate_influence_state()
        self.set_exact_sol_and_body_forces()
        if self.use_linearized_model:
            self.find_non_zero_elements_of_jacobian()
        else:
            self.find_non_zero_elements_of_jacobian2()
        
        
    #Update the essential boundary displacements
    def update_essential_bc(self):
        from solvers.legacy_2d import apply_essential_boundary_conditions
        apply_essential_boundary_conditions(self)

    def update_essential_bc_c(self):
        self.update_essential_bc()

    def eval_jacobian_linearized(self):
        from solvers.legacy_2d import evaluate_linearized_jacobian
        return evaluate_linearized_jacobian(self)

    def eval_jacobian_finite_diff(self):
        from solvers.legacy_2d import evaluate_finite_difference_jacobian
        return evaluate_finite_difference_jacobian(self)

    def eval_jacobian(self):
        from solvers.legacy_2d import evaluate_dense_finite_difference_jacobian
        evaluate_dense_finite_difference_jacobian(self)

    def solve(self):
        from solvers.legacy_2d import solve
        solve(self)

    ##POST-PROCESSING
                        
    #Evaluate the error between exact and approximate solutions
    def eval_L2_error_disp(self):
        from verification.legacy_2d import l2_displacement_error
        return l2_displacement_error(self)

    def eval_RMS_error_disp(self):
        from verification.legacy_2d import rms_displacement_error
        return rms_displacement_error(self)

    def eval_L2_error_stress(self):
        from verification.legacy_2d import l2_stress_error
        return l2_stress_error(self)

    def eval_RMS_error_stress(self):
        from verification.legacy_2d import rms_stress_error
        return rms_stress_error(self)

    #Plot the discrete system
    def plot_grid(self, figsize=(9,9), markersize=3):
        from postprocessing.legacy_2d import plot_grid
        return plot_grid(self.nodes, self.essential_bc_flag, self.nodes_bc,
                         figsize=figsize, markersize=markersize)
        
    #Contour plot the solution
    def plot_disp(self, figsize_base=(7,7), cmap="jet"):
        from postprocessing.legacy_2d import plot_displacement
        return plot_displacement(self.nodes, self.disp,
                                 figsize_base=figsize_base, cmap=cmap)
        
    def plot_stress(self, figsize_base=(7,7), cmap="jet"):
        from postprocessing.legacy_2d import plot_stress
        return plot_stress(self.nodes, self.stress,
                           figsize_base=figsize_base, cmap=cmap)
        
    #Contour plot the solution
    def plot_disp_exact(self, figsize_base=(7,7), cmap="jet"):
        from postprocessing.legacy_2d import plot_displacement
        return plot_displacement(self.nodes, self.disp_ex,
                                 figsize_base=figsize_base, cmap=cmap)
        
    def plot_stress_exact(self, figsize_base=(7,7), cmap="jet"):
        from postprocessing.legacy_2d import plot_stress
        return plot_stress(self.nodes, self.stress_ex,
                           figsize_base=figsize_base, cmap=cmap)
           
        
    def save_data_to_file(self, folder_name):
        """Write historical result files through the data-I/O module."""
        from data_io.legacy_text import write_legacy_2d_results
        return write_legacy_2d_results(self, folder_name)
#The original correspondence model with RK functions
