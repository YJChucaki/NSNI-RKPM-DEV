"""Legacy two-dimensional quasi-static meshfree/PD solver library.

This module is the historical core of the project.  It implements
``QSsolver2D`` -- a 2-D quasi-static solver that builds the particle grid,
Voronoi volumes, neighbour lists and boundary conditions and solves
linearized elasticity -- together with several derived peridynamic (PD)
variants (``PD``, ``NSCPD``, ``BAPD``, ``BAPDSYM``, ``NSCPDDEV``).

The modern RKPM solvers (``NIRKPM``, ``NSRKPM``, ``NSRKPMDEV``,
``NSRKPMDEV_PPS``, ``NSRKPMstab``) live in
``sin-cos/`` and are imported lazily through the module-level ``__getattr__``
at the bottom of this file, which avoids a circular import while keeping the
``import nsni_pd_libs as ns`` idiom used by every example script.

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
import numpy.ma as ma
import scipy.spatial
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import gmres
from scipy.sparse.linalg import inv
from scipy.sparse.linalg import spsolve
#from scipy.sparse.linalg import eigs
from scipy.linalg import eig
import matplotlib.pyplot as plt
import matplotlib
from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.path as path
from itertools import combinations_with_replacement 
import os # for creating directories
import sys # for writing output to std
import time
from matplotlib.ticker import MaxNLocator


#A 2-D quasi-static solver

class QSsolver2D:
    """Two-dimensional quasi-static meshfree solver (legacy base class).

    Responsibilities:

    * create and refine the particle grid (optionally perturbed and padded
      with fictitious/ghost layers);
    * compute Voronoi (nodal) integration areas/volumes;
    * find neighbour sets inside the interaction horizon;
    * evaluate influence (kernel) functions and their derivatives;
    * assemble the linearized stiffness matrix and solve for the displacement
      coefficients;
    * evaluate errors against manufactured exact solutions and plot results.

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
        
        LxN = self.LxN
        LxP = self.LxP
        LyN = self.LyN
        LyP = self.LyP
        dx = self.dx_base
        dy = self.dy_base
        tsh = (dx+dy)*1e-6 # threshold for discretization
        num_fictitious_layers_in_x_negative = self.num_fictitious_layers_in_x_negative
        num_fictitious_layers_in_y_negative = self.num_fictitious_layers_in_y_negative
        num_fictitious_layers_in_x_positive = self.num_fictitious_layers_in_x_positive
        num_fictitious_layers_in_y_positive = self.num_fictitious_layers_in_y_positive
        grid_perturbation_scale = self.grid_perturbation_scale
        num_refinement = self.num_refinement
        
        grid = np.mgrid[-LxN-num_fictitious_layers_in_x_negative*dx:LxP+num_fictitious_layers_in_x_positive*dx+tsh:dx,
                        -LyN-num_fictitious_layers_in_y_negative*dy:LyN+num_fictitious_layers_in_y_positive*dy+tsh:dy]

        #Perturbation: to make nonuniform grid (only in the bulk)
        #the bulk nodes on the outer surface are not purturbed 
        grid_perturbation_x = grid_perturbation_scale*dx
        grid_perturbation_y = grid_perturbation_scale*dy
        
        np.random.seed(0) # to make the random generator predictable 
        
        grid[0,num_fictitious_layers_in_x_negative+1:-num_fictitious_layers_in_x_positive-1,
             num_fictitious_layers_in_y_negative+1:-num_fictitious_layers_in_y_positive-1] += grid_perturbation_x * \
             (np.random.rand(grid.shape[1]-num_fictitious_layers_in_x_negative-num_fictitious_layers_in_x_positive-2, 
             grid.shape[2]-num_fictitious_layers_in_y_negative-num_fictitious_layers_in_y_positive-2) - 0.5)

        np.random.seed(0) # to make the random generator predictable 

        grid[1,num_fictitious_layers_in_x_negative+1:-num_fictitious_layers_in_x_positive-1,
             num_fictitious_layers_in_y_negative+1:-num_fictitious_layers_in_y_positive-1] += grid_perturbation_y * \
             (np.random.rand(grid.shape[1]-num_fictitious_layers_in_x_negative-num_fictitious_layers_in_x_positive-2, 
             grid.shape[2]-num_fictitious_layers_in_y_negative-num_fictitious_layers_in_y_positive-2) - 0.5)

        # Do the refinements
        for i in range(num_refinement):
            grid_mid_x = (grid[:,:-1,:]+grid[:,1:,:])/2
            grid_mid_y = (grid[:,:,:-1]+grid[:,:,1:])/2
            grid_mid_xy = (grid[:,:-1,:-1]+grid[:,1:,1:])/2
    
            # Stack the mid point grids and the original grid
            tmp_grid = np.zeros((2, grid.shape[1]*2-1, grid.shape[2]*2-1))
            tmp_grid[:,::2,::2] = grid
            tmp_grid[:,1::2,::2] = grid_mid_x
            tmp_grid[:,::2,1::2] = grid_mid_y
            tmp_grid[:,1::2,1::2] = grid_mid_xy

            # The boundary layers were refined, thus there are some spare ones that are not needed in the computations
            grid = tmp_grid[:,
                            num_fictitious_layers_in_x_negative:-num_fictitious_layers_in_x_positive, 
                            num_fictitious_layers_in_y_negative:-num_fictitious_layers_in_y_positive]
            if num_fictitious_layers_in_x_negative == 0:
                grid = tmp_grid

        
        self.dx = self.dx_base / 2**(num_refinement)
        self.dy = self.dy_base / 2**(num_refinement)
        self.grid = grid

        #Create x,y tuple of node positions
        self.nodes = np.array(list(zip(grid[0].ravel(), grid[1].ravel())), 
                     dtype=np.double)
        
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
        
        #Find Voronoi regions
        #Only the bulk nodes and 1 layer of boundary nodes are considered
        LxN = self.LxN
        LxP = self.LxP
        LyN = self.LyN
        LyP = self.LyP
        dx = self.dx
        dy = self.dy
        tsh = (dx+dy)*1e-6 # threshold for discretization
        grid_tmp = np.mgrid[-LxN-dx:LxP+dx+tsh:dx,-LyN-dy:LyP+dy+tsh:dy]
        grid_tmp[:,2:-2,2:-2] = self.grid[:,self.num_fictitious_layers_in_x_negative+1:-self.num_fictitious_layers_in_x_positive-1,
                                     self.num_fictitious_layers_in_y_negative+1:-self.num_fictitious_layers_in_y_positive-1]

        nodes_tmp = np.array(list(zip(grid_tmp[0].ravel(), grid_tmp[1].ravel())), 
                dtype=np.double)
        vor = Voronoi(nodes_tmp)

        #Calculate area for Voronoi regions 
        vol_tmp = np.zeros_like(nodes_tmp[:,0])
        for idx, region in enumerate(vor.regions[1:]): # first region is empty; just skip
            if -1 not in region: # otherwise the region is unbounded (on the boundary)
                cell_area = self.compute_poly_area(vor.vertices[region][:,0], vor.vertices[region][:,1])
                node_idx = np.where(vor.point_region==idx+1)[0][0]
                vol_tmp[node_idx] = cell_area

        #Store the bulk nodes and volumes
        vol_blk = vol_tmp[vol_tmp>0]
        nodes_blk = nodes_tmp[vol_tmp>0,:]

        #Find the indices of bulk nodes in the original array, then update their
        #volumes.  A coordinate-key lookup is used instead of an O(N^2) isclose
        #pairwise comparison so that large meshes do not exhaust memory.
        node_index = {}
        for index, node in enumerate(self.nodes):
            node_index[(round(node[0], 12), round(node[1], 12))] = index
        nodes_blk_idx = np.array([
            node_index[(round(node[0], 12), round(node[1], 12))]
            for node in nodes_blk], dtype=int)
        self.vol[nodes_blk_idx] = vol_blk
        
    #VORONOI technique (for nonuniform grid spacing)
    def calculate_volumes_by_voronoi_half_boundary(self):
        
        #Find Voronoi regions
        #Only the bulk nodes and 1 layer of boundary nodes are considered
        LxN = self.LxN
        LxP = self.LxP
        LyN = self.LyN
        LyP = self.LyP
        dx = self.dx
        dy = self.dy
        tsh = (dx+dy)*1e-6 # threshold for discretization
        grid_tmp = np.mgrid[-LxN-dx:LxP+dx+tsh:dx,-LyN-dy:LyP+dy+tsh:dy]
        grid_tmp[:,2:-2,2:-2] = self.grid[:,self.num_fictitious_layers_in_x_negative+1:-self.num_fictitious_layers_in_x_positive-1,
                                     self.num_fictitious_layers_in_y_negative+1:-self.num_fictitious_layers_in_y_positive-1]

        nodes_tmp = np.array(list(zip(grid_tmp[0].ravel(), grid_tmp[1].ravel())), 
                dtype=np.double)
        vor = Voronoi(nodes_tmp)

        #Calculate area for Voronoi regions 
        vol_tmp = np.zeros_like(nodes_tmp[:,0])
        for idx, region in enumerate(vor.regions[1:]): # first region is empty; just skip
            if -1 not in region: # otherwise the region is unbounded (on the boundary)
                for idxx in region:
                    if vor.vertices[idxx,0] < -LxN:
                        vor.vertices[idxx,0] = - LxN
                    elif vor.vertices[idxx,0] > LxN:
                        vor.vertices[idxx,0] =  LxN
                    if vor.vertices[idxx,1] < -LyN:
                        vor.vertices[idxx,1] = - LyN
                    elif vor.vertices[idxx,1] > LyN:
                        vor.vertices[idxx,1] =  LyN


                cell_area = self.compute_poly_area(vor.vertices[region][:,0], vor.vertices[region][:,1])
                node_idx = np.where(vor.point_region==idx+1)[0][0]
                vol_tmp[node_idx] = cell_area


        #Store the bulk nodes and volumes
        vol_blk = vol_tmp[vol_tmp>0]
        nodes_blk = nodes_tmp[vol_tmp>0,:]

        #Find the indices of bulk nodes in the original array, then update their
        #volumes.  A coordinate-key lookup is used instead of an O(N^2) isclose
        #pairwise comparison so that large meshes do not exhaust memory.
        node_index = {}
        for index, node in enumerate(self.nodes):
            node_index[(round(node[0], 12), round(node[1], 12))] = index
        nodes_blk_idx = np.array([
            node_index[(round(node[0], 12), round(node[1], 12))]
            for node in nodes_blk], dtype=int)
        self.vol[nodes_blk_idx] = vol_blk
        # vor = Voronoi(self.nodes)
        # vol_regions = vor.regions
        # vol_vertices = vor.vertices

        # vol_point_region = vor.point_region
        # vol_ridge_points = vor.ridge_points
        # vol_ridge_vertices = vor.ridge_vertices
        # vol_tmp = vor.point_region
        # vol_tmp = vor.regions







        
        
    def set_bc(self):
                
        #Initialize an array for essential bc dofs
        #a boolean array that is True for essential dofs
        self.essential_bc_flag = np.zeros((self.num_nodes, self.nDim), dtype=bool) 
                
        for vertices, coordinates in zip(self.list_of_vertices_for_bc,
                                         self.list_of_coordinates_for_bc):
        
            #Create a polygon object with a list of vertices, vertices must be tuples
            polygon = path.Path(vertices, codes=None)

            #Returns an array with value True if point is inside polygon, False if not
            bool_arr = polygon.contains_points(self.nodes, radius=1.e-10)
                
            #Which coordinate are we prescribing?
            #Add the contained nodes to the list of essential bc nodes
            for coord in coordinates:
                self.essential_bc_flag[:,coord] = self.essential_bc_flag[:,coord] | bool_arr
        
        
        self.dof_node_flag = ~self.essential_bc_flag
        
        self.nondof_ind = np.where(~self.dof_node_flag.ravel())[0]
        self.dof_ind = np.where(self.dof_node_flag.ravel())[0]
        self.num_dof = self.dof_ind.shape[0]
        
        self.dof_node_ind = np.where(self.dof_node_flag.sum(axis=1)>0)[0]
        
        
    #Find the neighbors and form families
    def find_neighbors(self):
        
        #Create a kdtree to do nearest neighbor search
        tree = scipy.spatial.cKDTree(self.nodes)

        #Get all families
        _, families = tree.query(self.nodes, k=self.max_possible_neighbors, 
                                 eps=0.0, p=2, distance_upper_bound=self.horizon) 
        
        #Replace the default integers at the end of the arrays with -1's
        families = np.delete(np.where(families ==  tree.n, -1, families),0,1)
        
        #Find the maximum length of any family, we will use this to recreate 
        #the families array such that it minimizes masked entries.
        max_family_length = np.max((families != -1).sum(axis=1))
        
        #Recast the families array to be of minimum size possible
        self.families = families[:,:max_family_length+1]
        
        self.familiesdx = np.copy(families[:,:max_family_length+1])
        #Replace -1 with the node itself, we will use this to use vectorized 
        #operations later. It will be faster to vectorize for additional elements
        #than using for loops.
        for idx in range(self.num_nodes):
            #print(idx)
            self.families[idx][self.families[idx]==-1] = idx
        #An alternative approach is to use the numpy masked_array feature 
        #However, the method used here is faster
            
        self.families = self.families.T 
        self.familiesdx = self.familiesdx.T 
        self.num_neighbors = self.families.shape[0]
        
        
    #Initialize bond-associated data arrays
    def initialize_bond_data(self):
        self.ref_pos_state_dx = np.zeros((self.num_neighbors,self.num_nodes,self.nDim))
        self.ref_pos_state_dy = np.zeros((self.num_neighbors,self.num_nodes,self.nDim))
        #self.ref_pos_state_dx = np.ones(self.num_neighbors,(self.num_nodes),(self.nDim))
        #neighbor_ref_pos_dx =  self.ref_pos_state_dx[self.families] 

        neighbor_ref_pos = self.ref_pos[self.families] #(num_neighbors, num_nodes, nDim)
        self.ref_pos_state = neighbor_ref_pos - self.ref_pos #(num_neighbors, num_nodes, nDim)

        for idx in range(self.num_nodes):
            for idxx in range(self.num_neighbors):
                if self.familiesdx[idxx,idx]!=-1:
                    self.ref_pos_state_dx[idxx][idx][0] = -1.0
                    self.ref_pos_state_dy[idxx][idx][1] = -1.0                    
        #neighbor_ref_pos_dx = temp[self.families]
       # self.ref_pos_state_dx = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
      #  self.ref_pos_state_dy = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        self.ref_mag_state = np.sqrt(np.sum(self.ref_pos_state**2,2)) #(num_neighbors, num_nodes)
        self.neighbor_vol = self.vol[self.families] #(num_neighbors, num_nodes)
        
        self.ref_mag_state_inv = np.zeros_like(self.ref_mag_state)
        self.ref_mag_state_inv[self.ref_mag_state > 1.0e-20] = 1.0/self.ref_mag_state[self.ref_mag_state>1.0e-20]
        
    
    #Compute influence function
    def evaluate_influence_state(self):
        
        if self.influence_function == 'B-spline':
            
            z = self.ref_mag_state/self.horizon
            tempx = np.divide(-self.ref_pos_state[:,:,0],(self.ref_mag_state+ 1.e-13))
            tempx = tempx/self.horizon
            tempy = np.divide(-self.ref_pos_state[:,:,1],(self.ref_mag_state+ 1.e-13))
            tempy = tempy/self.horizon
            self.influence_state = np.zeros_like(z)
            self.influence_statedx = np.zeros_like(z)
            self.influence_statedy = np.zeros_like(z)
            cond = (z>0)&(z<=0.5)
            self.influence_state[cond] = 2/3 - 4*z[cond]**2 + 4*z[cond]**3
            self.influence_statedx[cond] = np.multiply((- 8*z[cond] + 12*z[cond]**2),tempx[cond])
            self.influence_statedy[cond] = np.multiply((- 8*z[cond] + 12*z[cond]**2),tempy[cond])
            #self.dinfluence_statey[cond] = (- 8*z[cond] + 12*z[cond]**2)*(-self.ref_pos_state[:,:,1]/(self.ref_mag_state+ 1.0e-13)*self.horizon)
            cond = (z>0.5)&(z<=1)
            self.influence_state[cond] = 4/3 - 4*z[cond] + 4*z[cond]**2 - 4/3*z[cond]**3
            self.influence_statedx[cond] = np.multiply((- 4 + 8*z[cond] - 4*z[cond]**2),tempx[cond])
            self.influence_statedy[cond] = np.multiply((- 4 + 8*z[cond] - 4*z[cond]**2),tempy[cond])
        else:
            print("The chosne influence function type is not among the defined functions. \
                   Please try again with a valid type.")
            exit()
        
    #What problem are we solving
    #Set body forces
    def set_exact_sol_and_body_forces(self):
        
        if self.exact_problem_info[0] == 'sinusoidal':
            #The following (analytical) problem is considered:

            #u_1 = C * sin(pi*x/2)*cos(pi*y/2)
            #u_2 = C * cos(pi*x/2)*sin(pi*y/2)

            const = self.exact_problem_info[1]

            pos_x = self.ref_pos[:,0]
            pos_y = self.ref_pos[:,1]
            
            num_nodes = self.num_nodes
            nDim = self.nDim
            bulk_modulus = self.bulk_modulus
            shear_modulus = self.shear_modulus
            
            #Exact solution
            disp_x = const * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            disp_y = const * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            self.disp_ex = np.array([disp_x, disp_y]).transpose()
            
            #F 
            def_grad_xx = np.ones(num_nodes) + const * np.pi/2 * np.cos(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            def_grad_xy = - const * np.pi/2 * np.sin(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            def_grad_yx = - const * np.pi/2 * np.sin(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            def_grad_yy = np.ones(num_nodes) + const * np.pi/2 * np.cos(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            def_grad = np.array([[def_grad_xx, def_grad_xy],[def_grad_yx, def_grad_yy]]).transpose(2,0,1)
            
            #E = 1/2 (F^T + F) - I
            I = np.tile(np.eye(nDim),(num_nodes,1,1)) #identity tensor
            #eps = 1/2 * (np.einsum('ijk,ijl->ikl', def_grad, def_grad) - I)
            # Linearized (infinitesimal) strain: eps = sym(grad u) = 1/2 (F + F^T) - I
            eps = 0.5 * (def_grad + def_grad.transpose(0,2,1)) - I
            
            #2nd Piola stress is the energy conjugate of Green-Lagrange strain
            #Assume the problem is plane-strain in 2-D or is 3-D (needs modification for plane-stress)
            # Isotropic Hooke law (plane strain / 3-D):
            #   S = 3 kappa eps_vol + 2 mu dev(eps),  eps_vol = tr(eps)/3 * I
            volumetric_strain = 1.0/3.0 * np.einsum('i,jk->ijk', eps.trace(axis1=1, axis2=2), np.eye(nDim))
            deviatoric_strain = eps - volumetric_strain 
            second_PK_stress = 3.0 * bulk_modulus * volumetric_strain \
                             + 2.0 * shear_modulus * deviatoric_strain
        
            #first-PK stress = deformation gradient * 2nd-PK stress
            #self.stress_ex = np.einsum('ijk,ikl->ijl', def_grad, second_PK_stress)
            self.stress_ex = second_PK_stress
            
            def_grad_div_x = - const * np.pi**2/2 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            def_grad_div_y = - const * np.pi**2/2 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            def_grad_div = np.array([def_grad_div_x, def_grad_div_y]).transpose()
            
            def_grad_grad_xxx = - const * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            def_grad_grad_xxy = - const * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            def_grad_grad_xyx = - const * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            def_grad_grad_xyy = - const * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            def_grad_grad_yxx = - const * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            def_grad_grad_yxy = - const * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            def_grad_grad_yyx = - const * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2)
            def_grad_grad_yyy = - const * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2)
            def_grad_grad = np.array([[[def_grad_grad_xxx, def_grad_grad_xxy],[def_grad_grad_xyx, def_grad_grad_xyy]],
                                     [[def_grad_grad_yxx, def_grad_grad_yxy],[def_grad_grad_yyx, def_grad_grad_yyy]]]).transpose(3,1,0,2)
            
            #eps_grad = 1/2 * np.einsum('ijkm,ijl->iklm', def_grad_grad, def_grad) + 1/2 * np.einsum('ijk,ijlm->iklm', def_grad, def_grad_grad)
            #volumetric_strain_grad = 1/3 * np.einsum('im,jk->ijkm', eps_grad.trace(axis1=1, axis2=2), np.eye(nDim))
            #deviatoric_strain_grad = eps_grad - volumetric_strain_grad
            eps_div = 1/2 * (np.einsum('pijj->pi', def_grad_grad) + np.einsum('pjij->pi', def_grad_grad))
            I = np.eye(self.nDim)
            volumetric_strain_div = 1/3 * np.einsum('pijk,ij->pk', def_grad_grad, I)
            deviatoric_strain_div = eps_div - volumetric_strain_div
            
            #second_PK_stress_grad = 3.0 * bulk_modulus * volumetric_strain_grad \
            #                      + 2.0 * shear_modulus * deviatoric_strain_grad
            second_PK_stress_div = 3.0 * bulk_modulus * volumetric_strain_div \
                                 + 2.0 * shear_modulus * deviatoric_strain_div
            
            ##P_ij,i = F_ik,i S_kj + F_ik S_kj,i
            #stress_transpose_div = np.einsum('pk,pkj->pj', def_grad_div, second_PK_stress) + np.einsum('pik,pkji->pj', def_grad, second_PK_stress_grad)
            #P_ij,j = F_ik,j S_kj + F_ik S_kj,j
            #stress_transpose_div = np.einsum('pikj,pkj->pi', def_grad_grad, second_PK_stress) + np.einsum('pik,pk->pi', def_grad, second_PK_stress_div)
            stress_transpose_div = second_PK_stress_div
            
            #The corresponding body force to satisfy equilibrium
            self.body_force = - stress_transpose_div
        
        if self.exact_problem_info[0] == 'exponential':
            #The following (analytical) problem is considered:

            #u_1 = C1 * exp(x)*exp(y)
            #u_2 = C2 * exp(x)*exp(y)

            const = self.exact_problem_info[1]
            
            C1 = const[0]
            C2 = const[1]

            pos_x = self.ref_pos[:,0]
            pos_y = self.ref_pos[:,1]
            
            num_nodes = self.num_nodes
            nDim = self.nDim
            bulk_modulus = self.bulk_modulus
            shear_modulus = self.shear_modulus
            
            #Exact solution
            disp_x = C1 * np.exp(pos_x)*np.exp(pos_y)
            disp_y = C2 * np.exp(pos_x)*np.exp(pos_y)
            self.disp_ex = np.array([disp_x, disp_y]).transpose()
            
            #F 
            def_grad_xx = np.ones(num_nodes) + C1 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_xy = C1 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_yx = C2 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_yy = np.ones(num_nodes) + C2 * np.exp(pos_x)*np.exp(pos_y)
            def_grad = np.array([[def_grad_xx, def_grad_xy],[def_grad_yx, def_grad_yy]]).transpose(2,0,1)
            
            #E = 1/2 (F^T + F) - I
            I = np.tile(np.eye(nDim),(num_nodes,1,1)) #identity tensor
            #eps = 1/2 * (np.einsum('ijk,ijl->ikl', def_grad, def_grad) - I)
            eps = 0.5 * (def_grad + def_grad.transpose(0,2,1)) - I
            
            #2nd Piola stress is the energy conjugate of Green-Lagrange strain
            #Assume the problem is plane-strain in 2-D or is 3-D (needs modification for plane-stress)
            volumetric_strain = 1.0/3.0 * np.einsum('i,jk->ijk', eps.trace(axis1=1, axis2=2), np.eye(nDim))
            deviatoric_strain = eps - volumetric_strain 
            second_PK_stress = 3.0 * bulk_modulus * volumetric_strain \
                             + 2.0 * shear_modulus * deviatoric_strain
        
            #first-PK stress = deformation gradient * 2nd-PK stress
            #self.stress_ex = np.einsum('ijk,ikl->ijl', def_grad, second_PK_stress)
            self.stress_ex = second_PK_stress
            
            def_grad_div_x = 2 * C1 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_div_y = 2 * C2 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_div = np.array([def_grad_div_x, def_grad_div_y]).transpose()
            
            def_grad_grad_xxx = C1 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_xxy = C1 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_xyx = C1 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_xyy = C1 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yxx = C2 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yxy = C2 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yyx = C2 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yyy = C2 * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad = np.array([[[def_grad_grad_xxx, def_grad_grad_xxy],[def_grad_grad_xyx, def_grad_grad_xyy]],
                                     [[def_grad_grad_yxx, def_grad_grad_yxy],[def_grad_grad_yyx, def_grad_grad_yyy]]]).transpose(3,1,0,2)
            
            #eps_grad = 1/2 * np.einsum('ijkm,ijl->iklm', def_grad_grad, def_grad) + 1/2 * np.einsum('ijk,ijlm->iklm', def_grad, def_grad_grad)
            #volumetric_strain_grad = 1/3 * np.einsum('im,jk->ijkm', eps_grad.trace(axis1=1, axis2=2), np.eye(nDim))
            #deviatoric_strain_grad = eps_grad - volumetric_strain_grad
            eps_div = 1/2 * (np.einsum('pijj->pi', def_grad_grad) + np.einsum('pjij->pi', def_grad_grad))
            I = np.eye(self.nDim)
            volumetric_strain_div = 1/3 * np.einsum('pijk,ij->pk', def_grad_grad, I)
            deviatoric_strain_div = eps_div - volumetric_strain_div
            
            #second_PK_stress_grad = 3.0 * bulk_modulus * volumetric_strain_grad \
            #                      + 2.0 * shear_modulus * deviatoric_strain_grad
            second_PK_stress_div = 3.0 * bulk_modulus * volumetric_strain_div \
                                 + 2.0 * shear_modulus * deviatoric_strain_div
            
            ##P_ij,i = F_ik,i S_kj + F_ik S_kj,i
            #stress_transpose_div = np.einsum('pk,pkj->pj', def_grad_div, second_PK_stress) + np.einsum('pik,pkji->pj', def_grad, second_PK_stress_grad)
            #P_ij,j = F_ik,j S_kj + F_ik S_kj,j
            #stress_transpose_div = np.einsum('pikj,pkj->pi', def_grad_grad, second_PK_stress) + np.einsum('pik,pk->pi', def_grad, second_PK_stress_div)
            stress_transpose_div = second_PK_stress_div
            
            #The corresponding body force to satisfy equilibrium
            self.body_force = - stress_transpose_div
            #self.body_force = - stress_div
        
        if self.exact_problem_info[0] == 'sin-exp':
            #The following (analytical) problem is considered:

            #u_1 = A sin(pi*x/2)*cos(pi*y/2) + B exp(x)*exp(y)
            #u_2 = C cos(pi*x/2)*sin(pi*y/2) + D exp(x)*exp(y)

            const = self.exact_problem_info[1]
            
            A = const[0]
            B = const[1]
            C = const[2]
            D = const[3]

            pos_x = self.ref_pos[:,0]
            pos_y = self.ref_pos[:,1]
            
            num_nodes = self.num_nodes
            nDim = self.nDim
            bulk_modulus = self.bulk_modulus
            shear_modulus = self.shear_modulus
            
            #Exact solution
            disp_x = A * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + B * np.exp(pos_x)*np.exp(pos_y)
            disp_y = C * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + D * np.exp(pos_x)*np.exp(pos_y)
            self.disp_ex = np.array([disp_x, disp_y]).transpose()
            
            #F 
            def_grad_xx = np.ones(num_nodes) + A * np.pi/2 * np.cos(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + B * np.exp(pos_x)*np.exp(pos_y)
            def_grad_xy = - (A+C)/2 * np.pi/2 * np.sin(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + B * np.exp(pos_x)*np.exp(pos_y)
            def_grad_yx = - (A+C)/2 * np.pi/2 * np.sin(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + D * np.exp(pos_x)*np.exp(pos_y)
            def_grad_yy = np.ones(num_nodes) + C * np.pi/2 * np.cos(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + D * np.exp(pos_x)*np.exp(pos_y)
            def_grad = np.array([[def_grad_xx, def_grad_xy],[def_grad_yx, def_grad_yy]]).transpose(2,0,1)
            
            #E = 1/2 (F^T + F) - I
            I = np.tile(np.eye(nDim),(num_nodes,1,1)) #identity tensor
            #eps = 1/2 * (np.einsum('ijk,ijl->ikl', def_grad, def_grad) - I)
            eps = 0.5 * (def_grad + def_grad.transpose(0,2,1)) - I
            
            #2nd Piola stress is the energy conjugate of Green-Lagrange strain
            #Assume the problem is plane-strain in 2-D or is 3-D (needs modification for plane-stress)
            volumetric_strain = 1.0/3.0 * np.einsum('i,jk->ijk', eps.trace(axis1=1, axis2=2), np.eye(nDim))
            deviatoric_strain = eps - volumetric_strain 
            second_PK_stress = 3.0 * bulk_modulus * volumetric_strain \
                             + 2.0 * shear_modulus * deviatoric_strain
        
            #first-PK stress = deformation gradient * 2nd-PK stress
            #self.stress_ex = np.einsum('ijk,ikl->ijl', def_grad, second_PK_stress)
            self.stress_ex = second_PK_stress
            
            def_grad_div_x = - (3*A+C)/2 * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + 2 * B * np.exp(pos_x)*np.exp(pos_y)
            def_grad_div_y = - (3*C+A)/2 * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + 2 * D * np.exp(pos_x)*np.exp(pos_y)
            def_grad_div = np.array([def_grad_div_x, def_grad_div_y]).transpose()
            
            def_grad_grad_xxx = - A * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + B * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_xxy = - A * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + B * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_xyx = - (A+C)/2 * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + B * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_xyy = - (A+C)/2 * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + B * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yxx = - (A+C)/2 * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + D * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yxy = - (A+C)/2 * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + D * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yyx = - C * np.pi**2/4 * np.sin(np.pi*pos_x/2)*np.cos(np.pi*pos_y/2) + D * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad_yyy = - C * np.pi**2/4 * np.cos(np.pi*pos_x/2)*np.sin(np.pi*pos_y/2) + D * np.exp(pos_x)*np.exp(pos_y)
            def_grad_grad = np.array([[[def_grad_grad_xxx, def_grad_grad_xxy],[def_grad_grad_xyx, def_grad_grad_xyy]],
                                     [[def_grad_grad_yxx, def_grad_grad_yxy],[def_grad_grad_yyx, def_grad_grad_yyy]]]).transpose(3,1,0,2)
            
            #eps_grad = 1/2 * np.einsum('ijkm,ijl->iklm', def_grad_grad, def_grad) + 1/2 * np.einsum('ijk,ijlm->iklm', def_grad, def_grad_grad)
            #volumetric_strain_grad = 1/3 * np.einsum('im,jk->ijkm', eps_grad.trace(axis1=1, axis2=2), np.eye(nDim))
            #deviatoric_strain_grad = eps_grad - volumetric_strain_grad
            eps_div = 1/2 * (np.einsum('pijj->pi', def_grad_grad) + np.einsum('pjij->pi', def_grad_grad))
            I = np.eye(self.nDim)
            volumetric_strain_div = 1/3 * np.einsum('pijk,ij->pk', def_grad_grad, I)
            deviatoric_strain_div = eps_div - volumetric_strain_div
            
            #second_PK_stress_grad = 3.0 * bulk_modulus * volumetric_strain_grad \
            #                      + 2.0 * shear_modulus * deviatoric_strain_grad
            second_PK_stress_div = 3.0 * bulk_modulus * volumetric_strain_div \
                                 + 2.0 * shear_modulus * deviatoric_strain_div
            
            ##P_ij,i = F_ik,i S_kj + F_ik S_kj,i
            #stress_transpose_div = np.einsum('pk,pkj->pj', def_grad_div, second_PK_stress) + np.einsum('pik,pkji->pj', def_grad, second_PK_stress_grad)
            #P_ij,j = F_ik,j S_kj + F_ik S_kj,j
            #stress_transpose_div = np.einsum('pikj,pkj->pi', def_grad_grad, second_PK_stress) + np.einsum('pik,pk->pi', def_grad, second_PK_stress_div)
            stress_transpose_div = second_PK_stress_div
            
            #The corresponding body force to satisfy equilibrium
            self.body_force = - stress_transpose_div
            #self.body_force = - stress_div
             
        elif self.exact_problem_info[0] == 'linear':
            #The following (analytical) problem is considered:
            #assumption: only plane-strain or 3-d

            #u_i = A_ij x_j

            const = self.exact_problem_info[1]
            
            num_nodes = self.num_nodes
            nDim = self.nDim
            bulk_modulus = self.bulk_modulus
            shear_modulus = self.shear_modulus
            ref_pos = self.ref_pos

            #Exact solution
            self.disp_ex = np.einsum('ij,pj->pi', const, ref_pos) #p=node
            
            #F 
            nodes_ones = np.ones(num_nodes)
            def_grad = np.einsum('ij,p->pij', np.eye(nDim) + const, nodes_ones)
            
            #E = 1/2 (F^T + F) - I
            I = np.tile(np.eye(nDim),(num_nodes,1,1)) #identity tensor
            #eps = 1/2 * (np.einsum('ijk,ijl->ikl', def_grad, def_grad) - I)
            eps = 0.5 * (def_grad + def_grad.transpose(0,2,1)) - I
            
            #2nd Piola stress is the energy conjugate of Green-Lagrange strain
            #Assume the problem is plane-strain in 2-D or is 3-D (needs modification for plane-stress)
            volumetric_strain = 1.0/3.0 * np.einsum('i,jk->ijk', eps.trace(axis1=1, axis2=2), np.eye(nDim))
            deviatoric_strain = eps - volumetric_strain 
            second_PK_stress = 3.0 * bulk_modulus * volumetric_strain \
                             + 2.0 * shear_modulus * deviatoric_strain
        
            #first-PK stress = deformation gradient * 2nd-PK stress
            #self.stress_ex = np.einsum('ijk,ikl->ijl', def_grad, second_PK_stress)
            self.stress_ex = second_PK_stress
            
            nodes_zeros = np.zeros((num_nodes, nDim))
            def_grad_div = np.einsum('ij,pj->pi', const, nodes_zeros)
            def_grad_grad = np.einsum('ij,pk->pijk', const, nodes_zeros)
                           
            #eps_grad = 1/2 * np.einsum('ijkm,ijl->iklm', def_grad_grad, def_grad) + 1/2 * np.einsum('ijk,ijlm->iklm', def_grad, def_grad_grad)
            #volumetric_strain_grad = 1/3 * np.einsum('im,jk->ijkm', eps_grad.trace(axis1=1, axis2=2), np.eye(nDim))
            #deviatoric_strain_grad = eps_grad - volumetric_strain_grad
            eps_div = 1/2 * (np.einsum('pijj->pi', def_grad_grad) + np.einsum('pjij->pi', def_grad_grad))
            I = np.eye(self.nDim)
            volumetric_strain_div = 1/3 * np.einsum('pijk,ij->pk', def_grad_grad, I)
            deviatoric_strain_div = eps_div - volumetric_strain_div
            
            #second_PK_stress_grad = 3.0 * bulk_modulus * volumetric_strain_grad \
            #                      + 2.0 * shear_modulus * deviatoric_strain_grad
            second_PK_stress_div = 3.0 * bulk_modulus * volumetric_strain_div \
                                 + 2.0 * shear_modulus * deviatoric_strain_div
            
            ##P_ij,i = F_ik,i S_kj + F_ik S_kj,i
            #stress_transpose_div = np.einsum('pk,pkj->pj', def_grad_div, second_PK_stress) + np.einsum('pik,pkji->pj', def_grad, second_PK_stress_grad)
            #P_ij,j = F_ik,j S_kj + F_ik S_kj,j
            #stress_transpose_div = np.einsum('pikj,pkj->pi', def_grad_grad, second_PK_stress) + np.einsum('pik,pk->pi', def_grad, second_PK_stress_div)
            stress_transpose_div = second_PK_stress_div
            
            self.body_force = - stress_transpose_div
             
        elif self.exact_problem_info[0] == 'quadratic':
            #The following (analytical) problem is considered:
            #assumption: only plane-strain or 3-d

            #u_i = A_ij x_j + A_ijk x_j x_k

            const = self.exact_problem_info[1]
            
            num_nodes = self.num_nodes
            nDim = self.nDim
            bulk_modulus = self.bulk_modulus
            shear_modulus = self.shear_modulus
            ref_pos = self.ref_pos

            #Exact solution
            self.disp_ex = np.einsum('ij,pj->pi', const[0], ref_pos) \
                         + np.einsum('ijk,pj,pk->pi', const[1], ref_pos, ref_pos) #p=node
            
            #F 
            nodes_ones = np.ones(num_nodes)
            def_grad = np.einsum('ij,p->pij', np.eye(nDim) + const[0], nodes_ones) \
                     + np.einsum('ijl,pj->pil', const[1], ref_pos) \
                     + np.einsum('ilk,pk->pil', const[1], ref_pos) 
            
            #E = 1/2 (F^T * F - I)
            I = np.tile(np.eye(nDim),(num_nodes,1,1)) #identity tensor
            #eps = 1/2 * (np.einsum('ijk,ijl->ikl', def_grad, def_grad) - I)
            eps = 0.5 * (def_grad + def_grad.transpose(0,2,1)) - I
            
            #2nd Piola stress is the energy conjugate of Green-Lagrange strain
            #Assume the problem is plane-strain in 2-D or is 3-D (needs modification for plane-stress)
            volumetric_strain = 1.0/3.0 * np.einsum('i,jk->ijk', eps.trace(axis1=1, axis2=2), np.eye(nDim))
            deviatoric_strain = eps - volumetric_strain 
            second_PK_stress = 3.0 * bulk_modulus * volumetric_strain \
                             + 2.0 * shear_modulus * deviatoric_strain
        
            #first-PK stress = deformation gradient * 2nd-PK stress
            #self.stress_ex = np.einsum('ijk,ikl->ijl', def_grad, second_PK_stress)
            self.stress_ex = second_PK_stress
            
            nodes_zeros = np.zeros((num_nodes, nDim))
            def_grad_div = np.einsum('ijj,p->pi', const[1], nodes_ones) + np.einsum('ikk,p->pi', const[1], nodes_ones)
            def_grad_grad = np.einsum('iml,p->pilm', const[1], nodes_ones) + np.einsum('ilm,p->pilm', const[1], nodes_ones)
                           
            #eps_grad = 1/2 * np.einsum('ijkm,ijl->iklm', def_grad_grad, def_grad) + 1/2 * np.einsum('ijk,ijlm->iklm', def_grad, def_grad_grad)
            #volumetric_strain_grad = 1/3 * np.einsum('im,jk->ijkm', eps_grad.trace(axis1=1, axis2=2), np.eye(nDim))
            #deviatoric_strain_grad = eps_grad - volumetric_strain_grad
            eps_div = 1/2 * (np.einsum('pijj->pi', def_grad_grad) + np.einsum('pjij->pi', def_grad_grad))
            I = np.eye(self.nDim)
            volumetric_strain_div = 1/3 * np.einsum('pijk,ij->pk', def_grad_grad, I)
            deviatoric_strain_div = eps_div - volumetric_strain_div
            
            #second_PK_stress_grad = 3.0 * bulk_modulus * volumetric_strain_grad \
            #                      + 2.0 * shear_modulus * deviatoric_strain_grad
            second_PK_stress_div = 3.0 * bulk_modulus * volumetric_strain_div \
                                 + 2.0 * shear_modulus * deviatoric_strain_div
            
            ##P_ij,i = F_ik,i S_kj + F_ik S_kj,i
            #stress_transpose_div = np.einsum('pk,pkj->pj', def_grad_div, second_PK_stress) + np.einsum('pik,pkji->pj', def_grad, second_PK_stress_grad)
            #P_ij,j = F_ik,j S_kj + F_ik S_kj,j
            #stress_transpose_div = np.einsum('pikj,pkj->pi', def_grad_grad, second_PK_stress) + np.einsum('pik,pk->pi', def_grad, second_PK_stress_div)
            stress_transpose_div = second_PK_stress_div
            
            self.body_force = - stress_transpose_div

        elif self.exact_problem_info[0] in (
                'complete-quadratic', 'complete-cubic'):
            # Complete polynomial manufactured displacement fields.  The
            # exponent pairs define the coefficient order and let the same
            # implementation evaluate exact first and second derivatives.
            if self.exact_problem_info[0] == 'complete-quadratic':
                exponents = np.array([
                    [0, 0], [1, 0], [0, 1],
                    [2, 0], [1, 1], [0, 2]], dtype=int)
            else:
                exponents = np.array([
                    [0, 0], [1, 0], [0, 1],
                    [2, 0], [1, 1], [0, 2],
                    [3, 0], [2, 1], [1, 2], [0, 3]], dtype=int)
            coefficients = np.asarray(self.exact_problem_info[1], dtype=float)
            expected_shape = (self.nDim, exponents.shape[0])
            if coefficients.shape != expected_shape:
                raise ValueError(
                    '%s coefficients must have shape %s' % (
                        self.exact_problem_info[0], expected_shape))

            x = self.ref_pos[:, 0]
            y = self.ref_pos[:, 1]

            def evaluate_monomial_derivative(x_order, y_order):
                values = np.zeros((self.num_nodes, exponents.shape[0]))
                for term, (x_power, y_power) in enumerate(exponents):
                    if x_power < x_order or y_power < y_order:
                        continue
                    factor = 1
                    for offset in range(x_order):
                        factor *= x_power-offset
                    for offset in range(y_order):
                        factor *= y_power-offset
                    values[:, term] = (
                        factor*x**(x_power-x_order)*y**(y_power-y_order))
                return values @ coefficients.T

            self.disp_ex = evaluate_monomial_derivative(0, 0)

            displacement_gradient = np.empty(
                (self.num_nodes, self.nDim, self.nDim))
            displacement_gradient[:, :, 0] = (
                evaluate_monomial_derivative(1, 0))
            displacement_gradient[:, :, 1] = (
                evaluate_monomial_derivative(0, 1))
            self.disp_gradient_ex = displacement_gradient
            strain = 0.5*(
                displacement_gradient
                + displacement_gradient.transpose(0, 2, 1))

            shear_modulus = self.shear_modulus
            lame_first = self.bulk_modulus-2.0*shear_modulus/3.0
            strain_trace = np.trace(strain, axis1=1, axis2=2)
            self.stress_ex = (
                2.0*shear_modulus*strain
                + lame_first*strain_trace[:, None, None]*np.eye(self.nDim))

            second_xx = evaluate_monomial_derivative(2, 0)
            second_xy = evaluate_monomial_derivative(1, 1)
            second_yy = evaluate_monomial_derivative(0, 2)
            self.body_force = np.empty((self.num_nodes, self.nDim))
            self.body_force[:, 0] = -(
                (lame_first+2.0*shear_modulus)*second_xx[:, 0]
                + shear_modulus*second_yy[:, 0]
                + (lame_first+shear_modulus)*second_xy[:, 1])
            self.body_force[:, 1] = -(
                shear_modulus*second_xx[:, 1]
                + (lame_first+2.0*shear_modulus)*second_yy[:, 1]
                + (lame_first+shear_modulus)*second_xy[:, 0])
            
        if self.exact_problem_info[0] == 'driven-cavity':
            # Quasi-static solid-mechanics analogue of the driven-cavity
            # benchmark.  The square is fixed on the left, right and bottom
            # walls, while the top lid is translated horizontally by u0.  The
            # top-wall value takes precedence at the two discontinuous corner
            # points.  ``disp_ex`` is used here as prescribed boundary data;
            # there is no analytical displacement solution in the interior.
            u0 = float(self.exact_problem_info[1][0])
            tolerance = 1.0e-10*(self.dx+self.dy)
            self.disp_ex = np.zeros((self.num_nodes, self.nDim))
            top_lid = self.ref_pos[:, 1] >= self.LyP-tolerance
            self.disp_ex[top_lid, 0] = u0
            self.stress_ex = np.zeros((self.num_nodes, self.nDim, self.nDim))
            self.body_force = np.zeros((self.num_nodes, self.nDim))

        if self.exact_problem_info[0] == 'cantilever':
            #Classic Timoshenko cantilever beam (plane strain), loaded by a
            #parabolic end shear of resultant P (P < 0 for a downward load).
            #Geometry: x in [0, L], y in [-c, c], with L = LxP and c = LyP
            #(clamped at x = 0).  The exact displacement field is the
            #plane-strain adaptation of the classical solution and the body
            #force vanishes identically.
            P = self.exact_problem_info[1][0]
            E = self.young_modulus
            nu = self.poisson_ratio
            L = self.LxP
            c = self.LyP
            I = 2.0*c**3/3.0
            #Plane-strain effective moduli
            E_ps = E/(1.0-nu**2)
            nu_ps = nu/(1.0-nu)
            pos_x = self.ref_pos[:, 0]
            pos_y = self.ref_pos[:, 1]
            disp_x = -(P*pos_y/(6.0*E_ps*I))*(
                (6.0*L-3.0*pos_x)*pos_x + (2.0+nu_ps)*(pos_y**2-c**2))
            disp_y = (P/(6.0*E_ps*I))*(
                3.0*nu_ps*pos_y**2*(L-pos_x)
                + (4.0+5.0*nu_ps)*c**2*pos_x
                + (3.0*L-pos_x)*pos_x**2)
            self.disp_ex = np.array([disp_x, disp_y]).transpose()
            #Exact in-plane stress (plane strain), zero body force
            sxx = -(P/I)*(L-pos_x)*pos_y
            syy = np.zeros_like(pos_x)
            sxy = (P/(2.0*I))*(c**2-pos_y**2)
            stress = np.zeros((self.num_nodes, self.nDim, self.nDim))
            stress[:, 0, 0] = sxx
            stress[:, 1, 1] = syy
            stress[:, 0, 1] = sxy
            stress[:, 1, 0] = sxy
            self.stress_ex = stress
            self.body_force = np.zeros((self.num_nodes, self.nDim))
            
    
    #Find the rows and columns of the non-zero elements of the jacobian matrix
    #Needed for the sparse matrix
    def find_non_zero_elements_of_jacobian(self):
        
        nDim = self.nDim
        families = self.families
        num_nodes = self.num_nodes
        num_neighbors = self.num_neighbors
        dof_ind = self.dof_ind
        nondof_ind = self.nondof_ind

        neigh_of_neigh = families[:,families]

        # a temporary size which should be enough to store neighbors of neighbors
        temp_size = 10*num_neighbors 
        temp = -1*np.ones((num_nodes, temp_size),dtype=np.int32)

        for node in range(num_nodes):
            this_neigh_of_neigh = np.unique(neigh_of_neigh[:,:,node])
            temp[node,:this_neigh_of_neigh.size] = this_neigh_of_neigh

        max_length = np.max((temp != -1).sum(axis=1))
        temp = temp[:,:max_length]

        #replace nodes with dof
        dof_family = np.repeat(temp[:, :, np.newaxis], nDim, axis=2).reshape(num_nodes,-1)
        dof_family *= nDim
        for i in range(1, nDim):
            dof_family[:,i::nDim] += i

        dof_family = np.repeat(dof_family[:, :], nDim, axis=0)

        #replace non dof nodes with -1
        dof_family[np.isin(dof_family,nondof_ind)] = -1
        dof_family[dof_family<0] = -1

        affected_dofs = ma.masked_equal(dof_family, -1)
        affected_dofs.harden_mask();
        
        affected_dofs_of_dof = affected_dofs[dof_ind]
        dof_ind_mat = np.zeros_like(affected_dofs_of_dof)
        for ind, this_row in enumerate(dof_ind_mat):
            this_row[:] = dof_ind[ind]

        #row and col of jacobian matrix
        self.jac_row = np.array(affected_dofs_of_dof[~affected_dofs_of_dof.mask])
        self.jac_col = np.array(dof_ind_mat[~dof_ind_mat.mask])

        #diagonal elements of jacobian is 1 for fixed_bc_nodes (nondof)
        self.jac_row = np.append(self.jac_row, nondof_ind)
        self.jac_col = np.append(self.jac_col, nondof_ind)
        
        self.affected_dofs_of_dof = affected_dofs_of_dof
        
      
    #Find the rows and columns of the non-zero elements of the jacobian matrix
    #Needed for the sparse matrix
    def find_non_zero_elements_of_jacobian2(self):
        
        nDim = self.nDim
        families = self.families
        num_nodes = self.num_nodes
        num_neighbors = self.num_neighbors
        dof_ind = self.dof_ind
        nondof_ind = self.nondof_ind

        neigh_of_neigh_of_neigh = families[:,families[:,families]]

        # a temporary size which should be enough to store neighbors of neighbors
        temp_size = 10*num_neighbors 
        temp = -1*np.ones((num_nodes, temp_size),dtype= int)

        for node in range(num_nodes):
            this_neigh_of_neigh_of_neigh = np.unique(neigh_of_neigh_of_neigh[:,:,:,node])
            temp[node,:this_neigh_of_neigh_of_neigh.size] = this_neigh_of_neigh_of_neigh

        max_length = np.max((temp != -1).sum(axis=1))
        temp = temp[:,:max_length]

        #replace nodes with dof
        dof_family = np.repeat(temp[:, :, np.newaxis], nDim, axis=2).reshape(num_nodes,-1)
        dof_family *= nDim
        for i in range(1, nDim):
            dof_family[:,i::nDim] += i

        dof_family = np.repeat(dof_family[:, :], nDim, axis=0)

        #replace non dof nodes with -1
        dof_family[np.isin(dof_family,nondof_ind)] = -1
        dof_family[dof_family<0] = -1

        affected_dofs = ma.masked_equal(dof_family, -1)
        affected_dofs.harden_mask();
        
        affected_dofs_of_dof = affected_dofs[dof_ind]
        dof_ind_mat = np.zeros_like(affected_dofs_of_dof)
        for ind, this_row in enumerate(dof_ind_mat):
            this_row[:] = dof_ind[ind]

        #row and col of jacobian matrix
        self.jac_row = np.array(affected_dofs_of_dof[~affected_dofs_of_dof.mask])
        self.jac_col = np.array(dof_ind_mat[~dof_ind_mat.mask])

        #diagonal elements of jacobian is 1 for fixed_bc_nodes (nondof)
        self.jac_row = np.append(self.jac_row, self.nondof_ind)
        self.jac_col = np.append(self.jac_col, self.nondof_ind)
        
        self.affected_dofs_of_dof = affected_dofs_of_dof
        
          
    #Set up the problem (initial settings)
    def setup_problem(self):
        
        self.create_grid()
        self.initialize_nodal_data()
        self.calculate_volumes_by_voronoi()
        # self.calculate_volumes_by_voronoi_half_boundary()
        self.set_bc()
       # self.initialize_nodal_data()
        self.find_neighbors()
        self.initialize_bond_data()
        self.evaluate_influence_state()
        self.set_exact_sol_and_body_forces()
        if self.use_linearized_model:
            self.find_non_zero_elements_of_jacobian()
        else:
            self.find_non_zero_elements_of_jacobian2()
        
        
    #Update the essential boundary displacements
    def update_essential_bc(self):
        
        self.disp[self.essential_bc_flag] = self.disp_ex[self.essential_bc_flag]
    #Update the essential boundary displacements
    def update_essential_bc_c(self):
        
        self.disp[self.essential_bc_flag] = self.disp_ex[self.essential_bc_flag]
    
    #Comptue the jacobian matrix using the linear version
    def eval_jacobian_linearized(self):
        
        num_dof = self.num_dof
        num_nodes = self.num_nodes
        nDim = self.nDim
        dof_ind = self.dof_ind
        dof_node = self.dof_node_ind
        affected_dofs_of_dof = self.affected_dofs_of_dof
        
        #Initialize (a sparse data)
        jacobian_data = np.zeros(0)
              
        #counter
        idx = 0 
        
        #Loop over nodes, compute the jacobian column only for the dof nodes
        for node in dof_node:

            #Compute the full jacobian column (3 columns for nDim=3)
            jacobian_cols = self.compute_jacobian_col(node)
                
            for coord in range(nDim):
                
                coord_ind = node*nDim + coord
                
                #check if this is a dof
                if np.any(dof_ind==coord_ind):
                    
                    jacobian_col = jacobian_cols[:,:,coord].ravel()
            
                    affected_dofs = affected_dofs_of_dof.data[idx][~affected_dofs_of_dof.mask[idx]]

                    #Select only the rows corresponding to DOFs
                    this_jacobian_col = jacobian_col[affected_dofs]
                    
                    #Add the contribution to jacobian
                    jacobian_data = np.append(jacobian_data, this_jacobian_col)
                    
                    idx += 1

                    
        #diagonal elements of jacobian is 1 for fixed_bc_nodes (nondof)
        jacobian_data = np.append(jacobian_data, np.ones_like(self.nondof_ind))

        jacobian = coo_matrix((jacobian_data, (self.jac_row, self.jac_col)), shape=(num_nodes*nDim, num_nodes*nDim))
        jacobianT = coo_matrix((jacobian_data, (self.jac_col, self.jac_row)), shape=(num_nodes*nDim, num_nodes*nDim))
        # check if k is sym
        check = jacobian - jacobianT
        np.savetxt('forcecheck/check.txt', jacobian_data)
        np.savetxt('forcecheck/k_full_row.txt', self.jac_row)
        np.savetxt('forcecheck/k_full_col.txt', self.jac_col)
        return jacobian
    
    
    #Comptue the jacobian matrix using finite differencing
    def eval_jacobian_finite_diff(self):
        
        #A small value for perturbing displacements and computing the jacobian
        epsilon = 1e-10
        
        num_dof = self.num_dof
        num_nodes = self.num_nodes
        nDim = self.nDim
        affected_dofs_of_dof = self.affected_dofs_of_dof
        
        #Initialize (a sparse data)
        jacobian_data = np.zeros(0)
        
        #Compute the current forces
        unperturbed_force = self.compute_force().ravel() #ravel the array to compute jacobian
              
        #Loop over nodes, perturb each displacement (coordinate) and compute the jacobian column
        for idx, dof in enumerate(self.dof_ind):
            
            affected_dofs = affected_dofs_of_dof.data[idx][~affected_dofs_of_dof.mask[idx]]
            
            #perturb the dof
            self.disp.ravel()[dof] += epsilon
            
            #Compute the forces in the perturbed system
            perturbed_force = self.compute_force().ravel()
            
            #Add the contribution to jacobian
            this_jacobian_col = (perturbed_force[affected_dofs] - unperturbed_force[affected_dofs])/epsilon;
            jacobian_data = np.append(jacobian_data, this_jacobian_col)

            #Return to the unperturbed setting
            self.disp.ravel()[dof] -= epsilon
            
        #diagonal elements of jacobian is 1 for fixed_bc_nodes (nondof)
        jacobian_data = np.append(jacobian_data, np.ones_like(self.nondof_ind))
        
        jacobian = coo_matrix((jacobian_data, (self.jac_row, self.jac_col)), shape=(num_nodes*nDim, num_nodes*nDim))
        jacobianT = coo_matrix((jacobian_data, (self.jac_col, self.jac_row)), shape=(num_nodes*nDim, num_nodes*nDim))
        # check if k is sym
        check = jacobian - jacobianT
        return jacobian
        
    
    #Comptue the jacobian matrix
    def eval_jacobian(self):
        
        #A small value for perturbing displacements and computing the jacobian
        epsilon = 1e-3
        
        #Initialize 
        #The jacobian is a square matrix with dimensions of num_dof * num_dof 
        #essential-related entries will be modified later
        self.jacobian = np.zeros((self.num_nodes*self.nDim, self.num_nodes*self.nDim))
        
        #Compute the current forces
        unperturbed_force = self.compute_force().ravel() #ravel the array to compute jacobian
              
        #Loop over nodes, perturb each displacement (coordinate) and compute the jacobian column
        for node_id in range(self.num_nodes):
            
            for dim in range(self.nDim):
                
                #perturb the dof
                self.disp[node_id, dim] += epsilon
                
                #Compute the forces in the perturbed system
                perturbed_force = self.compute_force().ravel() #ravel the array to compute jacobian

                #Add the contribution to jacobian
                self.jacobian[:, node_id*self.nDim+dim] += (perturbed_force - unperturbed_force)/epsilon;

                #Return to the unperturbed setting
                self.disp[node_id, dim] -= epsilon
        
    
    #The main function: quasi-static solver
    def solve(self):

        #Compute internal forces
        force = self.compute_force()
        # self.body_force = np.einsum('ij,i->ij', self.body_force, self.vol)    
        #Add body force contributions
        force += self.body_force

        if self.use_linearized_model:
            print('Computing the Jacobian matrix using the linear version...') 
            self.jacobian = self.eval_jacobian_linearized()
        else:
            print('Computing the Jacobian matrix using finite difference...') 
            self.jacobian = self.eval_jacobian_finite_diff()
        #Update essential boundary conditions

        #self.update_essential_bc()
        

        
        #Resisual is force
        residual = force.ravel()
        
        #Apply kinematic bcs
        increment = -self.disp_ex[self.essential_bc_flag] + self.disp[self.essential_bc_flag]
        residual[self.nondof_ind] = increment.ravel()

        #Compute the residual norm
        residual_norm = np.sqrt(np.sum(residual*residual)) + 20*np.max(residual)
        
        solver_iteration = 1
        
        tolerance = self.convergence_criterion
        max_solver_iterations = self.max_solver_iterations
        
        print('Residual at iteration %d: %e' % (solver_iteration,residual_norm))
        
        while residual_norm > tolerance:
            if solver_iteration > max_solver_iterations:
                print('Solver did not converge within the specified limit of maximum iterations.')
                break
                
            previous_residual_norm = residual_norm
            
            # ##A sparse jacobian matrix is computed
            # if(((solver_iteration-1)%self.steps_btw_jacobian_eval)==0):
            #     if self.use_linearized_model:
            #         print('Computing the Jacobian matrix using the linear version...') 
            #         self.jacobian = self.eval_jacobian_linearized()
            #     else:
            #         print('Computing the Jacobian matrix using finite difference...') 
            #         self.jacobian = self.eval_jacobian_finite_diff()

            #deltaU = - gmres(self.jacobian, residual)[0]
            #
            deltaU = -spsolve(self.jacobian,residual)
            self.disp += deltaU.reshape(self.num_nodes, self.nDim)

            #Compute internal forces
            internal_force = self.compute_force()

            #Resisual is force
            residual = internal_force + self.body_force 

            residual = residual.ravel()

            #Apply essential bc
            increment = -self.disp_ex[self.essential_bc_flag] + self.disp[self.essential_bc_flag]
            residual[self.nondof_ind] = increment.ravel()
            #print('max residual is = ', max(residual))
            #Compute the residual norm
            residual_norm = np.sqrt(np.sum(residual*residual)) + 20*np.max(residual)
        
            if residual_norm > previous_residual_norm:
                print('Warning: Residual increasing') 
            
            solver_iteration += 1
        
            print('Residual at iteration %d: %e' % (solver_iteration,residual_norm))
        
        
    ##POST-PROCESSING
                        
    #Evaluate the error between exact and approximate solutions
    def eval_L2_error_disp(self):
        
        err = self.disp_ex[~self.essential_bc_flag] - self.disp[~self.essential_bc_flag]
        non_essential_vols = np.repeat(self.vol, self.nDim).reshape(self.num_nodes, self.nDim)[~self.essential_bc_flag]
        self.L2_err_disp = np.sqrt(np.sum(err*err*non_essential_vols))
        self.write('L2-error in disp = %e\n' % (self.L2_err_disp))
        
        return self.L2_err_disp
            
    #Evaluate the error between exact and approximate solutions
    def eval_RMS_error_disp(self):
        
        err = self.disp_ex[~self.essential_bc_flag] - self.disp[~self.essential_bc_flag]
        self.RMS_err_disp = np.sqrt(np.sum(err*err)/err.size)
        self.write('RMS-error in disp = %e\n' % (self.RMS_err_disp))
        
        return self.RMS_err_disp
            
    #Evaluate the error between exact and approximate solutions
    def eval_L2_error_stress(self):
        
        err = self.stress_ex - self.stress
        self.L2_err_stress = np.sqrt(np.sum(err.transpose(1,2,0)*err.transpose(1,2,0)*self.vol))
        self.write('L2-error in stress = %e\n' % (self.L2_err_stress))
        
        return self.L2_err_stress
            
    #Evaluate the error between exact and approximate solutions
    def eval_RMS_error_stress(self):
        
        err = self.stress_ex - self.stress
        num_err = err.shape[0]*err.shape
        self.RMS_err_stress = np.sqrt(np.sum(err*err)/(err.size))
        self.write('RMS-error in stress = %e\n' % (self.RMS_err_stress))
        
        return self.RMS_err_stress
        
    
    #Plot the discrete system
    def plot_grid(self, figsize=(9,9), markersize=3):
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(self.nodes[~self.essential_bc_flag][::2], self.nodes[~self.essential_bc_flag][1::2], 'ok', markersize=markersize)
        ax.plot(self.nodes[self.essential_bc_flag][::2], self.nodes[self.essential_bc_flag][1::2], 'ob', markersize=markersize)
        ax.plot(self.nodes_bc[:,0], self.nodes_bc[:,1], 'or', markersize=markersize)
        
        ax.set_aspect('equal', 'box');
        ax.tick_params(labelsize=16);
        ax.set_xlabel('x', fontsize=20);
        ax.set_ylabel('y', fontsize=20);
        
        
    #Contour plot the solution
    def plot_disp(self, figsize_base=(7,7), cmap="jet"):
        fig, axes = plt.subplots(figsize=(figsize_base[0]*self.nDim, figsize_base[1]), ncols=self.nDim)
        
        for idx, ax in enumerate(axes):
            data = self.disp[:,idx]
            levels = np.linspace(np.minimum(0, data.min()), np.maximum(0, data.max()), 50)
            cntr = ax.tricontourf(self.nodes[:,0], self.nodes[:,1], data, levels=levels, cmap="jet")
            ax.set_title('displacement '+str(idx+1));
            ax.set_aspect('equal', 'box');
            fig.colorbar(cntr, ax=ax)
        
        
    #Contour plot the solution for data 
    def plot_disp(self, figsize_base=(7,7), cmap="jet"):
        fig, axes = plt.subplots(figsize=(figsize_base[0]*self.nDim, figsize_base[1]), ncols=self.nDim)
        
        for idx, ax in enumerate(axes):
            data = self.disp[:,idx]
            levels = np.linspace(np.minimum(0, data.min()), np.maximum(0, data.max()), 50)
            cntr = ax.tricontourf(self.nodes[:,0], self.nodes[:,1], data, levels=levels, cmap="jet")
            ax.set_title('displacement '+str(idx+1));
            ax.set_aspect('equal', 'box');
            fig.colorbar(cntr, ax=ax)
        
        
    def plot_stress(self, figsize_base=(7,7), cmap="jet"):
        fig, axes = plt.subplots(figsize=(figsize_base[0]*self.nDim, figsize_base[1]*self.nDim), 
                                 nrows=self.nDim, ncols=self.nDim)
        
        for idx1, axes1 in enumerate(axes):
            for idx2, ax in enumerate(axes1):
                data = self.stress[:,idx1,idx2]
                levels = np.linspace(np.minimum(0, data.min()), np.maximum(0, data.max()), 50)
                cntr = ax.tricontourf(self.nodes[:,0], self.nodes[:,1], data, levels=levels, cmap="jet")
                ax.set_title(r'$\sigma_{%d %d}$' % (idx1, idx2));
                ax.set_aspect('equal', 'box');
                cbar = fig.colorbar(cntr, ax=ax)
                cbar.set_clim(np.minimum(0, data.min()), np.minimum(0, data.max()))
        
        
    #Contour plot the solution
    def plot_disp_exact(self, figsize_base=(7,7), cmap="jet"):
        fig, axes = plt.subplots(figsize=(figsize_base[0]*self.nDim, figsize_base[1]), ncols=self.nDim)
        
        for idx, ax in enumerate(axes):
            data = self.disp_ex[:,idx]
            levels = np.linspace(np.minimum(0, data.min()), np.maximum(0, data.max()), 50)
            cntr = ax.tricontourf(self.nodes[:,0], self.nodes[:,1], data, levels=levels, cmap="jet")
            ax.set_title('displacement '+str(idx+1));
            ax.set_aspect('equal', 'box');
            fig.colorbar(cntr, ax=ax)
        
        
    def plot_stress_exact(self, figsize_base=(7,7), cmap="jet"):
        fig, axes = plt.subplots(figsize=(figsize_base[0]*self.nDim, figsize_base[1]*self.nDim), 
                                 nrows=self.nDim, ncols=self.nDim)
        
        for idx1, axes1 in enumerate(axes):
            for idx2, ax in enumerate(axes1):
                data = self.stress_ex[:,idx1,idx2]
                levels = np.linspace(np.minimum(0, data.min()), np.maximum(0, data.max()), 50)
                cntr = ax.tricontourf(self.nodes[:,0], self.nodes[:,1], data, levels=levels, cmap="jet")
                ax.set_title(r'$\sigma_{%d %d}$' % (idx1, idx2));
                ax.set_aspect('equal', 'box');
                cbar = fig.colorbar(cntr, ax=ax)
           
        
    def save_data_to_file(self, folder_name):
        
        # save the solution
        disp = self.disp
        nodes = self.ref_pos
        u = self.disp_ex
        np.savetxt(folder_name+'/disp.txt', disp)
        np.savetxt(folder_name+'/nodes.txt', nodes)
        np.savetxt(folder_name+'/exact.txt', u)
        
        # save the errors
        L2_error_disp = self.eval_L2_error_disp()
        RMS_error_disp = self.eval_RMS_error_disp()
        
        f = open(folder_name+'/L2_error_disp.txt', "w")
        f.write(str(L2_error_disp))
        f.close()
        
        f = open(folder_name+'/RMS_error_disp.txt', "w")
        f.write(str(RMS_error_disp))
        f.close()
#The original correspondence model with RK functions

class PD(QSsolver2D):
    
    def __init__(self, square_length_x_negative, square_length_x_positive, 
                 square_length_y_negative, square_length_y_positive,
                 base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
                 Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                 Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                 Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                 Influence_function='B-spline', Max_possible_neighbors=100, List_of_vertices_for_bc=np.array([]), 
                 List_of_coordinates_for_bc=np.array([]), 
                 Convergence_criterion=1e-6, Max_solver_iterations=100,
                 order_of_accuracy=1, Steps_btw_jacobian_eval=5, Use_linearized_model=False):
        
        super().__init__(square_length_x_negative, square_length_x_positive, 
                         square_length_y_negative, square_length_y_positive,
                         base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon, 
                         Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                         Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                         Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                         Influence_function, Max_possible_neighbors, List_of_vertices_for_bc, 
                         List_of_coordinates_for_bc, Convergence_criterion, Max_solver_iterations, 
                         Steps_btw_jacobian_eval, Use_linearized_model)
        
        self.N_order = order_of_accuracy
        
    
    #Initialize node-associated data arrays
    def initialize_nodal_data(self):
        
        super().initialize_nodal_data() 
        
     
    #For the detials of RKPD, refer to Hillman et al. (2019). Computational Particle Mechanics. 
    def compute_Q(self):
        
        #Calculate dimension of Q first
        Q_dim = 0
        for k in range(1, self.N_order+1):
            # Get all combinations of the dimensions with length k
            comb = combinations_with_replacement(np.arange(self.nDim), k) 
            Q_dim += len(list(comb))
            
        self.Q = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        
        #Iterate over all combinations and calculate Q
        idx = 0
        for k in range(1, self.N_order+1):
            #Get all combinations of the dimensions with length k
            combinations = combinations_with_replacement(np.arange(self.nDim), k) 
            for comb in combinations:
                #Iterate over each X_p in the combination 
                for p in comb:
                    self.Q[:,:,idx] *= self.ref_pos_state[:,:,p]
                #Advance the index
                idx += 1
        
        self.Q_hat = np.zeros((Q_dim, self.nDim))
        for i in range(self.nDim):
            self.Q_hat[i,i] = 1.0 
                
        
    def compute_M(self):
        
        #Compute Q matrix
        self.compute_Q()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        M = np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_state, self.neighbor_vol) #(num_nodes, qDim, qDim)
        
        #Compute inverse of the M tensor
        self.M_inv = np.linalg.inv(M)
        
        
    def compute_Phi(self):
        
        #Compute M matrix
        self.compute_M()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        self.Phi = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_state) #(num_nodes, nDim)
                 
        
    def compute_alpha(self):
        
        nodal_v = np.einsum('ij,ij->j', self.influence_state, self.neighbor_vol) 
        
        self.alpha_state = np.einsum('ij,j->ij', self.influence_state, 1/nodal_v) 
        
        
    #Set up the problem (initial settings)
    def setup_problem(self):
        
        #elasticity tensor
        dirac_delta = np.eye(self.nDim)
        k = self.bulk_modulus
        mu = self.shear_modulus
        # plane strain matrix

        lamda = k - 2/3*mu
        self.C_tensor = lamda * np.einsum('ij,kl->ijkl', dirac_delta, dirac_delta) 
        self.C_tensor += mu * ( np.einsum('ik,jl->ijkl', dirac_delta, dirac_delta) + np.einsum('il,jk->ijkl', dirac_delta, dirac_delta) )
        
        
        super().setup_problem()
        
        self.compute_Phi()
        self.compute_alpha()
        
       
    #Compute deformation gradient
    #Need to be evaluated only for the bulk nodes
    def compute_deformation_gradient_at_node_level(self):
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)
        
        #i=neighbor, j=node
        I = np.tile(np.eye(self.nDim),(self.num_nodes,1,1)) #identity tensor
        self.disp_grad = np.einsum('ijk,ijl,ij->jkl', self.disp_state, self.Phi, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.def_grad = I + self.disp_grad
             

    #Evaluate stress using the computed strain
    #Bulk nodes need evaluation
    def compute_first_Piola_stress_at_node_level(self):
        
        #Compute the deformation gradient
        self.compute_deformation_gradient_at_node_level()
        
        self.stress = np.einsum('ijkl,pkl->pij', self.C_tensor, self.disp_grad)
        
        
    #Comptue force density
    def compute_force(self):
        
        #Compute the 1st Piola stress
        self.compute_first_Piola_stress_at_node_level()
        
        self.force_state = np.einsum('jkl,ijl->ijk', self.stress, self.Phi)
        
        force = np.einsum('ijk,ij->jk', self.force_state, self.neighbor_vol)
        
        for j in range(self.num_nodes):
            for ind, i in enumerate(self.families[:,j]):
                force[i] -= self.force_state[ind,j] * self.vol[j]
            
            
        return force
    
    
    #Compute the jacobian column corresponding to a node and coordinate (x/y/z)
    def compute_jacobian_col(self, node):
                
        nDim = self.nDim
        num_neighbors = self.num_neighbors
        num_nodes = self.num_nodes
        vol = self.vol
        C_tensor = self.C_tensor
        neighbor_vol = self.neighbor_vol
        
        Phi = self.Phi
        
        del_force = np.zeros((num_nodes, nDim, nDim))
        
        families = self.families
        this_family = np.unique(families[:,families[:,node]])
        
        for idr, r in enumerate(this_family):
            this_neighbor_family = families[:,r]
            unique_neighbors = np.unique(this_neighbor_family).size
            this_families_of_families = this_neighbor_family[:unique_neighbors]
            for idp, p in enumerate(this_families_of_families):
                if p == node:
                    for idq, q in enumerate(this_families_of_families):
                        del_f = np.einsum('ikjt,t,k->ij', C_tensor, Phi[idp,r], Phi[idq,r]) * vol[p]
                        if r == node:
                            del_f -= np.einsum('ikjt,qt,q,k->ij', C_tensor, Phi[:,r], neighbor_vol[:,r], Phi[idq,r])
                        del_force[r] += del_f * vol[q]
                        del_force[q] -= del_f * vol[r]
        
        
        return del_force


#A 2-D material model based on NSNI 

class NSCPD(QSsolver2D):
    
    def __init__(self, square_length_x_negative, square_length_x_positive, 
                 square_length_y_negative, square_length_y_positive,
                 base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
                 Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                 Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                 Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                 Influence_function='B-spline', Max_possible_neighbors=100, List_of_vertices_for_bc=np.array([]), 
                 List_of_coordinates_for_bc=np.array([]), 
                 Convergence_criterion=1e-6, Max_solver_iterations=100,
                 order_of_accuracy=1, Steps_btw_jacobian_eval=5, Use_linearized_model=True):
        
        super().__init__(square_length_x_negative, square_length_x_positive, 
                         square_length_y_negative, square_length_y_positive,
                         base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon, 
                         Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                         Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                         Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                         Influence_function, Max_possible_neighbors, List_of_vertices_for_bc, 
                         List_of_coordinates_for_bc, Convergence_criterion, Max_solver_iterations, 
                         Steps_btw_jacobian_eval, Use_linearized_model)
        
        self.N_order = order_of_accuracy
    
    #Initialize node-associated data arrays
    def initialize_nodal_data(self):
        
        super().initialize_nodal_data() 
        
     
    #For the detials of RKPD, refer to Hillman et al. (2019). Computational Particle Mechanics. 
    def compute_Q(self):
        
        nDim = self.nDim
        
        #Calculate dimension of Q first
        Q_dim = 0
        for k in range(1, self.N_order+1):
            # Get all combinations of the dimensions with length k
            comb = combinations_with_replacement(np.arange(self.nDim), k) 
            Q_dim += len(list(comb))
            
        self.Q = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        self.QX = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        self.QY = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))

        #Iterate over all combinations and calculate Q
        idx = 0
        for k in range(1, self.N_order+1):
            #Get all combinations of the dimensions with length k
            combinations = combinations_with_replacement(np.arange(self.nDim), k) 
            for comb in combinations:
                #Iterate over each X_p in the combination 
                for p in comb:
                    self.Q[:,:,idx] *= self.ref_pos_state[:,:,p]
                    self.QX[:,:,idx] *= self.ref_pos_state_dx[:,:,p]
                    self.QY[:,:,idx] *= self.ref_pos_state_dy[:,:,p]
                #Advance the index
                idx += 1
        
        self.Q_hat = np.zeros((Q_dim, Q_dim))
        for i in range(self.nDim):
            self.Q_hat[i,i] = 1.0 
        # if self.N_order == 1:
        #     self.Q_hat[2,2] = 0.0
        #     self.Q_hat[3,3] = 1.0
        #     self.Q_hat[4,4] = 0.0
            

            
                
        
    def compute_M(self):
        
        #Compute Q matrix
        self.compute_Q()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node 
        # Q dimension n_neiborghes * nodes * dimension
        # influence state n_neibors *nodes
        self.M = np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_state, self.neighbor_vol) #(num_nodes, qDim, qDim)
        self.MX = np.einsum('ijk,ijl,ij,ij->jkl', self.QX, self.Q, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.QX, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_statedx, self.neighbor_vol)   #(num_nodes, qDim, qDim)
        self.MY = np.einsum('ijk,ijl,ij,ij->jkl', self.QY, self.Q, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.QY, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_statedy, self.neighbor_vol)    #(num_nodes, qDim, qDim)


            
        #Compute inverse of the M tensor
        self.M_inv = np.linalg.inv(self.M)
        self.M_invx = -np.einsum('ijk,ikl,ilm->ijm', self.M_inv, self.MX, self.M_inv)
        self.M_invy = -np.einsum('ijk,ikl,ilm->ijm', self.M_inv, self.MY, self.M_inv)
        
        
    def compute_Phi(self):
        
        #Compute M matrix
        self.compute_M()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        Phi = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_state) #(num_nodes, nDim)

        Phix = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_invx, self.Q, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.QX, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_statedx) 

        Phiy = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_invy, self.Q, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.QY, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_statedy) 
        PHIXY_AVERAGE = (Phix[:,:,1] + Phiy[:,:,0])/2.0

        temp = np.zeros((self.num_nodes, self.nDim),dtype=np.double)
        tempx  = np.zeros((self.num_neighbors,self.num_nodes),dtype=np.double)
        tempy  = np.zeros((self.num_neighbors,self.num_nodes),dtype=np.double)
        tempxy  = np.zeros((self.num_neighbors,self.num_nodes),dtype=np.double)
        temp = np.einsum('ijk,ij->jk',Phi,self.neighbor_vol)
        for j in range(self.num_nodes):
            tempx[:,j] = Phi[:,j,0]*temp[j,0]
            tempy[:,j] = Phi[:,j,1]*temp[j,1]
            tempxy[:,j] = (Phi[:,j,0]*temp[j,1] +Phi[:,j,1]*temp[j,0])/2.0

        nDim = self.nDim
        self.Phi1 = Phi[:,:,:nDim] #dx, dy
        self.Phi2 = np.zeros((self.num_neighbors, self.num_nodes, nDim, nDim))
        self.Phi2[:,:,0,0] = Phix[:,:,0] - tempx
        self.Phi2[:,:,1,1] = Phiy[:,:,1] - tempy
        self.Phi2[:,:,1,0] = PHIXY_AVERAGE - tempxy
        self.Phi2[:,:,0,1] = PHIXY_AVERAGE - tempxy
        if self.N_order>1:
            self.Phi3 = np.zeros((self.num_neighbors, self.num_nodes, nDim, nDim, nDim))
            self.Phi3[:,:,:,0,0] = Phi[:,:,5:7]
            self.Phi3[:,:,:,0,1] = Phi[:,:,6:8]
            self.Phi3[:,:,:,1,0] = Phi[:,:,6:8]
            self.Phi3[:,:,:,1,1] = Phi[:,:,7:9]
            
        
    def compute_alpha(self):
        
        nodal_v = np.einsum('ij,ij->j', self.influence_state, self.neighbor_vol) 
        
        self.alpha_state = np.einsum('ij,j->ij', self.influence_state, 1/nodal_v) 
            
        
    def compute_beta(self):
        
        nDim = self.nDim
        num_nodes = self.num_nodes
        v = self.vol
        
        h = v**(1/nDim)
        
        self.betaX = 0
        self.betaXX = np.zeros((num_nodes, nDim, nDim))
        for i in range(nDim):
            self.betaXX[:,i,i] = h**2/12
        
        if self.N_order>1:
            self.betaXXX = 0
            self.betaXXXX = np.zeros((num_nodes, nDim, nDim, nDim, nDim))
            for i in range(nDim):
                self.betaXXXX[:,i,i,i,i] = h**4/80
            for i in range(nDim):
                for j in range(nDim):
                    if i != j:
                        self.betaXXXX[:,i,i,j,j] = h**4/144
                        self.betaXXXX[:,i,j,i,j] = h**4/144
                        self.betaXXXX[:,i,j,j,i] = h**4/144
                        
                        
    #Set up the problem (initial settings)
    def setup_problem(self):

        #elasticity tensor
        dirac_delta = np.eye(self.nDim)
        k = self.bulk_modulus
        mu = self.shear_modulus
        lamda = k - 2/3*mu
        self.C_tensor = lamda * np.einsum('ij,kl->ijkl', dirac_delta, dirac_delta) 
        self.C_tensor += mu * ( np.einsum('ik,jl->ijkl', dirac_delta, dirac_delta) + np.einsum('il,jk->ijkl', dirac_delta, dirac_delta) )
        
        super().setup_problem()
        
        self.compute_Phi()
        self.compute_alpha()
        self.compute_beta()
        
       
    #Compute strain
    def compute_strain(self):
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)
        
        #i=neighbor, j=node
        self.disp_grad = np.einsum('ijk,ijl,ij->jkl', self.disp_state, self.Phi1, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.strain = (self.disp_grad + np.transpose(self.disp_grad, (0, 2, 1)))/2
        
        self.disp_grad_grad = np.einsum('ijk,ijlm,ij->jklm', self.disp_state, self.Phi2, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.strain_grad = (self.disp_grad_grad + np.transpose(self.disp_grad_grad, (0, 2, 1, 3)))/2
        
        if self.N_order>1:
            self.disp_grad_hess = np.einsum('ijk,ijlmp,ij->jklmp', self.disp_state, self.Phi3, self.neighbor_vol) #(num_nodes, nDim, nDim)
            self.strain_hess = (self.disp_grad_hess + np.transpose(self.disp_grad_hess, (0, 2, 1, 3, 4)))/2

    #Evaluate stress using the computed strain
    def compute_stress(self):
        
        #Compute the strain
        self.compute_strain()
        
        self.stress = np.einsum('ijkl,pkl->pij', self.C_tensor, self.strain)
        
        
    #Comptue force density
    def compute_force(self):
        
        #Compute the stress
        self.compute_stress()
        
        stress = self.stress
        ref_pos_state = self.ref_pos_state
        alpha = self.alpha_state
        families = self.families
        neighbor_vol = self.neighbor_vol
        
        Phi1 = self.Phi1

        self.force_state = np.einsum('pij,qpj->qpi', stress, Phi1) 
        
        ### first order corrections
        Phi2 = self.Phi2
        betaX = self.betaX
        betaXX = self.betaXX
        stress_grad = np.einsum('ijkl,pklm->pijm', self.C_tensor, self.strain_grad)
#         DstressPhi1 = np.einsum('pijk,qpj->qpik', stress_grad, Phi1)
#         stressPhi2 = np.einsum('pij,qpjk->qpik', stress, Phi2)
#         self.force_state += np.einsum('pk,qpik->qpi', betaX, DstressPhi1 + stressPhi2)
        DstressPhi2 = np.einsum('pijk,qpjl->qpikl', stress_grad, Phi2)
        self.force_state += np.einsum('pkl,qpikl->qpi', betaXX, DstressPhi2)
        
        ### second order corrections
        if self.N_order>1:
            Phi3 = self.Phi3
            betaXXX = self.betaXXX
            betaXXXX = self.betaXXXX
            stress_hess = np.einsum('ijkl,pklmn->pijmn', self.C_tensor, self.strain_hess)
            
            DDstressPhi1 = np.einsum('pijkl,qpj->qpikl', stress_hess, Phi1)
            stressPhi3 = np.einsum('pij,qpjkl->qpikl', stress, Phi3)
            self.force_state += 0.5 * np.einsum('pkl,qpikl->qpi', betaXX, DDstressPhi1 + stressPhi3)
            #DDstressPhi2 = np.einsum('pijlm,qpjk->qpilmk', stress_hess, Phi2)
            #DstressPhi3 = np.einsum('pijm,qpjkl->qpilmk', stress_grad, Phi3)
            #self.force_state += 0.5 * np.einsum('pklm,qpilmk->qpi', betaXXX, DDstressPhi2 + DstressPhi3)
            DDstressPhi3 = np.einsum('pijmn,qpjkl->qpimnkl', stress_hess, Phi3)
            self.force_state += 0.25*np.einsum('pklmn,qpimnkl->qpi', betaXXXX, DDstressPhi3)

        force = np.einsum('ijk,ij->jk', self.force_state, self.neighbor_vol)
        # force = np.einsum('ij,i->ij', force, self.vol)
        #force = np.einsum('ij,i->ij', force, self.vol)
        for p in range(self.num_nodes):
            for ind, q in enumerate(families[:,p]):
                force[q] -= self.force_state[ind,p] * self.vol[q]
        # np.savetxt('forcecheck/force_full.txt', force)  
        return force
    
    
    #Compute the jacobian column corresponding to a node and coordinate (x/y/z)
    def compute_jacobian_col(self, node):
                
        nDim = self.nDim
        num_neighbors = self.num_neighbors
        num_nodes = self.num_nodes
        vol = self.vol
        C_tensor = self.C_tensor
        neighbor_vol = self.neighbor_vol
        
        families = self.families
        this_family = np.unique(families[:,families[:,node]])
        
        Phi1 = self.Phi1
        
        ### first order corrections
        Phi2 = self.Phi2
        betaX = self.betaX
        betaXX = self.betaXX
        
        ### second order corrections
        if self.N_order>1:
            Phi3 = self.Phi3
            betaXXX = self.betaXXX
            betaXXXX = self.betaXXXX
        
        del_force = np.zeros((num_nodes, nDim, nDim))
        
        families = self.families
        this_family = np.unique(families[:,families[:,node]])
        
        for idr, r in enumerate(this_family):
            this_neighbor_family = families[:,r]
            unique_neighbors = np.unique(this_neighbor_family).size
            this_families_of_families = this_neighbor_family[:unique_neighbors]
            for idp, p in enumerate(this_families_of_families):
                if p == node:
                    for idq, q in enumerate(this_families_of_families):
                        
                        del_f = np.einsum('ikjt,t,k->ij', C_tensor, Phi1[idp,r], Phi1[idq,r]) * vol[p]
                        if r == node:
                            del_f -= np.einsum('ikjt,qt,q,k->ij', C_tensor, Phi1[:,r], neighbor_vol[:,r], Phi1[idq,r])
                           
                        ### first order corrections
                        del_f += np.einsum('lm,ikjt,tl,km->ij', betaXX[r], C_tensor, Phi2[idp,r], Phi2[idq,r]) * vol[p]
                        if r == node:
                            del_f -= np.einsum('lm,ikjt,qtl,q,km->ij', betaXX[r], C_tensor, Phi2[:,r], neighbor_vol[:,r], Phi2[idq,r])
                        
                        ### second order corrections
                        if self.N_order>1:
                            del_f += 0.5 * np.einsum('lm,ikjt,tlm,k->ij', betaXX[r], C_tensor, Phi3[idp,r], Phi1[idq,r]) * vol[p]
                            del_f += 0.5 * np.einsum('lm,ikjt,t,klm->ij', betaXX[r], C_tensor, Phi1[idp,r], Phi3[idq,r]) * vol[p]
                            del_f += 0.25 * np.einsum('lmnp,ikjt,tnp,klm->ij', betaXXXX[r], C_tensor, Phi3[idp,r], Phi3[idq,r]) * vol[p]
                            if r == node:
                                del_f -= 0.5 * np.einsum('lm,ikjt,qtlm,q,k->ij', betaXX[r], C_tensor, Phi3[:,r], neighbor_vol[:,r], Phi1[idq,r])
                                del_f -= 0.5 * np.einsum('lm,ikjt,qt,q,klm->ij', betaXX[r], C_tensor, Phi1[:,r], neighbor_vol[:,r], Phi3[idq,r])
                                del_f -= 0.25 * np.einsum('lmnp,ikjt,qtnp,q,klm->ij', betaXXXX[r], C_tensor, Phi3[:,r], neighbor_vol[:,r], Phi3[idq,r])

            
                        del_force[r] += del_f * vol[q]
                        del_force[q] -= del_f * vol[q]
        
        return del_force

#A 2-D material model based on Bond-Level PD with RK shape functions

class BAPD(QSsolver2D):
    
    def __init__(self, square_length_x_negative, square_length_x_positive, 
                 square_length_y_negative, square_length_y_positive,
                 base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
                 Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                 Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                 Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                 Influence_function='B-spline', Max_possible_neighbors=100, List_of_vertices_for_bc=np.array([]), 
                 List_of_coordinates_for_bc=np.array([]), 
                 Convergence_criterion=1e-6, Max_solver_iterations=100,
                 order_of_accuracy=1, Steps_btw_jacobian_eval=5, Use_linearized_model=True):
        
        super().__init__(square_length_x_negative, square_length_x_positive, 
                         square_length_y_negative, square_length_y_positive,
                         base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon, 
                         Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                         Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                         Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                         Influence_function, Max_possible_neighbors, List_of_vertices_for_bc, 
                         List_of_coordinates_for_bc, Convergence_criterion, Max_solver_iterations, 
                         Steps_btw_jacobian_eval, Use_linearized_model)
        
        self.N_order = order_of_accuracy
        
    
    #Initialize node-associated data arrays
    def initialize_nodal_data(self):
        
        super().initialize_nodal_data() 
        
     
    #For the detials of RKPD, refer to Hillman et al. (2019). Computational Particle Mechanics. 
    def compute_Q(self):
        
        #Calculate dimension of Q first
        Q_dim = 0
        for k in range(1, self.N_order+1):
            # Get all combinations of the dimensions with length k
            comb = combinations_with_replacement(np.arange(self.nDim), k) 
            Q_dim += len(list(comb))
            
        self.Q = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        
        #Iterate over all combinations and calculate Q
        idx = 0
        for k in range(1, self.N_order+1):
            #Get all combinations of the dimensions with length k
            combinations = combinations_with_replacement(np.arange(self.nDim), k) 
            for comb in combinations:
                #Iterate over each X_p in the combination 
                for p in comb:
                    self.Q[:,:,idx] *= self.ref_pos_state[:,:,p]
                #Advance the index
                idx += 1
        
        self.Q_hat = np.zeros((Q_dim, Q_dim))
        for i in range(self.nDim):
            self.Q_hat[i,i] = 1.0 
            
        if self.N_order>1:
            self.Q_hat[2,2] = 2.0
            self.Q_hat[3,3] = 1.0
            self.Q_hat[4,4] = 2.0
        
        if self.N_order>2:
            self.Q_hat[5,5] = 6.0
            self.Q_hat[6,6] = 2.0
            self.Q_hat[7,7] = 2.0
            self.Q_hat[8,8] = 6.0
            
        if self.N_order>3:
            print('Warning: Orders higher than 3 needs to be implemented yet.')
            exit()
                
        
    def compute_M(self):
        
        #Compute Q matrix
        self.compute_Q()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        M = np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_state, self.neighbor_vol) #(num_nodes, qDim, qDim)
        
        #Compute inverse of the M tensor
        self.M_inv = np.linalg.inv(M)
        
        
    def compute_Phi(self):
        
        #Compute M matrix
        self.compute_M()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        Phi = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_state) #(num_nodes, nDim)
        
        nDim = self.nDim
        
        self.Phi1 = Phi[:,:,:nDim] #dx, dy
                             
        if self.N_order>1:
            self.Phi2 = np.zeros((self.num_neighbors, self.num_nodes, nDim, nDim))
            self.Phi2[:,:,:,0] = Phi[:,:,2:4]
            self.Phi2[:,:,:,1] = Phi[:,:,3:5]
        
        if self.N_order>2:
            self.Phi3 = np.zeros((self.num_neighbors, self.num_nodes, nDim, nDim, nDim))
            self.Phi3[:,:,:,0,0] = Phi[:,:,5:7]
            self.Phi3[:,:,:,0,1] = Phi[:,:,6:8]
            self.Phi3[:,:,:,1,0] = Phi[:,:,6:8]
            self.Phi3[:,:,:,1,1] = Phi[:,:,7:9]
            
        self.Phi1int = np.einsum('ijk,ij->jk', self.Phi1, self.neighbor_vol)
                             
        if self.N_order>1:
            self.Phi2int = np.einsum('ijkl,ij->jkl', self.Phi2, self.neighbor_vol)
                             
        if self.N_order>2:
            self.Phi3int = np.einsum('ijklm,ij->jklm', self.Phi3, self.neighbor_vol)
        
        
    def compute_alpha(self):
        
        nodal_v = np.einsum('ij,ij->j', self.influence_state, self.neighbor_vol) 
        
        self.alpha_state = np.einsum('ij,j->ij', self.influence_state, 1/nodal_v) 
        
        ref_pos_state = self.ref_pos_state
        ref_mag_state_inv = self.ref_mag_state_inv
        neighbor_vol = self.neighbor_vol
        alpha = self.alpha_state
        
        self.alphaXxx = np.einsum('ij,ijk,ij,ij->jk', alpha, ref_pos_state, ref_mag_state_inv**2, neighbor_vol)
        self.alphaXXxx = np.einsum('ij,ijk,ijl,ij,ij->jkl', alpha, ref_pos_state, ref_pos_state, ref_mag_state_inv**2, neighbor_vol)
        self.alphaXXXxxxx = np.einsum('ij,ijk,ijl,ijm,ij,ij->jklm', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**4, neighbor_vol)
        self.alphaXXXXxxxx = np.einsum('ij,ijk,ijl,ijm,ijn,ij,ij->jklmn', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**4, neighbor_vol)
        
        if self.N_order>1:
            self.alphaXXXxx = np.einsum('ij,ijk,ijl,ijm,ij,ij->jklm', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**2, neighbor_vol)
            self.alphaXXXXXxxxx = np.einsum('ij,ijk,ijl,ijm,ijn,ijp,ij,ij->jklmnp', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**4, neighbor_vol)
            self.alphaXXXXXXxxxx = np.einsum('ij,ijk,ijl,ijm,ijn,ijp,ijq,ij,ij->jklmnpq', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**4, neighbor_vol)
        
        if self.N_order>2:
            self.alphaXXXXxx = np.einsum('ij,ijk,ijl,ijm,ijn,ij,ij->jklmn', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**2, neighbor_vol)
            self.alphaXXXXXXXxxxx = np.einsum('ij,ijk,ijl,ijm,ijn,ijp,ijq,ijr,ij,ij->jklmnpqr', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**4, neighbor_vol)
            self.alphaXXXXXXXXxxxx = np.einsum('ij,ijk,ijl,ijm,ijn,ijp,ijq,ijr,ijs,ij,ij->jklmnpqrs', alpha, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_pos_state, ref_mag_state_inv**4, neighbor_vol)
        
            
        
#     #Find the rows and columns of the non-zero elements of the jacobian matrix
#     #Needed for the sparse matrix
#     def find_non_zero_elements_of_jacobian(self):
        
#         nDim = self.nDim
#         families = self.families
#         num_nodes = self.num_nodes
#         num_neighbors = self.num_neighbors
#         dof_ind = self.dof_ind
#         nondof_ind = self.nondof_ind

#         neigh_of_neigh_of_neigh = families[:,families[:,families]]

#         # a temporary size which should be enough to store neighbors of neighbors
#         temp_size = 10*num_neighbors 
#         temp = -1*np.ones((num_nodes, temp_size),dtype=np.int)

#         for node in range(num_nodes):
#             this_neigh_of_neigh_of_neigh = np.unique(neigh_of_neigh_of_neigh[:,:,:,node])
#             temp[node,:this_neigh_of_neigh_of_neigh.size] = this_neigh_of_neigh_of_neigh

#         max_length = np.max((temp != -1).sum(axis=1))
#         temp = temp[:,:max_length]

#         #replace nodes with dof
#         dof_family = np.repeat(temp[:, :, np.newaxis], nDim, axis=2).reshape(num_nodes,-1)
#         dof_family *= nDim
#         for i in range(1, nDim):
#             dof_family[:,i::nDim] += i

#         dof_family = np.repeat(dof_family[:, :], nDim, axis=0)

#         #replace non dof nodes with -1
#         dof_family[np.isin(dof_family,nondof_ind)] = -1
#         dof_family[dof_family<0] = -1

#         affected_dofs = ma.masked_equal(dof_family, -1)
#         affected_dofs.harden_mask();
        
#         affected_dofs_of_dof = affected_dofs[dof_ind]
#         dof_ind_mat = np.zeros_like(affected_dofs_of_dof)
#         for ind, this_row in enumerate(dof_ind_mat):
#             this_row[:] = dof_ind[ind]

#         #row and col of jacobian matrix
#         self.jac_row = np.array(affected_dofs_of_dof[~affected_dofs_of_dof.mask])
#         self.jac_col = np.array(dof_ind_mat[~dof_ind_mat.mask])

#         #diagonal elements of jacobian is 1 for fixed_bc_nodes (nondof)
#         self.jac_row = np.append(self.jac_row, self.nondof_ind)
#         self.jac_col = np.append(self.jac_col, self.nondof_ind)
        
#         self.affected_dofs_of_dof = affected_dofs_of_dof
        
        
    #Set up the problem (initial settings)
    def setup_problem(self):
        
        #elasticity tensor
        dirac_delta = np.eye(self.nDim)
        k = self.bulk_modulus
        mu = self.shear_modulus
        lamda = k - 2/3*mu
        self.C_tensor = lamda * np.einsum('ij,kl->ijkl', dirac_delta, dirac_delta) 
        self.C_tensor += mu * ( np.einsum('ik,jl->ijkl', dirac_delta, dirac_delta) + np.einsum('il,jk->ijkl', dirac_delta, dirac_delta) )
        
        
        super().setup_problem()
        
        self.compute_Phi()
        self.compute_alpha()
        
       
    #Compute node-level deformation gradient
    def compute_deformation_gradient_at_node_level(self):
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)
        
        #i=neighbor, j=node
        I = np.tile(np.eye(self.nDim),(self.num_nodes,1,1)) #identity tensor
        self.disp_grad = np.einsum('ijk,ijl,ij->jkl', self.disp_state, self.Phi1, self.neighbor_vol) #(num_nodes, nDim, nDim)  
        self.def_grad = I + self.disp_grad
        
        if self.N_order>1:
            self.def_grad_grad = np.einsum('ijk,ijlm,ij->jklm', self.disp_state, self.Phi2, self.neighbor_vol) #(num_nodes, nDim, nDim)
        
        if self.N_order>2:
            self.def_grad_hess = np.einsum('ijk,ijlmp,ij->jklmp', self.disp_state, self.Phi3, self.neighbor_vol) #(num_nodes, nDim, nDim)
        

    #Evaluate point-level stress using the computed strain
    def compute_stress_at_node_level(self):
        
        self.compute_deformation_gradient_at_node_level()
        
        self.stress = np.einsum('ijkl,pkl->pij', self.C_tensor, self.disp_grad)
        
        
    #Compute bond-level deformation gradient
    def compute_deformation_gradient_at_bond_level(self):
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)

        non_uniform_def_state = (self.disp_state) \
                                - np.einsum('jkl,ijl->ijk', self.disp_grad, self.ref_pos_state) \
        
        if self.N_order>1:
            non_uniform_def_state -= 1/2 * np.einsum('jklm,ijl,ijm->ijk', self.def_grad_grad, self.ref_pos_state, self.ref_pos_state) 
                
        if self.N_order>2:  
            non_uniform_def_state -= 1/6 * np.einsum('jklmn,ijl,ijm,ijn->ijk', self.def_grad_hess, self.ref_pos_state, self.ref_pos_state, self.ref_pos_state)

        self.disp_grad_bond = self.disp_grad + np.einsum('ijk,ijl,ij->ijkl', non_uniform_def_state, self.ref_pos_state, self.ref_mag_state_inv**2) 
        self.def_grad_bond = self.def_grad + np.einsum('ijk,ijl,ij->ijkl', non_uniform_def_state, self.ref_pos_state, self.ref_mag_state_inv**2) 
        

    #Evaluate bond-level stress using the computed strain
    def compute_stress_at_bond_level(self):
        
        self.compute_deformation_gradient_at_bond_level()
        
        self.stress_at_bond_level = np.einsum('ijkl,qpkl->qpij', self.C_tensor, self.disp_grad_bond)
        
        
    #Comptue force density
    def compute_force(self):
        
        #Compute the 1st Piola stress
        self.compute_stress_at_node_level()
        self.compute_stress_at_bond_level()
        
        self.force_state = np.einsum('ij,ijkl,ijl,ij->ijk', self.alpha_state, self.stress_at_bond_level, self.ref_pos_state, self.ref_mag_state_inv**2) #(num_nodes, nDim)
        
        temp = np.einsum('ij,ijkl,ij->jkl', self.alpha_state, self.stress_at_bond_level, self.neighbor_vol) #(num_nodes, nDim)
        temp = temp - np.einsum('ij,ijkl,ijl,ijm,ij,ij->jkm', self.alpha_state, self.stress_at_bond_level, self.ref_pos_state, self.ref_pos_state, self.ref_mag_state_inv**2, self.neighbor_vol) #(num_nodes, nDim)
        
        self.force_state += np.einsum('jkl,ijl->ijk', temp, self.Phi1)
        
        if self.N_order>1:
            temp = np.einsum('ij,ijkl,ijl,ijm,ijn,ij,ij->jkmn', self.alpha_state, self.stress_at_bond_level, self.ref_pos_state, self.ref_pos_state, self.ref_pos_state, self.ref_mag_state_inv**2, self.neighbor_vol) #(num_nodes, nDim)
            self.force_state -= 1/2 * np.einsum('jklm,ijlm->ijk', temp, self.Phi2)
        
        if self.N_order>2:
            temp = np.einsum('ij,ijkl,ijl,ijm,ijn,ijp,ij,ij->jkmnp', self.alpha_state, self.stress_at_bond_level, self.ref_pos_state, self.ref_pos_state, self.ref_pos_state, self.ref_pos_state, self.ref_mag_state_inv**2, self.neighbor_vol) #(num_nodes, nDim)
            self.force_state -= 1/6 * np.einsum('jklmn,ijlmn->ijk', temp, self.Phi3)
            
            
        force = np.einsum('ijk,ij->jk', self.force_state, self.neighbor_vol)
        
        for j in range(self.num_nodes):
            for ind, i in enumerate(self.families[:,j]):
                force[i] -= self.force_state[ind,j] * self.vol[j]
            
        return force
    
    
    #Compute the jacobian column corresponding to a node and coordinate (x/y/z)
    def compute_jacobian_col(self, node):
                
        N_order = self.N_order
        nDim = self.nDim
        num_neighbors = self.num_neighbors
        num_nodes = self.num_nodes
        vol = self.vol
        C_tensor = self.C_tensor
        neighbor_vol = self.neighbor_vol
        ref_pos_state = self.ref_pos_state
        ref_mag_state_inv = self.ref_mag_state_inv
        alpha = self.alpha_state
        
        Phi1 = self.Phi1
        Phi1int = self.Phi1int
        alphaXxx = self.alphaXxx 
        alphaXXxx = self.alphaXXxx 
        alphaXXXxxxx = self.alphaXXXxxxx 
        alphaXXXXxxxx = self.alphaXXXXxxxx 
        
        if N_order>1:
            Phi2 = self.Phi2
            Phi2int = self.Phi2int
            alphaXXXxx = self.alphaXXXxx 
            alphaXXXXXxxxx = self.alphaXXXXXxxxx 
            alphaXXXXXXxxxx = self.alphaXXXXXXxxxx 
        
        if N_order>2:
            Phi3 = self.Phi3
            Phi3int = self.Phi3int
            alphaXXXXxx = self.alphaXXXXxx
            alphaXXXXXXXxxxx = self.alphaXXXXXXXxxxx
            alphaXXXXXXXXxxxx = self.alphaXXXXXXXXxxxx
            
        
        del_force = np.zeros((num_nodes, nDim, nDim))
        
        families = self.families
        this_family = np.unique(families[:,families[:,node]])
        
        for idr, r in enumerate(this_family):
            this_neighbor_family = families[:,r]
            unique_neighbors = np.unique(this_neighbor_family).size
            this_families_of_families = this_neighbor_family[:unique_neighbors]
            for idp, p in enumerate(this_families_of_families):
                if p == node:
                    for idq, q in enumerate(this_families_of_families):
                        
                        if p == q:
                            del_pq = 1
                        else:
                            del_pq = 0
                            
                        if p == r:
                            del_rp = 1
                        else:
                            del_rp = 0
                            
                        x_rq = ref_pos_state[idq,r]
                        x_inv_rq = ref_mag_state_inv[idq,r]
                        
                        x_rp = ref_pos_state[idp,r]
                        x_inv_rp = ref_mag_state_inv[idp,r]
                        
                        Phi1_rp = Phi1[idp,r]
                        Phi1_rq = Phi1[idq,r]
                        if N_order>1:
                            Phi2_rp = Phi2[idp,r]
                            Phi2_rq = Phi2[idq,r]
                        if N_order>2:
                            Phi3_rp = Phi3[idp,r]
                            Phi3_rq = Phi3[idq,r]
                            
                        Phi1int_r = Phi1int[r]
                        if N_order>1:
                            Phi2int_r = Phi2int[r]
                        if N_order>2:
                            Phi3int_r = Phi3int[r]
                            
                        vol_p = vol[p]
                        vol_q = vol[q]
                        vol_r = vol[r]
                        
                        alpha_rq = alpha[idq,r]
                        alpha_rp = alpha[idp,r]
                        
                        alphaXxx_r = alphaXxx[r]
                        alphaXXxx_r = alphaXXxx[r] 
                        alphaXXXxxxx_r = alphaXXXxxxx[r]
                        alphaXXXXxxxx_r = alphaXXXXxxxx[r]

                        if N_order>1:
                            alphaXXXxx_r = alphaXXXxx[r]
                            alphaXXXXXxxxx_r = alphaXXXXXxxxx[r]
                            alphaXXXXXXxxxx_r = alphaXXXXXXxxxx[r]

                        if N_order>2:
                            alphaXXXXxx_r = alphaXXXXxx[r]
                            alphaXXXXXXXxxxx_r = alphaXXXXXXXxxxx[r]
                            alphaXXXXXXXXxxxx_r = alphaXXXXXXXXxxxx[r]
                        
                        del_P = (del_pq - del_rp) * x_rq * x_inv_rq**2
                        temp = Phi1_rp * vol_p - del_rp * Phi1int_r
                        del_P += temp - np.einsum('u,u,t->t', temp, x_rq, x_rq) * x_inv_rq**2
                        
                        if N_order>1:
                            temp = Phi2_rp * vol_p - del_rp * Phi2int_r
                            del_P -= 1/2 * np.einsum('uv,u,v,t->t', temp, x_rq, x_rq, x_rq) * x_inv_rq**2
                            
                        if N_order>2:
                            temp = Phi3_rp * vol_p - del_rp * Phi3int_r
                            del_P -= 1/6 * np.einsum('uvw,u,v,w,t->t', temp, x_rq, x_rq, x_rq, x_rq) * x_inv_rq**2
                            
                        del_f = alpha_rq * np.einsum('t,k->tk', del_P, x_rq) * x_inv_rq**2
                        
                        # first order corrections
                        
                        del_P_int = alpha_rp * x_rp * x_inv_rp**2 * vol_p - del_rp * alphaXxx_r
                        temp = Phi1_rp * vol_p - del_rp * Phi1int_r
                        del_P_int += temp - np.einsum('u,ut->t', temp, alphaXXxx_r)
                        
                        if N_order>1:
                            temp = Phi2_rp * vol_p - del_rp * Phi2int_r
                            del_P_int -= 1/2 * np.einsum('uv,uvt->t', temp, alphaXXXxx_r)
                            
                        if N_order>2:
                            temp = Phi3_rp * vol_p - del_rp * Phi3int_r
                            del_P_int -= 1/6 * np.einsum('uvw,uvwt->t', temp, alphaXXXXxx_r)
                            
                        del_f += np.einsum('t,k->tk', del_P_int, Phi1_rq)
                        
                        
                        del_P_XXxx_int = alpha_rp * np.einsum('t,k,l->tkl', x_rp, x_rp, x_rp) * x_inv_rp**4 * vol_p - del_rp * alphaXXXxxxx_r
                        temp = Phi1_rp * vol_p - del_rp * Phi1int_r
                        del_P_XXxx_int += np.einsum('t,kl->tkl', temp, alphaXXxx_r) - np.einsum('u,utkl->tkl', temp, alphaXXXXxxxx_r)
                        
                        if N_order>1:
                            temp = Phi2_rp * vol_p - del_rp * Phi2int_r
                            del_P_XXxx_int -= 1/2 * np.einsum('uv,uvtkl->tkl', temp, alphaXXXXXxxxx_r)
                            
                        if N_order>2:
                            temp = Phi3_rp * vol_p - del_rp * Phi3int_r
                            del_P_XXxx_int -= 1/6 * np.einsum('uvw,uvwtkl->tkl', temp, alphaXXXXXXxxxx_r)
                            
                        del_f -= np.einsum('tkl,l->tk', del_P_XXxx_int, Phi1_rq)
                            
                        # second order corrections
                        
                        if N_order>1:
                        
                            del_P_XXXxx_int = alpha_rp * np.einsum('t,k,l,m->tklm', x_rp, x_rp, x_rp, x_rp) * x_inv_rp**4 * vol_p - del_rp * alphaXXXXxxxx_r
                            temp = Phi1_rp * vol_p - del_rp * Phi1int_r
                            del_P_XXXxx_int += np.einsum('t,klm->tklm', temp, alphaXXXxx_r) - np.einsum('u,utklm->tklm', temp, alphaXXXXXxxxx_r)

                            if N_order>1:
                                temp = Phi2_rp * vol_p - del_rp * Phi2int_r
                                del_P_XXXxx_int -= 1/2 * np.einsum('uv,uvtklm->tklm', temp, alphaXXXXXXxxxx_r)

                            if N_order>2:
                                temp = Phi3_rp * vol_p - del_rp * Phi3int_r
                                del_P_XXXxx_int -= 1/6 * np.einsum('uvw,uvwtklm->tklm', temp, alphaXXXXXXXxxxx_r)

                            del_f -= 1/2 * np.einsum('tklm,lm->tk', del_P_XXXxx_int, Phi2_rq)
                        
                        # third order corrections
                        
                        if N_order>2:
                        
                            del_P_XXXXxx_int = alpha_rp * np.einsum('t,k,l,m,n->tklmn', x_rp, x_rp, x_rp, x_rp, x_rp) * x_inv_rp**4 * vol_p - del_rp * alphaXXXXXxxxx_r
                            temp = Phi1_rp * vol_p - del_rp * Phi1int_r
                            del_P_XXXXxx_int += np.einsum('t,klmn->tklmn', temp, alphaXXXXxx_r) - np.einsum('u,utklmn->tklmn', temp, alphaXXXXXXxxxx_r)

                            if N_order>1:
                                temp = Phi2_rp * vol_p - del_rp * Phi2int_r
                                del_P_XXXXxx_int -= 1/2 * np.einsum('uv,uvtklmn->tklmn', temp, alphaXXXXXXXxxxx_r)

                            if N_order>2:
                                temp = Phi3_rp * vol_p - del_rp * Phi3int_r
                                del_P_XXXXxx_int -= 1/6 * np.einsum('uvw,uvwtklmn->tklmn', temp, alphaXXXXXXXXxxxx_r)

                            del_f -= 1/6 * np.einsum('tklmn,lmn->tk', del_P_XXXXxx_int, Phi3_rq)
                        
                        del_f = np.einsum('ikjt,tk->ij', C_tensor, del_f)
                        
                        del_force[r] += del_f * vol[q]
                        del_force[q] -= del_f * vol[r]
        
        
        return del_force


#A 2-D material model based on Bond-Level PD with RK shape functions

class BAPDSYM(QSsolver2D):
    
    def __init__(self, square_length_x_negative, square_length_x_positive, 
                 square_length_y_negative, square_length_y_positive,
                 base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
                 Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                 Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                 Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info,
                 Influence_function='B-spline', Max_possible_neighbors=100, List_of_vertices_for_bc=np.array([]), 
                 List_of_coordinates_for_bc=np.array([]), 
                 Convergence_criterion=1e-6, Max_solver_iterations=100,
                 order_of_accuracy=1, Steps_btw_jacobian_eval=5, Use_linearized_model=True):
        
        super().__init__(square_length_x_negative, square_length_x_positive, 
                         square_length_y_negative, square_length_y_positive,
                         base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon, 
                         Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                         Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                         Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info,
                         Influence_function, Max_possible_neighbors, List_of_vertices_for_bc, 
                         List_of_coordinates_for_bc, Convergence_criterion, Max_solver_iterations, 
                         Steps_btw_jacobian_eval, Use_linearized_model)
        
        self.N_order = order_of_accuracy
        
    
    #Initialize node-associated data arrays
    def initialize_nodal_data(self):
        
        super().initialize_nodal_data() 
        
     
    #For the detials of RKPD, refer to Hillman et al. (2019). Computational Particle Mechanics. 
    def compute_Q(self):
        
        #Calculate dimension of Q first
        Q_dim = 0
        for k in range(1, self.N_order+1):
            # Get all combinations of the dimensions with length k
            comb = combinations_with_replacement(np.arange(self.nDim), k) 
            Q_dim += len(list(comb))
            
        self.Q = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        
        #Iterate over all combinations and calculate Q
        idx = 0
        for k in range(1, self.N_order+1):
            #Get all combinations of the dimensions with length k
            combinations = combinations_with_replacement(np.arange(self.nDim), k) 
            for comb in combinations:
                #Iterate over each X_p in the combination 
                for p in comb:
                    self.Q[:,:,idx] *= self.ref_pos_state[:,:,p]
                #Advance the index
                idx += 1
        
        self.Q_hat = np.zeros((Q_dim, self.nDim))
        for i in range(self.nDim):
            self.Q_hat[i,i] = 1.0 
                
        
    def compute_M(self):
        
        #Compute Q matrix
        self.compute_Q()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        M = np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_state, self.neighbor_vol) #(num_nodes, qDim, qDim)
        
        #Compute inverse of the M tensor
        self.M_inv = np.linalg.inv(M)
        
        
    def compute_Phi(self):
        
        #Compute M matrix
        self.compute_M()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        self.Phi = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_state) #(num_nodes, nDim)
                 
        
    def compute_alpha(self):
        
        nodal_v = np.einsum('ij,ij->j', self.influence_state, self.neighbor_vol) 
        
        temp = 1/nodal_v + 1/nodal_v[self.families]
        
        self.alpha_state = np.einsum('ij,ij->ij', self.influence_state, temp/2) 
        
        
    #Set up the problem (initial settings)
    def setup_problem(self):
        
        #elasticity tensor
        dirac_delta = np.eye(self.nDim)
        k = self.bulk_modulus
        mu = self.shear_modulus
        lamda = k - 2/3*mu
        self.C_tensor = lamda * np.einsum('ij,kl->ijkl', dirac_delta, dirac_delta) 
        self.C_tensor += mu * ( np.einsum('ik,jl->ijkl', dirac_delta, dirac_delta) + np.einsum('il,jk->ijkl', dirac_delta, dirac_delta) )
       
        # nDim = self.nDim
#         dirac_delta = np.eye(self.nDim)
#         E = self.young_modulus
#         nu = self.poisson_ratio
        
#         # plane-stress 
#         self.C_tensor = np.zeros((nDim, nDim, nDim, nDim))
#         self.C_tensor[0,0,0,0] = E/(1-nu**2)
#         self.C_tensor[0,0,1,1] = E*nu/(1-nu**2)
#         self.C_tensor[1,1,0,0] = E*nu/(1-nu**2)
#         self.C_tensor[1,1,1,1] = E/(1-nu**2)
#         self.C_tensor[0,1,1,0] = E/(2*(1+nu))
#         self.C_tensor[0,1,0,1] = E/(2*(1+nu))
#         self.C_tensor[1,0,1,0] = E/(2*(1+nu))
#         self.C_tensor[1,0,0,1] = E/(2*(1+nu))
        
        super().setup_problem()
        
        self.compute_Phi()
        self.compute_alpha()
        
       
    #Compute deformation gradient
    def compute_deformation_gradient_at_node_level(self):
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)
        
        #i=neighbor, j=node
        I = np.tile(np.eye(self.nDim),(self.num_nodes,1,1)) #identity tensor
        self.disp_grad = np.einsum('ijk,ijl,ij->jkl', self.disp_state, self.Phi, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.def_grad = I + self.disp_grad
        

    #Evaluate stress using the computed strain
    def compute_stress_at_node_level(self):
        
        #Compute the deformation gradient
        self.compute_deformation_gradient_at_node_level()
        
        self.stress = np.einsum('ijkl,pkl->pij', self.C_tensor, self.disp_grad)
        
        
    #Compute deformation gradient
    def compute_deformation_gradient_at_bond_level(self):
        
        neighbor_def_grad = self.def_grad[self.families]
        neighbor_disp_grad = self.disp_grad[self.families]
        
        avg_def_grad = (neighbor_def_grad + self.def_grad)/2
        avg_disp_grad = (neighbor_disp_grad + self.disp_grad)/2
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)

        non_uniform_def_state = (self.disp_state + self.ref_pos_state) \
                                - np.einsum('ijkl,ijl->ijk', avg_def_grad, self.ref_pos_state)

        self.def_grad_bond = avg_def_grad + np.einsum('ijk,ijl,ij->ijkl', non_uniform_def_state, self.ref_pos_state, self.ref_mag_state_inv**2) 
        self.disp_grad_bond = avg_disp_grad + np.einsum('ijk,ijl,ij->ijkl', non_uniform_def_state, self.ref_pos_state, self.ref_mag_state_inv**2) 
        

    #Evaluate stress using the computed strain
    def compute_stress_at_bond_level(self):
        
        #Compute the deformation gradient
        self.compute_deformation_gradient_at_bond_level()
        
        self.stress_at_bond_level = np.einsum('ijkl,qpkl->qpij', self.C_tensor, self.disp_grad_bond)
        
        
    #Comptue force density
    def compute_force(self):
        
        #Compute the 1st Piola stress
        self.compute_stress_at_node_level()
        self.compute_stress_at_bond_level()
        
        self.force_state = np.einsum('ij,ijkl,ijl,ij->ijk', self.alpha_state, self.stress_at_bond_level, self.ref_pos_state, self.ref_mag_state_inv**2) #(num_nodes, nDim)
        
        temp = np.einsum('ij,ijkl,ij->jkl', self.alpha_state, self.stress_at_bond_level, self.neighbor_vol) #(num_nodes, nDim)
        temp = temp - np.einsum('ij,ijkl,ijl,ijm,ij,ij->jkm', self.alpha_state, self.stress_at_bond_level, self.ref_pos_state, self.ref_pos_state, self.ref_mag_state_inv**2, self.neighbor_vol) #(num_nodes, nDim)
        
        self.force_state = self.force_state + np.einsum('jkl,ijl->ijk', temp, self.Phi)
        
        force = np.einsum('ijk,ij->jk', self.force_state, self.neighbor_vol)
        
        for j in range(self.num_nodes):
            for ind, i in enumerate(self.families[:,j]):
                force[i] -= self.force_state[ind,j] * self.vol[j]
            
            
        return force

#A 2-D material model based on NSNI 

class NSCPDDEV(QSsolver2D):
    
    def __init__(self, square_length_x_negative, square_length_x_positive, 
                 square_length_y_negative, square_length_y_positive,
                 base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
                 Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                 Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                 Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                 Influence_function='B-spline', Max_possible_neighbors=100, List_of_vertices_for_bc=np.array([]), 
                 List_of_coordinates_for_bc=np.array([]), 
                 Convergence_criterion=1e-6, Max_solver_iterations=100,
                 order_of_accuracy=1, Steps_btw_jacobian_eval=5, Use_linearized_model=True):
        
        super().__init__(square_length_x_negative, square_length_x_positive, 
                         square_length_y_negative, square_length_y_positive,
                         base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon, 
                         Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                         Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                         Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info, 
                         Influence_function, Max_possible_neighbors, List_of_vertices_for_bc, 
                         List_of_coordinates_for_bc, Convergence_criterion, Max_solver_iterations, 
                         Steps_btw_jacobian_eval, Use_linearized_model)
        
        self.N_order = order_of_accuracy
    
    #Initialize node-associated data arrays
    def initialize_nodal_data(self):
        
        super().initialize_nodal_data() 
        
     
    #For the detials of RKPD, refer to Hillman et al. (2019). Computational Particle Mechanics. 
    def compute_Q(self):
        
        nDim = self.nDim
        
        #Calculate dimension of Q first
        Q_dim = 0
        for k in range(1, self.N_order+1):
            # Get all combinations of the dimensions with length k
            comb = combinations_with_replacement(np.arange(self.nDim), k) 
            Q_dim += len(list(comb))
            
        self.Q = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        self.QX = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))
        self.QY = np.ones((self.families.shape[0], self.families.shape[1], Q_dim))

        #Iterate over all combinations and calculate Q
        idx = 0
        for k in range(1, self.N_order+1):
            #Get all combinations of the dimensions with length k
            combinations = combinations_with_replacement(np.arange(self.nDim), k) 
            for comb in combinations:
                #Iterate over each X_p in the combination 
                for p in comb:
                    self.Q[:,:,idx] *= self.ref_pos_state[:,:,p]
                    self.QX[:,:,idx] *= self.ref_pos_state_dx[:,:,p]
                    self.QY[:,:,idx] *= self.ref_pos_state_dy[:,:,p]
                #Advance the index
                idx += 1
        
        self.Q_hat = np.zeros((Q_dim, Q_dim))
        for i in range(self.nDim):
            self.Q_hat[i,i] = 1.0 
        # if self.N_order == 1:
        #     self.Q_hat[2,2] = 0.0
        #     self.Q_hat[3,3] = 1.0
        #     self.Q_hat[4,4] = 0.0
            

            
                
        
    def compute_M(self):
        
        #Compute Q matrix
        self.compute_Q()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node 
        # Q dimension n_neiborghes * nodes * dimension
        # influence state n_neibors *nodes
        self.M = np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_state, self.neighbor_vol) #(num_nodes, qDim, qDim)
        self.MX = np.einsum('ijk,ijl,ij,ij->jkl', self.QX, self.Q, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.QX, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_statedx, self.neighbor_vol)   #(num_nodes, qDim, qDim)
        self.MY = np.einsum('ijk,ijl,ij,ij->jkl', self.QY, self.Q, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.QY, self.influence_state, self.neighbor_vol) \
            + np.einsum('ijk,ijl,ij,ij->jkl', self.Q, self.Q, self.influence_statedy, self.neighbor_vol)    #(num_nodes, qDim, qDim)


            
        #Compute inverse of the M tensor
        self.M_inv = np.linalg.inv(self.M)
        self.M_invx = -np.einsum('ijk,ikl,ilm->ijm', self.M_inv, self.MX, self.M_inv)
        self.M_invy = -np.einsum('ijk,ikl,ilm->ijm', self.M_inv, self.MY, self.M_inv)
        
        
    def compute_Phi(self):
        
        #Compute M matrix
        self.compute_M()
        
        #Compute outer product of bonds, then sum over all neighbors for each node
        #i=neighbor, j=node
        Phi = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_state) #(num_nodes, nDim)

        Phix = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_invx, self.Q, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.QX, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_statedx) 

        Phiy = np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_invy, self.Q, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.QY, self.influence_state) \
            + np.einsum('lk,jlm,ijm,ij->ijk', self.Q_hat, self.M_inv, self.Q, self.influence_statedy) 
        PHIXY_AVERAGE = (Phix[:,:,1] + Phiy[:,:,0])/2.0

        temp = np.zeros((self.num_nodes, self.nDim),dtype=np.double)
        tempx  = np.zeros((self.num_neighbors,self.num_nodes),dtype=np.double)
        tempy  = np.zeros((self.num_neighbors,self.num_nodes),dtype=np.double)
        tempxy  = np.zeros((self.num_neighbors,self.num_nodes),dtype=np.double)
        temp = np.einsum('ijk,ij->jk',Phi,self.neighbor_vol)
        for j in range(self.num_nodes):
            tempx[:,j] = Phi[:,j,0]*temp[j,0]
            tempy[:,j] = Phi[:,j,1]*temp[j,1]
            tempxy[:,j] = (Phi[:,j,0]*temp[j,1] +Phi[:,j,1]*temp[j,0])/2.0

        nDim = self.nDim
        self.Phi1 = Phi[:,:,:nDim] #dx, dy
        self.Phi2 = np.zeros((self.num_neighbors, self.num_nodes, nDim, nDim))
        self.Phi2[:,:,0,0] = Phix[:,:,0] - tempx
        self.Phi2[:,:,1,1] = Phiy[:,:,1] - tempy
        self.Phi2[:,:,1,0] = PHIXY_AVERAGE - tempxy
        self.Phi2[:,:,0,1] = PHIXY_AVERAGE - tempxy
        if self.N_order>1:
            self.Phi3 = np.zeros((self.num_neighbors, self.num_nodes, nDim, nDim, nDim))
            self.Phi3[:,:,:,0,0] = Phi[:,:,5:7]
            self.Phi3[:,:,:,0,1] = Phi[:,:,6:8]
            self.Phi3[:,:,:,1,0] = Phi[:,:,6:8]
            self.Phi3[:,:,:,1,1] = Phi[:,:,7:9]
            
        
    def compute_alpha(self):
        
        nodal_v = np.einsum('ij,ij->j', self.influence_state, self.neighbor_vol) 
        
        self.alpha_state = np.einsum('ij,j->ij', self.influence_state, 1/nodal_v) 
            
        
    def compute_beta(self):
        
        nDim = self.nDim
        num_nodes = self.num_nodes
        v = self.vol
        
        h = v**(1/nDim)
        
        self.betaX = 0
        self.betaXX = np.zeros((num_nodes, nDim, nDim))
        for i in range(nDim):
            self.betaXX[:,i,i] = h**2/12
        
        if self.N_order>1:
            self.betaXXX = 0
            self.betaXXXX = np.zeros((num_nodes, nDim, nDim, nDim, nDim))
            for i in range(nDim):
                self.betaXXXX[:,i,i,i,i] = h**4/80
            for i in range(nDim):
                for j in range(nDim):
                    if i != j:
                        self.betaXXXX[:,i,i,j,j] = h**4/144
                        self.betaXXXX[:,i,j,i,j] = h**4/144
                        self.betaXXXX[:,i,j,j,i] = h**4/144
                        
                        
    #Set up the problem (initial settings)
    def setup_problem(self):

        #elasticity tensor
        dirac_delta = np.eye(self.nDim)
        k = self.bulk_modulus
        mu = self.shear_modulus
        lamda = k - 2/3*mu
        self.C_tensor = lamda * np.einsum('ij,kl->ijkl', dirac_delta, dirac_delta) 
        self.C_tensor += mu * ( np.einsum('ik,jl->ijkl', dirac_delta, dirac_delta) + np.einsum('il,jk->ijkl', dirac_delta, dirac_delta) )
        
        super().setup_problem()
        
        self.compute_Phi()
        self.compute_alpha()
        self.compute_beta()
        
       
    #Compute strain
    def compute_strain(self):
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)
        
        #i=neighbor, j=node
        self.disp_grad = np.einsum('ijk,ijl,ij->jkl', self.disp_state, self.Phi1, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.strain = (self.disp_grad + np.transpose(self.disp_grad, (0, 2, 1)))/2
        # this is like num xy u-xx u_xy 
        self.disp_grad_grad = np.einsum('ijk,ijlm,ij->jklm', self.disp_state, self.Phi2, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.dev_strain_grad = np.zeros((self.num_nodes, self.nDim,self.nDim+1))
        # self.dev_strain_grad[:,0,0] = 0.5*self.disp_grad_grad[:,0,0,0]- 0.5*self.disp_grad_grad[:,1,1,0]
        # self.dev_strain_grad[:,0,1] = -0.5*self.disp_grad_grad[:,0,0,0]+ 0.5*self.disp_grad_grad[:,1,1,0]
        # self.dev_strain_grad[:,0,2] = self.disp_grad_grad[:,0,0,1]+ self.disp_grad_grad[:,1,0,0]
        # self.dev_strain_grad[:,1,0] = 0.5*self.disp_grad_grad[:,0,0,1]- 0.5*self.disp_grad_grad[:,1,1,1]
        # self.dev_strain_grad[:,1,1] = -0.5*self.disp_grad_grad[:,0,0,1]+ 0.5*self.disp_grad_grad[:,1,1,1]
        # self.dev_strain_grad[:,1,2] = self.disp_grad_grad[:,0,1,1]+ self.disp_grad_grad[:,1,0,1]

        self.dev_strain_grad[:,0,0] = self.disp_grad_grad[:,0,0,0]
        self.dev_strain_grad[:,0,1] = self.disp_grad_grad[:,1,1,0]
        self.dev_strain_grad[:,0,2] = self.disp_grad_grad[:,0,0,1]+ self.disp_grad_grad[:,1,0,0]
        self.dev_strain_grad[:,1,0] = self.disp_grad_grad[:,0,0,1]
        self.dev_strain_grad[:,1,1] = self.disp_grad_grad[:,1,1,1]
        self.dev_strain_grad[:,1,2] = self.disp_grad_grad[:,0,1,1]+ self.disp_grad_grad[:,1,0,1]
        
       # self.strain_grad = (self.disp_grad_grad + np.transpose(self.disp_grad_grad, (0, 2, 1, 3)))/2
        
        if self.N_order>1:
            self.disp_grad_hess = np.einsum('ijk,ijlmp,ij->jklmp', self.disp_state, self.Phi3, self.neighbor_vol) #(num_nodes, nDim, nDim)
            self.strain_hess = (self.disp_grad_hess + np.transpose(self.disp_grad_hess, (0, 2, 1, 3, 4)))/2

    #Compute strain
    def compute_strain_voigt(self):
        
        #Update displacement state
        neighbor_disp = self.disp[self.families] #(num_neighbors, num_nodes, nDim)
        self.disp_state = neighbor_disp - self.disp #(num_neighbors, num_nodes, nDim)
        
        #i=neighbor, j=node
        self.disp_grad = np.einsum('ijk,ijl,ij->jkl', self.disp_state, self.Phi1, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.strain_voigt = np.zeros((self.num_nodes, self.nDim+1))
        self.strain_voigt[:,0] =   self.disp_grad[:,0,0]
        self.strain_voigt[:,1] =   self.disp_grad[:,1,1]
        self.strain_voigt[:,2] =   self.disp_grad[:,1,0] + self.disp_grad[:,0,1]

        # this is like num xy u-xx u_xy 
        self.disp_grad_grad = np.einsum('ijk,ijlm,ij->jklm', self.disp_state, self.Phi2, self.neighbor_vol) #(num_nodes, nDim, nDim)
        self.dev_strain_grad = np.zeros((self.num_nodes, self.nDim,self.nDim+1))
        self.dev_strain_grad[:,0,0] = 0.5*self.disp_grad_grad[:,0,0,0]- 0.5*self.disp_grad_grad[:,1,1,0]
        self.dev_strain_grad[:,0,1] = -0.5*self.disp_grad_grad[:,0,0,0]+ 0.5*self.disp_grad_grad[:,1,1,0]
        self.dev_strain_grad[:,0,2] = self.disp_grad_grad[:,0,0,1]+ self.disp_grad_grad[:,1,0,0]
        self.dev_strain_grad[:,1,0] = 0.5*self.disp_grad_grad[:,0,0,1]- 0.5*self.disp_grad_grad[:,1,1,1]
        self.dev_strain_grad[:,1,1] = -0.5*self.disp_grad_grad[:,0,0,1]+ 0.5*self.disp_grad_grad[:,1,1,1]
        self.dev_strain_grad[:,1,2] = self.disp_grad_grad[:,0,1,1]+ self.disp_grad_grad[:,1,0,1]

        # self.dev_strain_grad[:,0,0] = self.disp_grad_grad[:,0,0,0]
        # self.dev_strain_grad[:,0,1] = self.disp_grad_grad[:,1,1,0]
        # self.dev_strain_grad[:,0,2] = self.disp_grad_grad[:,0,0,1]+ self.disp_grad_grad[:,1,0,0]
        # self.dev_strain_grad[:,1,0] = self.disp_grad_grad[:,0,0,1]
        # self.dev_strain_grad[:,1,1] = self.disp_grad_grad[:,1,1,1]
        # self.dev_strain_grad[:,1,2] = self.disp_grad_grad[:,0,1,1]+ self.disp_grad_grad[:,1,0,1]
        



    #Evaluate stress using the computed strain
    def compute_stress(self):
        
        #Compute the strain
        self.compute_strain()
        
        self.stress = np.einsum('ijkl,pkl->pij', self.C_tensor, self.strain)

    def compute_stress_voigt(self):
        
        #Compute the strain
        self.compute_strain_voigt()

        self.C_MAT_VOIGT = np.zeros((3,3))
        E = self.young_modulus
        nu = self.poisson_ratio
        # plane-strain 
        self.C_MAT_VOIGT[0,0] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[0,1] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,0] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,1] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[2,2] = E/((1+nu))/2

        self.stress_voigt = np.einsum('ij,pj->pi', self.C_MAT_VOIGT, self.strain_voigt)
      
    # #Evaluate derivatoric strain using the computed strain
    # def compute_dev_stress_gradients(self):
    #     self.C_MAT_VOIGT = np.zeros((3,3))

    #     E = self.young_modulus
    #     nu = self.poisson_ratio
        
    #     # plane-strain 

    #     self.C_MAT_VOIGT[0,0] = E/(1+nu)/(1-2*nu)*(1-nu)
    #     self.C_MAT_VOIGT[0,1] = E/(1+nu)/(1-2*nu)*nu
    #     self.C_MAT_VOIGT[1,0] = E/(1+nu)/(1-2*nu)*nu
    #     self.C_MAT_VOIGT[1,1] = E/(1+nu)/(1-2*nu)*(1-nu)
    #     self.C_MAT_VOIGT[2,2] = E/((1+nu))/2



    #     #Compute the strain
    #     trace_temp = (self.strain_grad[:,0,0,:] + self.strain_grad[:,1,1,:])/2
    #     # voigt notation 

    #     self.dev_strain_grad = self.strain_grad
    #     self.dev_strain_grad[:,0,0,:] =  self.dev_strain_grad[:,0,0,:] - trace_temp
    #     self.dev_strain_grad[:,1,1,:] =  self.dev_strain_grad[:,1,1,:] - trace_temp

    def compute_dev_phi2(self):

        #Compute the strain
        trace_temp = (self.Phi2[:,:,0,0] + self.Phi2[:,:,1,1])/2

        self.dev_Phi2 = np.zeros((self.num_neighbors,self.num_nodes,self.nDim,3,self.nDim))
        # 3X2 
        self.dev_Phi2[:,:,0,0,0] =  self.Phi2[:,:,0,0]/2
        self.dev_Phi2[:,:,0,0,1] =  -self.Phi2[:,:,0,1]/2
        self.dev_Phi2[:,:,0,1,0] =  -self.Phi2[:,:,0,0]/2
        self.dev_Phi2[:,:,0,1,1] =  self.Phi2[:,:,0,1]/2
        self.dev_Phi2[:,:,0,2,0] =  self.Phi2[:,:,0,1]
        self.dev_Phi2[:,:,0,2,1] =  self.Phi2[:,:,0,0]

        self.dev_Phi2[:,:,1,0,0] =  self.Phi2[:,:,0,1]/2
        self.dev_Phi2[:,:,1,0,1] =  -self.Phi2[:,:,1,1]/2
        self.dev_Phi2[:,:,1,1,0] =  -self.Phi2[:,:,0,1]/2
        self.dev_Phi2[:,:,1,1,1] =  self.Phi2[:,:,1,1]/2
        self.dev_Phi2[:,:,1,2,0] =  self.Phi2[:,:,1,1]
        self.dev_Phi2[:,:,1,2,1] =  self.Phi2[:,:,0,1]


        # self.dev_Phi2[:,:,0,0,0] =  self.Phi2[:,:,0,0]
        # self.dev_Phi2[:,:,0,0,1] =  0
        # self.dev_Phi2[:,:,0,1,0] =  0
        # self.dev_Phi2[:,:,0,1,1] =  self.Phi2[:,:,0,1]
        # self.dev_Phi2[:,:,0,2,0] =  self.Phi2[:,:,0,1]
        # self.dev_Phi2[:,:,0,2,1] =  self.Phi2[:,:,0,0]

        # self.dev_Phi2[:,:,1,0,0] =  self.Phi2[:,:,0,1]
        # self.dev_Phi2[:,:,1,0,1] =  0
        # self.dev_Phi2[:,:,1,1,0] =  0
        # self.dev_Phi2[:,:,1,1,1] =  self.Phi2[:,:,1,1]
        # self.dev_Phi2[:,:,1,2,0] =  self.Phi2[:,:,1,1]
        # self.dev_Phi2[:,:,1,2,1] =  self.Phi2[:,:,0,1]


         
    #Comptue force density
    def compute_force(self):
        
        # #Compute the stress
        # self.compute_stress()
        
        # stress = self.stress
        # ref_pos_state = self.ref_pos_state
        # alpha = self.alpha_state
        # families = self.families
        # neighbor_vol = self.neighbor_vol
        
        # Phi1 = self.Phi1

        # self.force_state = np.einsum('pij,qpj->qpi', stress, Phi1) 


        self.compute_stress_voigt()
        
        stress = self.stress_voigt
        ref_pos_state = self.ref_pos_state
        alpha = self.alpha_state
        families = self.families
        neighbor_vol = self.neighbor_vol
        
        #Phi1 = self.Phi1
        Phi1 = np.zeros((self.num_neighbors,self.num_nodes, self.nDim+1,self.nDim))
        Phi1[:,:,0,0] = self.Phi1[:,:,0]
        Phi1[:,:,1,1] = self.Phi1[:,:,1]
        Phi1[:,:,2,0] = self.Phi1[:,:,1]
        Phi1[:,:,2,1] = self.Phi1[:,:,0]
        self.force_state = np.einsum('ijkl,jk->ijl', Phi1, stress) 



        self.compute_dev_phi2()
        ### first order corrections

        self.C_MAT_VOIGT = np.zeros((3,3))

        E = self.young_modulus
        nu = self.poisson_ratio
        
        # plane-strain 

        self.C_MAT_VOIGT[0,0] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[0,1] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,0] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,1] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[2,2] = E/((1+nu))/2

        Phi2 = self.dev_Phi2
        betaX = self.betaX
        betaXX = self.betaXX
        stress_grad = np.einsum('ij,pkj->pki', self.C_MAT_VOIGT, self.dev_strain_grad)
#         DstressPhi1 = np.einsum('pijk,qpj->qpik', stress_grad, Phi1)
#         stressPhi2 = np.einsum('pij,qpjk->qpik', stress, Phi2)
#         self.force_state += np.einsum('pk,qpik->qpi', betaX, DstressPhi1 + stressPhi2)
        # stress_grad = np.einsum('ijkl,pklm->pijm', self.C_tensor, self.strain_grad)
        # DstressPhi2 = np.einsum('pijk,qpjl->qpikl', stress_grad, Phi2)
        # self.force_state += np.einsum('pkl,qpikl->qpi', betaXX, DstressPhi2)
        DstressPhi2 = np.einsum('ijklm,jpl->ijkpm', Phi2, stress_grad)
        self.force_state += np.einsum('pkl,qpklm->qpm', betaXX, DstressPhi2)
        
        ### second order corrections
        if self.N_order>1:
            Phi3 = self.Phi3
            betaXXX = self.betaXXX
            betaXXXX = self.betaXXXX
            stress_hess = np.einsum('ijkl,pklmn->pijmn', self.C_tensor, self.strain_hess)
            
            DDstressPhi1 = np.einsum('pijkl,qpj->qpikl', stress_hess, Phi1)
            stressPhi3 = np.einsum('pij,qpjkl->qpikl', stress, Phi3)
            self.force_state += 0.5 * np.einsum('pkl,qpikl->qpi', betaXX, DDstressPhi1 + stressPhi3)
            #DDstressPhi2 = np.einsum('pijlm,qpjk->qpilmk', stress_hess, Phi2)
            #DstressPhi3 = np.einsum('pijm,qpjkl->qpilmk', stress_grad, Phi3)
            #self.force_state += 0.5 * np.einsum('pklm,qpilmk->qpi', betaXXX, DDstressPhi2 + DstressPhi3)
            DDstressPhi3 = np.einsum('pijmn,qpjkl->qpimnkl', stress_hess, Phi3)
            self.force_state += 0.25*np.einsum('pklmn,qpimnkl->qpi', betaXXXX, DDstressPhi3)

        # force1 = np.einsum('ijk,ij->jk', self.force_state, self.neighbor_vol)
        # # force1 = np.einsum('ij,i->ij', force1, self.vol)
        # force = np.zeros((self.num_nodes, self.nDim))
        # for p in range(self.num_nodes):
        #     force[p] = force[p] + force1[p]
        #     for ind, q in enumerate(families[:,p]):
        #         # force[q] = force[q] - (self.force_state[ind,p] * self.neighbor_vol[ind,p]*self.vol[p] )
        #         force[q] -= self.force_state[ind,p] * self.vol[p]
        # np.savetxt('forcecheck/force_dev.txt', force)
        force = np.einsum('ijk,ij->jk', self.force_state, self.neighbor_vol)
        
        for p in range(self.num_nodes):
            for ind, q in enumerate(families[:,p]):
                force[q] -= self.force_state[ind,p] * self.vol[p]
            
        return force
    
    def compute_force_voigt(self):
        
        #Compute the stress
        self.compute_stress_voigt()
        
        stress = self.stress_voigt
        ref_pos_state = self.ref_pos_state
        alpha = self.alpha_state
        families = self.families
        neighbor_vol = self.neighbor_vol
        
        #Phi1 = self.Phi1
        Phi1 = np.zeros((self.num_neighbors,self.num_nodes, self.nDim+1,self.nDim))
        Phi1[:,:,0,0] = self.Phi1[:,:,0]
        Phi1[:,:,1,1] = self.Phi1[:,:,1]
        Phi1[:,:,2,0] = self.Phi1[:,:,1]
        Phi1[:,:,2,1] = self.Phi1[:,:,0]
        self.force_state = np.einsum('ijkl,jk->ijl', Phi1, stress) 

        self.compute_dev_phi2()
        ### first order corrections

        self.C_MAT_VOIGT = np.zeros((3,3))

        E = self.young_modulus
        nu = self.poisson_ratio
        
        # plane-strain 

        self.C_MAT_VOIGT[0,0] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[0,1] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,0] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,1] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[2,2] = E/((1+nu))/2

        Phi2 = self.dev_Phi2
        betaX = self.betaX
        betaXX = self.betaXX
        stress_grad = np.einsum('ij,pkj->pki', self.C_MAT_VOIGT, self.dev_strain_grad)
#         DstressPhi1 = np.einsum('pijk,qpj->qpik', stress_grad, Phi1)
#         stressPhi2 = np.einsum('pij,qpjk->qpik', stress, Phi2)
#         self.force_state += np.einsum('pk,qpik->qpi', betaX, DstressPhi1 + stressPhi2)
        # stress_grad = np.einsum('ijkl,pklm->pijm', self.C_tensor, self.strain_grad)
        # DstressPhi2 = np.einsum('pijk,qpjl->qpikl', stress_grad, Phi2)
        # self.force_state += np.einsum('pkl,qpikl->qpi', betaXX, DstressPhi2)
        DstressPhi2 = np.einsum('ijklm,jpl->ijkpm', Phi2, stress_grad)
        self.force_state += np.einsum('pkl,qpklm->qpm', betaXX, DstressPhi2)
        

        force = np.einsum('ijk,ij->jk', self.force_state, self.neighbor_vol)
        
        for p in range(self.num_nodes):
            for ind, q in enumerate(families[:,p]):
                force[q] -= self.force_state[ind,p] * self.vol[p]

        np.savetxt('forcecheck/force_dev.txt', force)
        return force
    
    #Compute the jacobian column corresponding to a node and coordinate (x/y/z)
    def compute_jacobian_col(self, node):
                
        nDim = self.nDim
        num_neighbors = self.num_neighbors
        num_nodes = self.num_nodes
        vol = self.vol
        C_tensor = self.C_tensor
        neighbor_vol = self.neighbor_vol
        
        families = self.families
        this_family = np.unique(families[:,families[:,node]])
        
        #Phi1 = self.Phi1
        #Phi1 = self.Phi1
        Phi1 = np.zeros((self.num_neighbors,self.num_nodes, self.nDim+1,self.nDim))
        Phi1[:,:,0,0] = self.Phi1[:,:,0]
        Phi1[:,:,1,1] = self.Phi1[:,:,1]
        Phi1[:,:,2,0] = self.Phi1[:,:,1]
        Phi1[:,:,2,1] = self.Phi1[:,:,0]
        ### first order corrections
        E = self.young_modulus
        nu = self.poisson_ratio
        
        # plane-strain 
        self.C_MAT_VOIGT = np.zeros((3,3))
        self.C_MAT_VOIGT[0,0] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[0,1] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,0] = E/(1+nu)/(1-2*nu)*nu
        self.C_MAT_VOIGT[1,1] = E/(1+nu)/(1-2*nu)*(1-nu)
        self.C_MAT_VOIGT[2,2] = E/((1+nu))/2

        Phi2 = self.dev_Phi2
        betaX = self.betaX
        betaXX = self.betaXX
        
        ### second order corrections
        if self.N_order>1:
            Phi3 = self.Phi3
            betaXXX = self.betaXXX
            betaXXXX = self.betaXXXX
        
        del_force = np.zeros((num_nodes, nDim, nDim))
        
        families = self.families
        this_family = np.unique(families[:,families[:,node]])
        # r is the quadrature point
        for idr, r in enumerate(this_family):
            this_neighbor_family = families[:,r]
            unique_neighbors = np.unique(this_neighbor_family).size
            this_families_of_families = this_neighbor_family[:unique_neighbors]
            for idp, p in enumerate(this_families_of_families):
                if p == node:
                    temp = np.zeros((nDim, nDim))
                    temp1 = np.zeros((self.num_neighbors,nDim, nDim))
                    for idq, q in enumerate(this_families_of_families):
                        # this is like a column q times B_j
                        del_f = np.einsum('ij,jk,il->lk', self.C_MAT_VOIGT, Phi1[idp,r], Phi1[idq,r]) * vol[p]
                        if r == node:
                            del_f -= np.einsum('ij,qjl,q,ik->kl', self.C_MAT_VOIGT, Phi1[:,r], neighbor_vol[:,r], Phi1[idq,r])
                           
                        # first order corrections
                        del_f += np.einsum('ip,jl,ijk,plm->km', betaXX[r], self.C_MAT_VOIGT, Phi2[idp,r], Phi2[idq,r]) * vol[p]
                        if r == node:
                            del_f -= np.einsum('ip,lj,qijk,q,plm->km', betaXX[r], self.C_MAT_VOIGT, Phi2[:,r], neighbor_vol[:,r], Phi2[idq,r])
                        
                        # ### first order corrections
                        # del_f += np.einsum('lm,ikjt,tl,km->ij', betaXX[r], C_tensor, Phi2[idp,r], Phi2[idq,r]) * vol[p]
                        # if r == node:
                        #     del_f -= np.einsum('lm,ikjt,qtl,q,km->ij', betaXX[r], C_tensor, Phi2[:,r], neighbor_vol[:,r], Phi2[idq,r])
                        
                        # del_force[r] += del_f * vol[q] * vol[r]
                        # del_force[q] -= del_f * vol[q] * vol[r]
                        del_force[r] += del_f * vol[q]
                        del_force[q] -= del_f * vol[q]

            
        #del_force = -del_force
        return del_force


#Contour plot an eigenmode
import matplotlib.font_manager as font_manager
from mpl_toolkits.mplot3d import Axes3D
def plot_disp_from_data(base_name, nn, k, figname, scale=1, figsize=(9,9), markersize=3):

    disp = np.loadtxt(base_name+'/disp.txt')
    ue = np.loadtxt(base_name+'/exact.txt')
    nodes = np.loadtxt(base_name+'/nodes.txt') 
    titles = ["$u_x$","$u_y$"]
    idxx = [0,1]
    for idx in idxx:

        fig, ax = plt.subplots(figsize=figsize)
        data = disp[:,idx]
        levels = np.linspace(np.minimum(0, data.min()), np.maximum(0, data.max()), 10)
        cntr = ax.tricontourf(nodes[:,0], nodes[:,1], data, levels=levels, cmap="jet")
        ax.set_title(titles[idx], fontsize=30)
        ax.set_aspect('equal', 'box')
        ax.set_xlabel('x', fontsize=30);
        ax.set_ylabel('y', fontsize=30);
        plt.axis('off')
        plt.rcParams["font.serif"] = "Times New Roman"
        # im = ax.imshow()
        cb=plt.colorbar(cntr,fraction=0.046, pad=0.04)
        for t in cb.ax.get_yticklabels():
            t.set_fontsize(30)
            #t.FormatScalarFormatter()
        plt.savefig(base_name+'/plotu_'+str(idx+1)+'.png', format='png', dpi=200, bbox_inches='tight')

    fig, ax = plt.subplots(figsize=(9,9),subplot_kw={"projection": "3d"})
    surf = ax.plot_trisurf(nodes[:,0], nodes[:,1], (disp[:,0]),  cmap="jet", linewidth=0, antialiased=False)
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    # ax.xaxis._axinfo["grid"]['color'] =  (1,1,1,0)
    # ax.yaxis._axinfo["grid"]['color'] =  (1,1,1,0)
    # ax.zaxis._axinfo["grid"]['color'] =  (1,1,1,0)
    # ax.axes.set_xlim3d(left=-1, right=1) 
    # ax.axes.set_ylim3d(bottom=-1, top=1) 
    ax.set_xlabel('x', fontsize=20, labelpad=15)
    ax.set_ylabel('y', fontsize=20, labelpad=15)
    ax.set_zlabel('u', fontsize=20, labelpad=15)
    # ax.set_xlabel('xxxxxxxxx', labelpad=10)
    ax.tick_params(axis='both', which='major', labelsize=15)

    ax.tick_params(axis='both', which='minor', labelsize=15)
    ax.dist = 13

    # locs, labels = ax.zticks()
    # ax.xaxis._axinfo['label']['space_factor'] = 2.8
    # ax.yaxis._axinfo['label']['space_factor'] = 2.8
    # ax.set_zticks([]) 
    ax.view_init(23, -128)

    plt.rcParams["font.serif"] = "Times New Roman"
    for t in cb.ax.get_yticklabels():
        t.set_fontsize(30)
    plt.savefig(base_name+'/surfu_'+str(idx+1)+'.png', format='png', dpi=200, bbox_inches='tight')
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(nodes[:,0], nodes[:,1], 'ok', markersize=5)
    # for idx in nodes[:,0]:
    #     if (idx - 1)
    plt.axis('off')


def __getattr__(name):
    """Load optional solver implementations without a circular import."""
    if name in ('NSRKPMDEV', 'NSRKPMDEV_PPS', 'NIRKPM', 'NSRKPM',
                'NSRKPMstab'):
        from pathlib import Path
        solver_dir = str(Path(__file__).resolve().parent.parent/"sin-cos")
        if solver_dir not in sys.path:
            sys.path.insert(0, solver_dir)
        if name == 'NSRKPMDEV':
            from nsrkpmdev import NSRKPMDEV
            return NSRKPMDEV
        if name == 'NSRKPMDEV_PPS':
            from nsrkpmdev_pps import NSRKPMDEV_PPS
            return NSRKPMDEV_PPS
        if name == 'NIRKPM':
            from nirkpm import NIRKPM
            return NIRKPM
        if name == 'NSRKPMstab':
            from nsrkpmstab import NSRKPMstab
            return NSRKPMstab
        from nsrkpm import NSRKPM
        return NSRKPM
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
