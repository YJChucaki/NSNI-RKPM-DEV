"""Historical two-dimensional peridynamic solver implementations.

The shared grid, neighbour, boundary-condition and solver infrastructure is
provided by :class:`approximation.legacy_2d.QSsolver2D`.  Keeping that common
infrastructure outside this package lets PD and RKPM evolve independently.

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
import importlib.util
from pathlib import Path
import scipy.spatial
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import gmres
from scipy.sparse.linalg import inv

from assemble.elasticity import (
    assemble_rkpm_elasticity,
    strain_displacement_matrices,
)
from scipy.sparse.linalg import spsolve
#from scipy.sparse.linalg import eigs
from scipy.linalg import eig
from scipy.spatial import Voronoi
from itertools import combinations_with_replacement 
import os # for creating directories
import sys # for writing output to std
import time
import warnings

from approximation.legacy_2d import QSsolver2D


#A 2-D quasi-static solver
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


#Galerkin weak-form correspondence PD

class CPDGL(PD):
    """Galerkin-based correspondence peridynamics (CPD-GL).

    The nonlocal gradient is inherited from :class:`PD`, including the
    particle-volume weights in both the shape tensor and gradient shape:

    ``K_K = sum_I phi_KI Q_KI Q_KI^T V_I``

    ``Psi_KI^grad = Qhat^T K_K^-1 Q_KI phi_KI V_I``.

    Unlike strong-form ``PD``, CPD-GL does not assemble an antisymmetric force
    state.  It constructs the small-strain matrix ``B_K`` and uses the
    Galerkin weak form

    ``stiffness = sum_K B_K^T C B_K V_K``.

    Consequently ``internal_force = stiffness @ displacement`` and the
    stiffness is symmetric for a symmetric elastic material tensor.  Body
    force density is converted to a lumped nodal force ``b_K V_K`` because
    the supplied formulation does not define scalar displacement shape
    functions for a consistent body-force integral.
    """

    def setup_problem(self):
        """Build particles, nonlocal gradients and the Galerkin system."""
        identity = np.eye(self.nDim)
        bulk = self.bulk_modulus
        shear = self.shear_modulus
        lamda = bulk-2.0*shear/3.0
        self.C_tensor = (
            lamda*np.einsum('ij,kl->ijkl', identity, identity)
            + shear*(
                np.einsum('ik,jl->ijkl', identity, identity)
                + np.einsum('il,jk->ijkl', identity, identity)))
        self.C_MAT_VOIGT = np.array([
            [lamda+2.0*shear, lamda, 0.0],
            [lamda, lamda+2.0*shear, 0.0],
            [0.0, 0.0, shear]])

        self.create_grid()
        self.initialize_nodal_data()
        self.calculate_volumes_by_voronoi()
        self.set_bc()
        self.find_neighbors()
        self.initialize_bond_data()
        self.evaluate_influence_state()
        self.set_exact_sol_and_body_forces()

        # PD.Phi omits V_I because strong-form PD applies it in its outer
        # quadrature.  CPD-GL stores the complete Galerkin gradient shape.
        self.compute_Phi()
        self.Psi_gradient = np.einsum(
            'ijk,ij->ijk', self.Phi, self.neighbor_vol)
        self.assemble_galerkin_system()

    @staticmethod
    def _strain_displacement_matrix(gradient):
        """Return the engineering-strain B matrix for gradient rows."""
        matrix, _ = strain_displacement_matrices(gradient, dimension=2)
        return matrix

    def assemble_galerkin_system(self):
        """Assemble ``sum_K B_K.T C B_K V_K`` and lumped body load."""
        self.galerkin_supports = []
        self.galerkin_gradients = []
        self.galerkin_B = []
        galerkin_shapes = []
        zero_hessians = []

        for center in range(self.num_nodes):
            valid = self.familiesdx[:, center] >= 0
            neighbors = self.families[valid, center]
            neighbor_gradient = self.Psi_gradient[valid, center]
            center_gradient = -np.sum(neighbor_gradient, axis=0)
            support = np.concatenate((np.array([center]), neighbors))
            gradient = np.vstack((center_gradient, neighbor_gradient))
            B = self._strain_displacement_matrix(gradient)
            self.galerkin_supports.append(support)
            self.galerkin_gradients.append(gradient)
            self.galerkin_B.append(B)
            lumped_shape = np.zeros(support.size)
            lumped_shape[0] = 1.0
            galerkin_shapes.append(lumped_shape)
            zero_hessians.append(np.zeros((support.size, self.nDim, self.nDim)))

        result = assemble_rkpm_elasticity(
            num_nodes=self.num_nodes,
            dimension=self.nDim,
            supports=self.galerkin_supports,
            shapes=galerkin_shapes,
            gradients=self.galerkin_gradients,
            hessians=zero_hessians,
            integration_indices=np.arange(self.num_nodes),
            integration_volume=self.vol,
            material_matrix=self.C_MAT_VOIGT,
            body_force=self.body_force,
        )
        self.stiffness = result.stiffness
        self.external_force = result.external_force
        self.jacobian = self.stiffness

    def compute_deformation_gradient_at_node_level(self):
        """Evaluate the CPD-GL gradient using the stored full ``Psi^grad``."""
        neighbor_disp = self.disp[self.families]
        self.disp_state = neighbor_disp-self.disp
        self.disp_grad = np.einsum(
            'ijk,ijl->jkl', self.disp_state, self.Psi_gradient)
        identity = np.tile(np.eye(self.nDim), (self.num_nodes, 1, 1))
        self.def_grad = identity+self.disp_grad

    def compute_internal_force(self, displacement=None):
        """Return the Galerkin nodal internal force ``K d``."""
        if displacement is None:
            vector = self.disp.ravel()
        else:
            vector = np.asarray(displacement, dtype=float).reshape(-1)
            if vector.shape != (self.num_nodes*self.nDim,):
                raise ValueError('displacement has an invalid CPD-GL size.')
        return np.asarray(self.stiffness @ vector).reshape(
            self.num_nodes, self.nDim)

    def compute_force(self):
        """Compatibility alias returning nodal force, not force density."""
        return self.compute_internal_force()

    def _physical_node_mask(self):
        """Select nodes in the physical body, excluding the ghost collar."""
        tolerance = 0.1*min(self.dx, self.dy)
        return (
            (self.ref_pos[:, 0] >= -self.LxN-tolerance)
            & (self.ref_pos[:, 0] <= self.LxP+tolerance)
            & (self.ref_pos[:, 1] >= -self.LyN-tolerance)
            & (self.ref_pos[:, 1] <= self.LyP+tolerance))

    def eval_L2_error_disp(self):
        """Return the volume-weighted relative displacement L2 error."""
        physical = self._physical_node_mask()
        volume = self.vol[physical]
        exact = self.disp_ex[physical]
        error = exact-self.disp[physical]
        error_norm = np.sqrt(np.sum(
            np.einsum('ij,ij->i', error, error)*volume))
        exact_norm = np.sqrt(np.sum(
            np.einsum('ij,ij->i', exact, exact)*volume))
        if not np.isfinite(exact_norm) or exact_norm <= 0.0:
            raise ValueError('The exact displacement L2 norm must be positive.')
        self.L2_err_disp_absolute = error_norm
        self.L2_exact_disp = exact_norm
        self.L2_err_disp = error_norm/exact_norm
        self.write('CPD-GL relative L2-error in disp = %e\n' % self.L2_err_disp)
        return self.L2_err_disp

    def eval_H1_error_disp(self):
        """Return the volume-weighted relative gradient H1 seminorm error."""
        if not hasattr(self, 'disp_gradient_ex'):
            raise ValueError(
                'Exact displacement gradients are unavailable for this problem.')
        self.compute_deformation_gradient_at_node_level()
        physical = self._physical_node_mask()
        volume = self.vol[physical]
        exact_gradient = self.disp_gradient_ex[physical]
        gradient_error = exact_gradient-self.disp_grad[physical]
        error_norm = np.sqrt(np.sum(
            np.einsum('ijk,ijk->i', gradient_error, gradient_error)*volume))
        exact_norm = np.sqrt(np.sum(
            np.einsum(
                'ijk,ijk->i', exact_gradient, exact_gradient)*volume))
        if not np.isfinite(exact_norm) or exact_norm <= 0.0:
            raise ValueError(
                'The exact displacement H1 seminorm must be positive.')
        self.H1_err_disp_absolute = error_norm
        self.H1_exact_disp = exact_norm
        self.H1_err_disp = error_norm/exact_norm
        self.write(
            'CPD-GL relative H1-seminorm error in disp = %e\n'
            % self.H1_err_disp)
        return self.H1_err_disp

    def solve(self):
        """Solve the symmetric linear CPD-GL equilibrium equations."""
        fixed = self.nondof_ind
        free = self.dof_ind
        displacement = np.zeros(self.num_nodes*self.nDim)
        exact = self.disp_ex.ravel()
        displacement[fixed] = exact[fixed]

        if free.size:
            reduced_stiffness = self.stiffness[free][:, free]
            right_hand_side = (
                self.external_force[free]
                - self.stiffness[free][:, fixed] @ displacement[fixed])
            displacement[free] = spsolve(
                reduced_stiffness, right_hand_side)

        self.disp = displacement.reshape(self.num_nodes, self.nDim)
        self.compute_first_Piola_stress_at_node_level()
        self.internal_force = np.asarray(
            self.stiffness @ displacement).reshape(self.num_nodes, self.nDim)
        # Supplied CPD-GL convention: R = f_ext-f_int.
        residual = self.external_force-self.internal_force.ravel()
        self.residual = residual
        self.residual_norm = np.linalg.norm(residual[free])
        print('CPD-GL free equilibrium residual: %e' % self.residual_norm)


# A Python identifier cannot contain the hyphen in CPD-GL.
CPD_GL = CPDGL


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


def plot_disp_from_data(base_name, nn, k, figname, scale=1, figsize=(9,9), markersize=3):
    """Compatibility wrapper for the benchmark-owned plotter."""
    warnings.warn(
        "approximation.PD.plot_disp_from_data is deprecated; use "
        "benchmark.legacy_2d_plotting.plot_disp_from_data",
        DeprecationWarning,
        stacklevel=2,
    )
    try:
        from benchmark.legacy_2d_plotting import plot_disp_from_data as plotter
    except ImportError:
        path = Path(__file__).resolve().parents[3] / "benchmark" / "legacy_2d_plotting.py"
        if not path.is_file():
            raise ImportError("legacy PD plotting benchmark module is unavailable")
        spec = importlib.util.spec_from_file_location("_legacy_2d_plotting", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plotter = module.plot_disp_from_data
    return plotter(base_name, nn=nn, k=k, figname=figname,
                   scale=scale, figsize=figsize, markersize=markersize)
