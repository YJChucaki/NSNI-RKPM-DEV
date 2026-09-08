import numpy as np
import numpy.ma as ma
import scipy.spatial
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import gmres
import matplotlib.pyplot as plt
import matplotlib
from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.path as path
from itertools import combinations_with_replacement 
import os # for creating directories
import sys # for writing output to std
import time
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import gmres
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
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from approximation import meshfree as ns

#A 2-D quasi-static solver

#INPUTS

# all the runs that we need
N_order_list = [1]
num_refinement_list = np.array([0, 1, 2])
solver_list = np.array([ 'NSCPDDEV'])

mesh_info_list = np.array(['nonuniform'])

# Weican: create two folders, run these problems for the below parameter, once set to True and once to False
with_ghost_layer = True 
with_ghost_layer = False 


# no need to change the rest
dx_base = 0.2
dy_base = dx_base
dx_list = dx_base / 2**num_refinement_list 

#fixed parameters
exact_problem_info = ('sin-exp', np.array([0.2, -0.15, -0.15, 0.1])) #manufactured problem parameters
LxN = 1.0 #square length along negative x
LxP = 1.0 #square length along positive x
LyN = 1.0 #square length along negative y
LyP = 1.0 #square length along positive y
E = 1e5 #young's modulus
nu = 0.3 #poisson's ratio
influence_function='B-spline'
max_possible_neighbors = 400

write = sys.stdout.write

for mesh_info in mesh_info_list:

    print(mesh_info+' mesh\n')
    
    if mesh_info == 'uniform':
        grid_perturbation_scale = 0
    else:
        grid_perturbation_scale = 0.15

    for N_order in N_order_list:

        write('N_order = %d\n\n' %N_order)
        
        if N_order == 1:
            order = 'linear'
        elif N_order == 2:
            order = 'quadratic'

        for idx, dx in enumerate(dx_list):

            
            
            for solver in solver_list:

                number_of_refinements = num_refinement_list[idx]
                dy = dx

                if N_order==1:
                    Horizon = 1.5*dx;
                elif N_order==2:
                    Horizon = 2.5*dx;
                else:
                    print("Oops! Order of accuracy is currently limited to 2. Try again within the limit.")
                    exit()

                #Boundary nodes for boundary conditions

                if with_ghost_layer:
                    num_fictitious_layers_in_x_negative = N_order+1
                    num_fictitious_layers_in_x_positive = N_order+1
                    num_fictitious_layers_in_y_negative = N_order+1
                    num_fictitious_layers_in_y_positive = N_order+1
                else:
                    num_fictitious_layers_in_x_negative = 0  
                    num_fictitious_layers_in_x_positive = 0 
                    num_fictitious_layers_in_y_negative = 0
                    num_fictitious_layers_in_y_positive = 0

                BC_xN_POLYGON = [(-LxN-num_fictitious_layers_in_x_negative*dx,-LyN),
                                 (-LxN,-LyN), 
                                 (-LxN,LyP), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,LyP), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,-LyN)]
                BC_yN_POLYGON = [(-LxN,-LyN-num_fictitious_layers_in_y_negative*dy),
                                 (LxP+num_fictitious_layers_in_x_positive*dx,-LyN-num_fictitious_layers_in_y_negative*dy), 
                                 (LxP+num_fictitious_layers_in_x_positive*dx,-LyN), 
                                 (-LxN,-LyN), 
                                 (-LxN,-LyN-num_fictitious_layers_in_y_negative*dy)]
                BC_xP_POLYGON = [(LxP,-LyN),
                                 (LxP+num_fictitious_layers_in_x_positive*dx,-LyN), 
                                 (LxP+num_fictitious_layers_in_x_positive*dx,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (LxP,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (LxP,-LyN)]
                BC_yP_POLYGON = [(-LxN-num_fictitious_layers_in_x_negative*dx,LyP),
                                 (LxP,LyP), 
                                 (LxP,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,LyP)]
                BC_xNyN_POLYGON = [(-LxN-num_fictitious_layers_in_x_negative*dx,-LyN-num_fictitious_layers_in_y_negative*dy),
                                 (-LxN,-LyN-num_fictitious_layers_in_y_negative*dy), 
                                 (-LxN,-LyN), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,-LyN), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,-LyN-num_fictitious_layers_in_y_negative*dy)]
                BC_xPyN_POLYGON = [(LxP,-LyN-num_fictitious_layers_in_y_negative*dy),
                                 (LxP+num_fictitious_layers_in_x_positive*dx,-LyN-num_fictitious_layers_in_y_negative*dy), 
                                 (LxN+num_fictitious_layers_in_x_positive*dx,-LyN), 
                                 (LxP,-LyN), 
                                 (LxP,-LyN-num_fictitious_layers_in_y_negative*dy)]
                BC_xNyP_POLYGON = [(-LxN-num_fictitious_layers_in_x_negative*dx,LyP),
                                 (-LxN,LyP), 
                                 (-LxN,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (-LxN-num_fictitious_layers_in_x_negative*dx,LyP)]
                BC_xPyP_POLYGON = [(LxP,LyP),
                                 (LxP+num_fictitious_layers_in_x_positive*dx,LyP), 
                                 (LxP+num_fictitious_layers_in_x_positive*dx,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (LxP,LyP+num_fictitious_layers_in_y_positive*dy), 
                                 (LxP,LyP)]

                #What coordinates are we prescribing the bc conditions
                BC_xN_coords = np.array([0,1])
                BC_yN_coords = np.array([0,1])
                BC_xP_coords = np.array([0,1])
                BC_yP_coords = np.array([0,1])
                BC_xNyN_coords = np.array([0,1])
                BC_xPyN_coords = np.array([0,1])
                BC_xNyP_coords = np.array([0,1])
                BC_xPyP_coords = np.array([0,1])

                list_of_vertices_for_bc = np.array([BC_xN_POLYGON, BC_yN_POLYGON, BC_xP_POLYGON, BC_yP_POLYGON,
                                                   BC_xNyN_POLYGON, BC_xPyN_POLYGON, BC_xNyP_POLYGON, BC_xPyP_POLYGON])
                list_of_coordinates_for_bc = np.array([BC_xN_coords, BC_yN_coords, BC_xP_coords, BC_yP_coords,
                                                       BC_xNyN_coords, BC_xPyN_coords, BC_xNyP_coords, BC_xPyP_coords])

                t0 = time.time()

                if solver == 'NSCPDDEV':
                    problem = ns.NSCPDDEV(square_length_x_negative=LxN, square_length_x_positive=LxP, 
                                    square_length_y_negative=LyN, square_length_y_positive=LyP, 
                                    base_grid_spacing_x=dx_base, base_grid_spacing_y=dy_base, 
                                    Num_refinement=number_of_refinements, horizon=Horizon,
                                    Num_fictitious_layers_in_x_negative=num_fictitious_layers_in_x_negative, 
                                    Num_fictitious_layers_in_x_positive=num_fictitious_layers_in_x_positive,
                                    Num_fictitious_layers_in_y_negative=num_fictitious_layers_in_y_negative, 
                                    Num_fictitious_layers_in_y_positive=num_fictitious_layers_in_y_positive,
                                    Grid_perturbation_scale=grid_perturbation_scale, Young_modulus=E, Poisson_ratio=nu, 
                                    Exact_problem_info=exact_problem_info, Influence_function=influence_function,
                                    Max_possible_neighbors=max_possible_neighbors,
                                    List_of_vertices_for_bc=list_of_vertices_for_bc, 
                                    List_of_coordinates_for_bc=list_of_coordinates_for_bc,
                                    Convergence_criterion=1e-3, Max_solver_iterations=100,
                                    order_of_accuracy=N_order, Steps_btw_jacobian_eval=20, Use_linearized_model=True)


                problem.setup_problem()
        
temp = np.zeros((problem.num_nodes, problem.nDim),dtype=np.double)
tempx  = np.zeros((problem.num_nodes, problem.nDim),dtype=np.double)
temp[:,0] = np.einsum('ij,ij,ij->j',problem.Phi1[:,:,0],problem.ref_pos_state[:,:,0],problem.neighbor_vol)  
temp[:,1] = np.einsum('ij,ij,ij->j',problem.Phi1[:,:,1],problem.ref_pos_state[:,:,1],problem.neighbor_vol)  
tempx[:,0] = np.einsum('ij,ij,ij->j',problem.Phi2[:,:,1,0],problem.ref_pos_state[:,:,0],problem.neighbor_vol)  
tempx[:,1] = np.einsum('ij,ij,ij->j',problem.Phi2[:,:,1,0],problem.ref_pos_state[:,:,1],problem.neighbor_vol) 
#solver.plot_eigenvalues()
t1 = time.time()
print('Run time =', int(t1-t0))
print(' ')
