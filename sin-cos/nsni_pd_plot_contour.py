import numpy as np
import numpy.ma as ma
import scipy.spatial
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
import nsni_pd_libs as ns


nn = 21
k = 4
#N_order, Horizon_ratio = 1, 1.5
N_order, Horizon_ratio = 1, 2.0
nu = 0.3 

model = 'PD' 
discretization = '-nonuniform'
order = 'linear'
with_ghost_layer= True
dir_folder = 'nonuniform-sup2.0/'
base_name = dir_folder+ model+discretization+'-mesh_'+str(3)+'-'+order+'_ghost_'+str(with_ghost_layer)
figurename = 0  



plt.figure(0)

ns.plot_disp_from_data(base_name=base_name, nn=nn, k=k, figname='CPD_quadratic', markersize=4, figsize=(10,10))

# model = 'NSCPDDEV' 

# base_name = model+discretization+'-mesh_'+str(1)+'-'+order +'_ghost_'+str(with_ghost_layer)


# ns.plot_disp_from_data(base_name=base_name, nn=nn, k=k, figname='NSCPD_quadratic', markersize=4, figsize=(10,10))

# # model = 'NSCPDDEV'

# base_name = model+discretization+'-mesh_'+str(2)+'-'+order +'_ghost_'+str(with_ghost_layer)



# ns.plot_disp_from_data(base_name=base_name, nn=nn, k=k, figname='BACPD_quadratic', markersize=4, figsize=(10,10))

plt.show()
