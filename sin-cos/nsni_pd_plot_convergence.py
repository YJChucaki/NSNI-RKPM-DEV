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
import math

# all the runs that we need
N_order_list = [1]
num_refinement_list = np.array([0, 1, 2, 3])
# solver_list = np.array(['PD','NSCPD', 'NSCPDDEV', 'BAPD'])
mesh_info_list = np.array(['uniform','nonuniform'])
methods = [ 'PD','NSCPD', 'NSCPDDEV','BAPD']
labels = [ 'CPD', 'NSCPD', 'NSCPD-DEV','BAPD']
# methods = [ 'NSRKPMDEV']
# labels = [ 'NSRKPM-DEV']
meshs = ['0','1','2', '3']
# solver_list = np.array(['NSCPDDEV'])
# labels = [ 'NSCPD']
# methods = ['NSCPD']
homedir = 'uniform-sup2.0/'
# homedir = ''
discretization = '-uniform'
order = 'linear'
#base_nametemp = model+discretization+'-mesh_'
base_names = []
s = (4,5)
L2 = np.zeros(s)
x = np.zeros(4)
index =0 
index_n =0
hes = [0.1, 0.05, 0.025, 0.0125]
hes = hes*2
with_ghost_layer= True
for mesh  in meshs :
    index_m = 0
    for method in methods:
        base_names.append(homedir+method+discretization+'-mesh_'+mesh+'-'+order+'_ghost_'+str(with_ghost_layer) )
        temp = np.loadtxt(base_names[index_n]+'/RMS_error_disp.txt') 
        L2[index,index_m] = math.log10(temp)
        index_n += 1
        index_m += 1
    x[index] = math.log10(hes[index])
    index +=1
L2 = np.transpose(L2)
slope  = np.zeros([4,3])

for i in range(4):
    for j in range(3):
        slope[i,j] =  (L2[i,j+1]- L2[i,j])/(x[j+1] - x[j])

AVE_SLOPE = np.einsum('ij->i',slope)/3
index =0
for label in labels:
    text = str(AVE_SLOPE[index])

    labels[index] = label+': slope = '+text[0:4]
    index +=1


colorset = ['#ff595e','#ffca3a', '#8ac926','#1982c4','#6a4c93','#2a9d8f']
colorset = ['k','b', 'r','g']

fig, ax = plt.subplots(figsize=(14,12))
index =0 
for label, color in zip(labels, colorset):
    ax.plot(x, L2[index,:],  color, lw=4, marker='s',markersize=14, markeredgewidth = 5, markerfacecolor = 'white', label=label) 
    index += 1
ax.tick_params(labelsize=28);
ax.set_xlabel('log$_{10} h$', fontsize=28);
ax.set_ylabel('log$_{10} $ Error $L_{2}$', fontsize=28);
ax.legend(fontsize=28)

pltname = homedir+'convergence.png'
plt.savefig(pltname, format='png', dpi=600)

slope = (L2[1] - L2[0])/(x[1] - x[0] )  

plt.show()
print('slope = ', slope)
index=0
