"""Solver operations retained for the historical two-dimensional API.

Functions accept the legacy problem instance explicitly.  This keeps the
``QSsolver2D`` public methods stable without making the solver implementation
part of the approximation package.
"""

from __future__ import annotations

import numpy as np
import numpy.ma as ma
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def apply_essential_boundary_conditions(problem) -> None:
    """Set prescribed displacement values on essential boundary degrees of freedom."""
    problem.disp[problem.essential_bc_flag] = problem.disp_ex[problem.essential_bc_flag]


def _store_jacobian_sparsity(problem, neighbor_nodes) -> None:
    """Convert affected neighbour nodes to the legacy sparse-DOF layout."""
    num_nodes = problem.num_nodes
    dimension = problem.nDim
    temp_size = 10*problem.num_neighbors
    temporary = -np.ones((num_nodes, temp_size), dtype=np.int32)

    for node in range(num_nodes):
        affected_nodes = np.unique(neighbor_nodes[..., node])
        temporary[node, :affected_nodes.size] = affected_nodes

    maximum = np.max((temporary != -1).sum(axis=1))
    node_family = temporary[:, :maximum]
    dof_family = np.repeat(node_family[:, :, np.newaxis], dimension, axis=2)
    dof_family = dof_family.reshape(num_nodes, -1)
    dof_family *= dimension
    for coordinate in range(1, dimension):
        dof_family[:, coordinate::dimension] += coordinate
    dof_family = np.repeat(dof_family, dimension, axis=0)
    dof_family[np.isin(dof_family, problem.nondof_ind)] = -1
    dof_family[dof_family < 0] = -1

    affected_dofs = ma.masked_equal(dof_family, -1)
    affected_dofs.harden_mask()
    affected_dofs_of_dof = affected_dofs[problem.dof_ind]
    dof_indices = np.repeat(problem.dof_ind[:, None], affected_dofs_of_dof.shape[1], axis=1)

    problem.jac_row = np.array(affected_dofs_of_dof[~affected_dofs_of_dof.mask])
    problem.jac_col = np.array(dof_indices[~affected_dofs_of_dof.mask])
    problem.jac_row = np.append(problem.jac_row, problem.nondof_ind)
    problem.jac_col = np.append(problem.jac_col, problem.nondof_ind)
    problem.affected_dofs_of_dof = affected_dofs_of_dof


def build_linearized_jacobian_sparsity(problem) -> None:
    """Populate the two-hop sparse Jacobian pattern for a linearized solve."""
    _store_jacobian_sparsity(problem, problem.families[:, problem.families])


def build_finite_difference_jacobian_sparsity(problem) -> None:
    """Populate the three-hop sparse Jacobian pattern for finite differences."""
    families = problem.families
    _store_jacobian_sparsity(problem, families[:, families[:, families]])


def evaluate_linearized_jacobian(problem):
    """Assemble the sparse legacy Jacobian from method-specific columns."""
    jacobian_data = np.zeros(0)
    index = 0
    for node in problem.dof_node_ind:
        jacobian_columns = problem.compute_jacobian_col(node)
        for coordinate in range(problem.nDim):
            coordinate_index = node*problem.nDim+coordinate
            if np.any(problem.dof_ind == coordinate_index):
                jacobian_column = jacobian_columns[:, :, coordinate].ravel()
                affected = problem.affected_dofs_of_dof.data[index][
                    ~problem.affected_dofs_of_dof.mask[index]]
                jacobian_data = np.append(jacobian_data, jacobian_column[affected])
                index += 1

    jacobian_data = np.append(jacobian_data, np.ones_like(problem.nondof_ind))
    size = problem.num_nodes*problem.nDim
    return coo_matrix((jacobian_data, (problem.jac_row, problem.jac_col)),
                      shape=(size, size))


def evaluate_finite_difference_jacobian(problem, *, epsilon: float = 1.0e-10):
    """Assemble the historical sparse finite-difference Jacobian."""
    jacobian_data = np.zeros(0)
    unperturbed_force = problem.compute_force().ravel()
    for index, dof in enumerate(problem.dof_ind):
        affected = problem.affected_dofs_of_dof.data[index][
            ~problem.affected_dofs_of_dof.mask[index]]
        problem.disp.ravel()[dof] += epsilon
        perturbed_force = problem.compute_force().ravel()
        jacobian_data = np.append(
            jacobian_data,
            (perturbed_force[affected]-unperturbed_force[affected])/epsilon)
        problem.disp.ravel()[dof] -= epsilon

    jacobian_data = np.append(jacobian_data, np.ones_like(problem.nondof_ind))
    size = problem.num_nodes*problem.nDim
    return coo_matrix((jacobian_data, (problem.jac_row, problem.jac_col)),
                      shape=(size, size))


def evaluate_dense_finite_difference_jacobian(problem, *, epsilon: float = 1.0e-3):
    """Populate the pre-sparse legacy dense finite-difference Jacobian."""
    size = problem.num_nodes*problem.nDim
    problem.jacobian = np.zeros((size, size))
    unperturbed_force = problem.compute_force().ravel()
    for node in range(problem.num_nodes):
        for dimension in range(problem.nDim):
            problem.disp[node, dimension] += epsilon
            perturbed_force = problem.compute_force().ravel()
            problem.jacobian[:, node*problem.nDim+dimension] += (
                perturbed_force-unperturbed_force)/epsilon
            problem.disp[node, dimension] -= epsilon


def solve(problem) -> None:
    """Run the historical Newton-like equilibrium loop with Dirichlet constraints."""
    f_int = problem.compute_force()+problem.body_force
    if problem.use_linearized_model:
        print("Computing the Jacobian matrix using the linear version...")
        problem.jacobian = evaluate_linearized_jacobian(problem)
    else:
        print("Computing the Jacobian matrix using finite difference...")
        problem.jacobian = evaluate_finite_difference_jacobian(problem)

    R = f_int.ravel()
    R[problem.nondof_ind] = (
        -problem.disp_ex[problem.essential_bc_flag]
        + problem.disp[problem.essential_bc_flag]).ravel()
    norm_R = np.sqrt(np.sum(R*R))+20*np.max(R)
    iteration = 1
    print("Residual at iteration %d: %e" % (iteration, norm_R))

    while norm_R > problem.convergence_criterion:
        if iteration > problem.max_solver_iterations:
            print("Solver did not converge within the specified limit of maximum iterations.")
            break
        norm_R_prev = norm_R
        problem.disp += (-spsolve(problem.jacobian, R)).reshape(
            problem.num_nodes, problem.nDim)
        R = (problem.compute_force()+problem.body_force).ravel()
        R[problem.nondof_ind] = (
            -problem.disp_ex[problem.essential_bc_flag]
            + problem.disp[problem.essential_bc_flag]).ravel()
        norm_R = np.sqrt(np.sum(R*R))+20*np.max(R)
        if norm_R > norm_R_prev:
            print("Warning: Residual increasing")
        iteration += 1
        print("Residual at iteration %d: %e" % (iteration, norm_R))
