"""Standard RKPM meshfree Galerkin (direct nodal integration, no stabilization).

``NIRKPM`` is the unstabilized reference against which ``NSRKPMDEV`` adds the
deviatoric-only Taylor (NSNI) stabilization.  It shares the complete RKPM
machinery of ``NSRKPMDEV`` -- polynomial basis, cubic B-spline kernel with exact
derivatives, conforming Voronoi nodal cells clipped to the physical body,
Lagrange-multiplier boundary constraints and ghost-node elimination -- but
assembles only the plain Galerkin stiffness

    K = sum_I V_I B_I^T C B_I

with the complete plane-strain material matrix.  No NSNI/Taylor stabilization
term is added, so the code isolates the effect of the stabilization in
``NSRKPMDEV``.
"""

import numpy as np
from scipy.sparse import coo_matrix

from nsrkpmdev import NSRKPMDEV


class NIRKPM(NSRKPMDEV):
    """RKPM meshfree Galerkin without any stabilization (direct nodal integration).

    The class inherits every part of the RKPM implementation from
    ``NSRKPMDEV`` and overrides only the two pieces that differ:

    * ``__init__`` drops the ``Stabilization_scale`` parameter (and forces the
      scale to zero for safety);
    * ``assemble_system`` keeps only the direct nodal integration term
      ``V B^T C B``, removing the first/second-moment Taylor terms built with
      the deviatoric material matrix ``C_dev``.
    """

    def __init__(self, square_length_x_negative, square_length_x_positive,
                 square_length_y_negative, square_length_y_positive,
                 base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
                 Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
                 Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
                 Grid_perturbation_scale, Young_modulus, Poisson_ratio, Exact_problem_info,
                 Influence_function='B-spline', Max_possible_neighbors=100,
                 List_of_vertices_for_bc=np.array([]),
                 List_of_coordinates_for_bc=np.array([]),
                 Convergence_criterion=1e-8, Max_solver_iterations=1,
                 order_of_accuracy=1, Steps_btw_jacobian_eval=1,
                 Use_linearized_model=True, Kernel_geometry='radial'):
        super().__init__(
            square_length_x_negative, square_length_x_positive,
            square_length_y_negative, square_length_y_positive,
            base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
            Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
            Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
            Grid_perturbation_scale, Young_modulus, Poisson_ratio,
            Exact_problem_info, Influence_function, Max_possible_neighbors,
            List_of_vertices_for_bc, List_of_coordinates_for_bc,
            Convergence_criterion=Convergence_criterion,
            Max_solver_iterations=Max_solver_iterations,
            order_of_accuracy=order_of_accuracy,
            Steps_btw_jacobian_eval=Steps_btw_jacobian_eval,
            Use_linearized_model=Use_linearized_model,
            Stabilization_scale=0.0,
            Kernel_geometry=Kernel_geometry)
        self.stabilization_scale = 0.0

    def assemble_system(self):
        """Assemble the unstabilized DNI stiffness and the external force vector.

        Only the standard Galerkin term ``V B^T C B`` is assembled at every
        integration node; the first/second-moment Taylor terms of
        ``NSRKPMDEV.assemble_system`` are intentionally omitted.
        """
        E = self.young_modulus
        nu = self.poisson_ratio
        shear = E/(2*(1+nu))
        bulk = E/(3*(1-2*nu))
        lamda = bulk-2*shear/3
        self.C_MAT_VOIGT = np.array([
            [lamda+2*shear, lamda, 0.0],
            [lamda, lamda+2*shear, 0.0],
            [0.0, 0.0, shear]])

        rows, columns, values = [], [], []
        external_force = np.zeros(self.num_nodes*self.nDim)
        for node in self.integration_node_ind:
            support = self.rkpm_supports[node]
            shape = self.rkpm_shape[node]
            gradient = self.rkpm_gradient[node]
            hessian = self.rkpm_hessian[node]
            volume = self.integration_volume[node]
            B, _ = self._strain_displacement_matrices(gradient, hessian)
            local_stiffness = volume*(B.T @ self.C_MAT_VOIGT @ B)

            local_dofs = np.empty(2*support.size, dtype=int)
            local_dofs[0::2] = 2*support
            local_dofs[1::2] = 2*support+1
            rows.extend(np.repeat(local_dofs, local_dofs.size))
            columns.extend(np.tile(local_dofs, local_dofs.size))
            values.extend(local_stiffness.ravel())
            body_force = self.body_force[node]
            external_force[2*support] += shape*body_force[0]*volume
            external_force[2*support+1] += shape*body_force[1]*volume

        size = self.num_nodes*self.nDim
        self.stiffness = coo_matrix(
            (values, (rows, columns)), shape=(size, size)).tocsr()
        self.stiffness = 0.5*(self.stiffness+self.stiffness.T)
        self.external_force = external_force
