"""RKPM meshfree Galerkin with full NSNI Taylor stabilization.

``NSRKPM`` is the fully stabilized counterpart of ``NSRKPMDEV``: both share
the complete RKPM machinery (polynomial basis, cubic B-spline kernel with exact
derivatives, conforming Voronoi nodal cells clipped to the physical body,
Lagrange-multiplier boundary constraints and ghost-node elimination), and both
add the NSNI/Taylor stabilization terms built from the nodal first/second
integration-cell moments.  The only difference is the material matrix used in
those Taylor terms:

* ``NSRKPMDEV`` stabilizes the deviatoric part only (``C_dev``), so the
  stabilization does not add artificial volumetric stiffness;
* ``NSRKPM`` stabilizes the *complete* plane-strain material matrix
  (``C = C_vol + C_dev``), i.e. both the volumetric and the deviatoric parts
  are stabilized.

The base nodal-integration term ``V B^T C B`` is identical in both methods.
``NIRKPM`` is the unstabilized reference with the same machinery.
"""

import numpy as np
from scipy.sparse import coo_matrix

from nsrkpmdev import NSRKPMDEV


class NSRKPM(NSRKPMDEV):
    """RKPM meshfree Galerkin with full (volumetric + deviatoric) stabilization.

    The class inherits every part of the RKPM implementation from
    ``NSRKPMDEV`` and overrides only ``assemble_system``: the first/second
    moment Taylor terms are built with the complete material matrix
    ``C_MAT_VOIGT`` instead of the deviatoric-only ``C_DEV_VOIGT``.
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
                 Use_linearized_model=True, Stabilization_scale=1.0):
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
            Stabilization_scale=Stabilization_scale)

    def assemble_system(self):
        """Assemble DNI plus full-material Taylor stabilization.

        Identical to ``NSRKPMDEV.assemble_system`` except that the
        first/second-moment Taylor terms use the complete plane-strain
        material matrix ``C_MAT_VOIGT`` (volumetric + deviatoric) rather than
        the deviatoric-only ``C_DEV_VOIGT``.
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
        volumetric_direction = np.array([1.0, 1.0, 0.0])
        self.C_VOL_VOIGT = bulk*np.outer(volumetric_direction, volumetric_direction)
        self.C_DEV_VOIGT = self.C_MAT_VOIGT-self.C_VOL_VOIGT

        rows, columns, values = [], [], []
        external_force = np.zeros(self.num_nodes*self.nDim)
        for node in self.integration_node_ind:
            support = self.rkpm_supports[node]
            shape = self.rkpm_shape[node]
            gradient = self.rkpm_gradient[node]
            hessian = self.rkpm_hessian[node]
            volume = self.integration_volume[node]
            first_moment = self.integration_first_moment[node]
            second_moment = self.integration_second_moment[node]
            B, B_gradient = self._strain_displacement_matrices(gradient, hessian)
            local_stiffness = volume*(B.T @ self.C_MAT_VOIGT @ B)
            stabilization = np.zeros_like(local_stiffness)
            for a in range(self.nDim):
                stabilization += first_moment[a]*(
                    B_gradient[a].T @ self.C_MAT_VOIGT @ B
                    + B.T @ self.C_MAT_VOIGT @ B_gradient[a])
                for b in range(self.nDim):
                    stabilization += second_moment[a, b]*(
                        B_gradient[a].T @ self.C_MAT_VOIGT @ B_gradient[b])
            local_stiffness += self.stabilization_scale*volume*stabilization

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
