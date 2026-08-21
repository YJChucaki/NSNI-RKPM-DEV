"""RKPM meshfree Galerkin with full NSNI Taylor stabilization.

``NSRKPM`` is the fully stabilized counterpart of ``NSRKPMDEV``: both share
the complete RKPM machinery (polynomial basis, cubic B-spline kernel,
conforming Voronoi nodal cells clipped to the physical body, boundary
constraints and optional ghost-node elimination), and both add NSNI
stabilization from exact RKPM Hessians and nodal-domain moments by default.
The only difference is the material matrix used in those terms:

* ``NSRKPMDEV`` stabilizes the deviatoric part only (``C_dev``), so the
  stabilization does not add artificial volumetric stiffness;
* ``NSRKPM`` stabilizes the *complete* plane-strain material matrix
  (``C = C_vol + C_dev``), i.e. both the volumetric and the deviatoric parts
  are stabilized.

The base nodal-integration term ``V B^T C B`` is identical in both methods.
``NIRKPM`` is the unstabilized reference with the same machinery.
"""

import numpy as np

from nsrkpmdev import NSRKPMDEV


class NSRKPM(NSRKPMDEV):
    """RKPM meshfree Galerkin with full (volumetric + deviatoric) stabilization.

    The class inherits every part of the RKPM implementation from
    ``NSRKPMDEV`` and overrides only the stabilization material: the complete
    matrix ``C_MAT_VOIGT`` is used instead of the deviatoric-only
    ``C_DEV_VOIGT``.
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
                 Use_linearized_model=True, Stabilization_scale=1.0,
                 Gradient_mode='explicit', Kernel_geometry='radial'):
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
            Stabilization_scale=Stabilization_scale,
            Gradient_mode=Gradient_mode,
            Kernel_geometry=Kernel_geometry)

    def _stabilization_material_matrix(self):
        """Stabilize both volumetric and deviatoric strain modes."""
        return self.C_MAT_VOIGT
