"""RKPM nodal integration with deviatoric and pressure-projection stabilization."""

import numpy as np

from assemble.elasticity import (
    LinearElasticRKPMAssembler,
    assemble_implicit_taylor_stiffness,
    assemble_pressure_projection_stiffness,
    assemble_rkpm_elasticity,
)
from approximation.legacy_2d import QSsolver2D
from core import BodyForce, ComputationalModel, DirichletCondition
from integration.nodal import NodalIntegrationData
from solvers import (
    FixedDofConstraints,
    LinearSystemSolver,
    PenaltyConstraints,
    build_rkpm_dirichlet_constraints,
    prepare_linear_system,
    recover_linear_solution,
)
from .geometry import RkpmGeometry2D
from .nodal_cells import (
    clip_polygon_to_box,
    clipped_voronoi_cells,
    polygon_moments,
)
from .rkpm_shapes import RkpmShapeEvaluator2D
from .stabilization import DEVIATORIC


class NSRKPMDEV(RkpmShapeEvaluator2D, QSsolver2D):
    """Symmetric Galerkin RKPM with two complementary stabilization terms.

    The base nodal-integration term uses the complete plane-strain material
    matrix.  The Taylor/NSNI term contains only ``C_dev`` so it does not add
    artificial volumetric stiffness.  For small-strain linear elasticity, a
    pressure-projection term additionally penalizes the part of the nodal
    pressure that is not reproduced by the RKPM shape operator.  The exact
    RKPM Hessian is used by default; the two-stage implicit-gradient form
    remains available through ``Gradient_mode='implicit'`` for controlled
    comparisons.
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
                 Gradient_mode='explicit', Kernel_geometry='radial',
                 Pressure_projection_scale=0.0):
        super().__init__(
            square_length_x_negative, square_length_x_positive,
            square_length_y_negative, square_length_y_positive,
            base_grid_spacing_x, base_grid_spacing_y, Num_refinement, horizon,
            Num_fictitious_layers_in_x_negative, Num_fictitious_layers_in_x_positive,
            Num_fictitious_layers_in_y_negative, Num_fictitious_layers_in_y_positive,
            Grid_perturbation_scale, Young_modulus, Poisson_ratio,
            Exact_problem_info, Influence_function, Max_possible_neighbors,
            List_of_vertices_for_bc, List_of_coordinates_for_bc,
            Convergence_criterion, Max_solver_iterations,
            Steps_btw_jacobian_eval, Use_linearized_model)
        if order_of_accuracy not in (1, 2):
            raise ValueError('NSRKPMDEV supports linear or quadratic RKPM bases.')
        if Stabilization_scale < 0:
            raise ValueError('Stabilization_scale must be non-negative.')
        if Pressure_projection_scale < 0:
            raise ValueError(
                'Pressure_projection_scale must be non-negative.')
        if Gradient_mode not in ('implicit', 'explicit'):
            raise ValueError("Gradient_mode must be 'implicit' or 'explicit'.")
        if Kernel_geometry not in ('radial', 'tensor-product'):
            raise ValueError(
                "Kernel_geometry must be 'radial' or 'tensor-product'.")
        self.N_order = order_of_accuracy
        self.stabilization_scale = Stabilization_scale
        self.pressure_projection_scale = Pressure_projection_scale
        self.gradient_mode = Gradient_mode
        self.kernel_geometry = Kernel_geometry
        self.stabilization_policy = DEVIATORIC


    def _update_rkpm_geometry(self):
        """Snapshot the RKPM data for formulation assemblers and new callers.

        The historical ``rkpm_*`` lists remain the source of compatibility for
        existing benchmark scripts.  New code can use this immutable aggregate
        instead of coordinating parallel arrays manually.
        """
        self.rkpm_geometry = RkpmGeometry2D(
            supports=tuple(self.rkpm_supports),
            shapes=tuple(self.rkpm_shape),
            gradients=tuple(self.rkpm_gradient),
            hessians=tuple(self.rkpm_hessian),
            implicit_gradients=tuple(self.rkpm_implicit_gradient),
            integration_indices=self.integration_node_ind.copy(),
            integration_volume=self.integration_volume.copy(),
            integration_first_moment=self.integration_first_moment.copy(),
            integration_second_moment=self.integration_second_moment.copy())

    @staticmethod
    def _clip_polygon_to_box(polygon, xmin, xmax, ymin, ymax):
        """Compatibility proxy for :func:`clip_polygon_to_box`."""
        return clip_polygon_to_box(polygon, xmin, xmax, ymin, ymax)

    @staticmethod
    def _polygon_moments(polygon, center):
        """Compatibility proxy for :func:`polygon_moments`."""
        return polygon_moments(polygon, center)

    def compute_nodal_integration_cells(self):
        """Create conforming Voronoi nodal cells clipped to the physical body."""
        result = clipped_voronoi_cells(
            self.nodes, (-self.LxN, self.LxP, -self.LyN, self.LyP),
            (self.dx, self.dy))
        (self.integration_node_flag, self.integration_node_ind,
         self.integration_volume, self.integration_first_moment,
         self.integration_second_moment) = result

    def _stabilization_material_matrix(self):
        """Return the constitutive matrix used only by the Taylor terms."""
        return self.stabilization_policy.material_matrix(self)

    def _pressure_projection_stabilization_stiffness(self, bulk):
        """Assemble the linear small-strain pressure-projection stiffness.

        With ``p = K D u`` and the RKPM projection matrix ``P``, the pressure
        fluctuation is ``Delta p = K (I-P) D u``.  The implementation follows

        ``K_s = G.T diag(tau_I V_I) G``,
        ``G = K (I-P) D``, and ``tau_I = alpha h_I**2/K``.

        In two dimensions the local length is defined from the clipped nodal
        integration cell by ``h_I**2 = V_I``.  Non-integration (ghost) rows
        receive zero weight while their displacement coefficients may still
        enter the pressure reconstruction through RKPM supports.
        """
        result = assemble_pressure_projection_stiffness(
            supports=self.rkpm_supports,
            shapes=self.rkpm_shape,
            gradients=self.rkpm_gradient,
            num_nodes=self.num_nodes,
            dimension=self.nDim,
            integration_indices=self.integration_node_ind,
            integration_volume=self.integration_volume,
            bulk_modulus=bulk,
            stabilization_scale=self.pressure_projection_scale,
        )
        self.pressure_projection_operator = result.pressure_operator
        self.pressure_projection_tau = result.tau
        return result.stiffness

    def _implicit_stabilization_stiffness(self, material):
        """Assemble NSNI Taylor terms with two-stage implicit gradients.

        The implicit operator first evaluates ``u_,a`` at all particles.  The
        ordinary RKPM strain operator is then applied to that nodal derivative
        field, giving ``epsilon(hat(u_,a)) = B H_a u``.  This is the standard
        implicit-gradient construction and does not differentiate the kernel
        or the moment-matrix inverse a second time.
        """
        return assemble_implicit_taylor_stiffness(
            supports=self.rkpm_supports,
            gradients=self.rkpm_gradient,
            implicit_gradients=self.rkpm_implicit_gradient,
            num_nodes=self.num_nodes,
            dimension=self.nDim,
            integration_volume=self.integration_volume,
            second_moment=self.integration_second_moment,
            material_matrix=material,
        )

    def assemble_system(self):
        """Assemble DNI, deviatoric NSNI, and linear pressure projection."""
        E = self.young_modulus
        ν = self.poisson_ratio
        μ = E/(2*(1+ν))
        κ = E/(3*(1-2*ν))
        λ = κ-2*μ/3
        self.C_MAT_VOIGT = np.array([
            [λ+2*μ, λ, 0.0],
            [λ, λ+2*μ, 0.0],
            [0.0, 0.0, μ]])
        m_vol = np.array([1.0, 1.0, 0.0])
        self.C_VOL_VOIGT = κ*np.outer(m_vol, m_vol)
        self.C_DEV_VOIGT = self.C_MAT_VOIGT-self.C_VOL_VOIGT
        stabilization_material = self._stabilization_material_matrix()

        integration = NodalIntegrationData(
            indices=self.integration_node_ind,
            volumes=self.integration_volume,
            first_moments=self.integration_first_moment,
            second_moments=self.integration_second_moment,
        )
        node_sets = {}
        boundary_conditions = []
        for component in range(self.nDim):
            nodes = np.flatnonzero(
                self.integration_node_flag
                & self.essential_bc_flag[:, component])
            if nodes.size:
                name = f"essential_component_{component}"
                node_sets[name] = nodes
                boundary_conditions.append(DirichletCondition(
                    name,
                    (component,),
                    self.disp_ex[nodes, component],
                ))
        self.computational_model = ComputationalModel(
            nodes=self.nodes,
            node_sets=node_sets,
            nodal_weights=self.vol,
            integration_data=integration,
            boundary_conditions=tuple(boundary_conditions),
            loads=(BodyForce(self.body_force),),
        )
        assembler = LinearElasticRKPMAssembler(
            self.computational_model,
            self.rkpm_approximation_data,
            self.C_MAT_VOIGT,
            stabilization_material=stabilization_material,
            stabilization_scale=self.stabilization_scale,
            gradient_mode=self.gradient_mode,
            bulk_modulus=κ,
            pressure_projection_scale=(
                self.pressure_projection_scale
                if self.use_linearized_model else 0.0),
        )
        result = assembler.assemble()
        self.linear_system = result
        self.stiffness = result.stiffness
        self.pressure_projection_stiffness = (
            assembler.pressure_projection_stiffness)
        self.pressure_projection_operator = assembler.pressure_projection_operator
        self.pressure_projection_tau = assembler.pressure_projection_tau
        self.external_force = result.external_force

    def setup_problem(self):
        """Run preprocessing, approximation, assembly, then solution setup."""
        from preprocessing.legacy_2d_state import prepare_legacy_problem_2d
        self.legacy_preprocessed_problem = prepare_legacy_problem_2d(self)
        self.evaluate_influence_state()
        self.set_exact_sol_and_body_forces()
        self.compute_nodal_integration_cells()
        self.compute_rkpm_shape_functions()
        self._update_rkpm_geometry()
        self.assemble_system()
        print('RKPM partition error: %e' % self.rkpm_partition_error)
        print('RKPM linear reproduction error: %e' % self.rkpm_linear_reproduction_error)
        print('RKPM gradient reproduction error: %e' % self.rkpm_gradient_reproduction_error)
        print('RKPM implicit-gradient reproduction error: %e'
              % self.rkpm_implicit_gradient_reproduction_error)
        print('RKPM constant Hessian reproduction error: %e'
              % self.rkpm_constant_hessian_reproduction_error)
        print('RKPM linear Hessian reproduction error: %e'
              % self.rkpm_linear_hessian_reproduction_error)
        print('RKPM Hessian symmetry error: %e'
              % self.rkpm_hessian_symmetry_error)
        print('Taylor stabilization gradient mode: %s' % self.gradient_mode)
        print('Pressure projection stabilization scale: %g'
              % self.pressure_projection_scale)
        print('RKPM kernel geometry: %s' % self.kernel_geometry)
        print('Maximum RKPM moment condition number: %e' % np.max(self.rkpm_moment_condition))

    def solve(self):
        """Solve through the independent typed sparse linear solver."""
        ghost_nodes = np.where(~self.integration_node_flag)[0]
        fixed_dofs = np.empty(self.nDim*ghost_nodes.size, dtype=int)
        for component in range(self.nDim):
            fixed_dofs[component::self.nDim] = (
                self.nDim*ghost_nodes+component)
        fixed = FixedDofConstraints(
            fixed_dofs,
            self.disp_ex.ravel()[fixed_dofs],
        )
        constraints = build_rkpm_dirichlet_constraints(
            self.computational_model,
            self.rkpm_approximation_data,
            field_dimension=self.nDim,
        )
        force_scale = max(float(np.linalg.norm(self.external_force)), 1.0)
        print('Residual before solve: %e' % force_scale)
        solver = LinearSystemSolver(
            residual_tolerance=self.convergence_criterion)
        prepared = prepare_linear_system(
            self.linear_system,
            constraints=constraints,
            fixed=fixed,
            consistency_tolerance=solver.residual_tolerance,
        )
        result = recover_linear_solution(
            prepared, solver.solve(prepared.system))
        self.linear_solve_result = result
        self.disp = result.coefficients.reshape(self.num_nodes, self.nDim)
        self.disp_coeff = self.disp.copy()
        self.boundary_multipliers = result.multipliers
        self.residual_norm = result.residual_norm
        self.relative_residual_norm = result.relative_residual
        print('Residual after solve: %e (relative %e)' % (
            self.residual_norm, self.relative_residual_norm))
        self.evaluate_rkpm_solution()

    def solve_penalty(self, penalty_parameter):
        """Solve with reconstructed Dirichlet data enforced by a penalty.

        Ghost coefficients are eliminated exactly, as in :meth:`solve`, while
        the physical-boundary constraints ``C d = g`` contribute
        ``alpha C.T C`` and ``alpha C.T g`` to the reduced linear system.
        """
        penalty_parameter = float(penalty_parameter)
        if not np.isfinite(penalty_parameter) or penalty_parameter <= 0.0:
            raise ValueError('penalty_parameter must be positive and finite.')

        ghost_nodes = np.where(~self.integration_node_flag)[0]
        fixed_dofs = np.empty(self.nDim*ghost_nodes.size, dtype=int)
        for component in range(self.nDim):
            fixed_dofs[component::self.nDim] = self.nDim*ghost_nodes+component
        fixed = FixedDofConstraints(
            fixed_dofs, self.disp_ex.ravel()[fixed_dofs])
        constraints = build_rkpm_dirichlet_constraints(
            self.computational_model,
            self.rkpm_approximation_data,
            field_dimension=self.nDim,
        )
        solver = LinearSystemSolver(
            residual_tolerance=self.convergence_criterion)
        prepared = prepare_linear_system(
            self.linear_system,
            fixed=fixed,
            penalty_constraints=PenaltyConstraints(
                constraints.matrix, constraints.values, penalty_parameter),
            consistency_tolerance=solver.residual_tolerance,
        )
        result = recover_linear_solution(
            prepared, solver.solve(prepared.system))
        self.linear_solve_result = result
        self.disp = result.coefficients.reshape(self.num_nodes, self.nDim)
        self.disp_coeff = self.disp.copy()
        self.residual_norm = result.residual_norm
        self.relative_residual_norm = result.relative_residual
        self.penalty_constraint_error = np.max(
            np.abs(result.constraint_residual))
        self.penalty_parameter = penalty_parameter
        self.boundary_multipliers = np.zeros(0)
        print('Penalty constraint max error: %e' % self.penalty_constraint_error)
        print('Residual after solve: %e (relative %e)' % (
            self.residual_norm, self.relative_residual_norm))
        self.evaluate_rkpm_solution()

    def solve_direct(self):
        """Solve after directly fixing essential-boundary coefficients.

        This is coefficient-wise Dirichlet elimination.  Because RKPM shape
        functions are generally non-interpolatory, the reconstructed boundary
        displacement is reported separately and need not equal the prescribed
        coefficient value exactly.
        """
        ghost_nodes = np.where(~self.integration_node_flag)[0]
        ghost_dofs = np.empty(self.nDim*ghost_nodes.size, dtype=int)
        for component in range(self.nDim):
            ghost_dofs[component::self.nDim] = self.nDim*ghost_nodes+component
        essential_dofs = np.flatnonzero(self.essential_bc_flag.ravel())
        fixed_dofs = np.union1d(ghost_dofs, essential_dofs)
        fixed = FixedDofConstraints(
            fixed_dofs, self.disp_ex.ravel()[fixed_dofs])
        solver = LinearSystemSolver(
            residual_tolerance=self.convergence_criterion)
        prepared = prepare_linear_system(
            self.linear_system,
            fixed=fixed,
            consistency_tolerance=solver.residual_tolerance,
        )
        result = recover_linear_solution(
            prepared, solver.solve(prepared.system))
        self.linear_solve_result = result
        self.disp = result.coefficients.reshape(self.num_nodes, self.nDim)
        self.disp_coeff = self.disp.copy()
        self.residual_norm = result.residual_norm
        self.relative_residual_norm = result.relative_residual
        self.boundary_multipliers = np.zeros(0)
        self.evaluate_rkpm_solution()
        physical_boundary = self.integration_node_flag[:, None] & self.essential_bc_flag
        self.direct_boundary_reconstruction_error = np.max(np.abs(
            self.disp_eval[physical_boundary]-self.disp_ex[physical_boundary]))
        print('Direct boundary reconstruction max error: %e'
              % self.direct_boundary_reconstruction_error)
        print('Residual after solve: %e (relative %e)' % (
            self.residual_norm, self.relative_residual_norm))

    def evaluate_rkpm_solution(self):
        self.disp_eval = np.zeros_like(self.disp)
        self.disp_gradient_eval = np.zeros(
            (self.num_nodes, self.nDim, self.nDim))
        self.stress = np.zeros((self.num_nodes, self.nDim, self.nDim))
        for node in range(self.num_nodes):
            support = self.rkpm_supports[node]
            u_I = self.disp_coeff[support]
            self.disp_eval[node] = self.rkpm_shape[node] @ u_I
            grad_u = u_I.T @ self.rkpm_gradient[node]
            self.disp_gradient_eval[node] = grad_u
            ε = np.array([
                grad_u[0, 0],
                grad_u[1, 1],
                grad_u[0, 1]+grad_u[1, 0]])
            σ = self.C_MAT_VOIGT @ ε
            self.stress[node, 0, 0] = σ[0]
            self.stress[node, 1, 1] = σ[1]
            self.stress[node, 0, 1] = σ[2]
            self.stress[node, 1, 0] = σ[2]

    def compute_force(self):
        return (self.stiffness @ self.disp.ravel()).reshape(self.num_nodes, self.nDim)

    def eval_jacobian_linearized(self):
        return self.stiffness

    def shape_function_diagnostics(self):
        return {
            'partition_error': self.rkpm_partition_error,
            'linear_reproduction_error': self.rkpm_linear_reproduction_error,
            'gradient_reproduction_error': self.rkpm_gradient_reproduction_error,
            'implicit_gradient_reproduction_error': (
                self.rkpm_implicit_gradient_reproduction_error),
            'implicit_constant_gradient_error': (
                self.rkpm_implicit_constant_gradient_error),
            'constant_hessian_reproduction_error': (
                self.rkpm_constant_hessian_reproduction_error),
            'linear_hessian_reproduction_error': (
                self.rkpm_linear_hessian_reproduction_error),
            'hessian_symmetry_error': self.rkpm_hessian_symmetry_error,
            'max_moment_condition': np.max(self.rkpm_moment_condition),
        }

    def eval_L2_error_disp(self):
        from postprocessing.metrics import displacement_error_metrics
        return displacement_error_metrics(self)["l2"]

    def eval_RMS_error_disp(self):
        from postprocessing.metrics import displacement_error_metrics
        return displacement_error_metrics(self)["rms"]

    def eval_H1_error_disp(self):
        from postprocessing.metrics import displacement_error_metrics
        result = displacement_error_metrics(self)
        if "h1" not in result:
            raise ValueError("Exact displacement gradients are unavailable for this problem.")
        return result["h1"]

    def save_data_to_file(self, folder_name):
        from data_io.legacy_text import write_legacy_2d_results
        return write_legacy_2d_results(self, folder_name)
