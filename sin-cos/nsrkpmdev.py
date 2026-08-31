"""RKPM nodal integration with deviatoric and pressure-projection stabilization."""

import numpy as np
import scipy.spatial
from scipy.sparse import bmat, coo_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.spatial import Voronoi

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"common"))
from nsni_pd_libs import QSsolver2D


class NSRKPMDEV(QSsolver2D):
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

    @staticmethod
    def _monomial_exponents(order):
        exponents = []
        for degree in range(order + 1):
            for exponent_x in range(degree, -1, -1):
                exponents.append((exponent_x, degree - exponent_x))
        return exponents

    def _polynomial_basis(self, relative_position):
        """Return p, p_,a and p_,ab; derivatives are with respect to x."""
        basis_size = len(self.rkpm_exponents)
        support_size = relative_position.shape[0]
        p = np.zeros((support_size, basis_size))
        dp = np.zeros((support_size, basis_size, self.nDim))
        ddp = np.zeros((support_size, basis_size, self.nDim, self.nDim))
        rx = relative_position[:, 0]
        ry = relative_position[:, 1]
        for column, (power_x, power_y) in enumerate(self.rkpm_exponents):
            p[:, column] = rx**power_x * ry**power_y
            if power_x > 0:
                dp[:, column, 0] = -power_x*rx**(power_x-1)*ry**power_y
            if power_y > 0:
                dp[:, column, 1] = -power_y*rx**power_x*ry**(power_y-1)
            if power_x > 1:
                ddp[:, column, 0, 0] = power_x*(power_x-1)*rx**(power_x-2)*ry**power_y
            if power_y > 1:
                ddp[:, column, 1, 1] = power_y*(power_y-1)*rx**power_x*ry**(power_y-2)
            if power_x > 0 and power_y > 0:
                mixed = power_x*power_y*rx**(power_x-1)*ry**(power_y-1)
                ddp[:, column, 0, 1] = mixed
                ddp[:, column, 1, 0] = mixed
        return p, dp, ddp

    @staticmethod
    def _cubic_bspline_1d(z):
        """Return cubic B-spline value and its first two z derivatives."""
        weight = np.zeros_like(z)
        derivative = np.zeros_like(z)
        second_derivative = np.zeros_like(z)
        first_piece = (z >= 0) & (z <= 0.5)
        second_piece = (z > 0.5) & (z <= 1.0 + 1e-12)
        weight[first_piece] = 2/3 - 4*z[first_piece]**2 + 4*z[first_piece]**3
        derivative[first_piece] = -8*z[first_piece] + 12*z[first_piece]**2
        second_derivative[first_piece] = -8 + 24*z[first_piece]
        weight[second_piece] = (4/3 - 4*z[second_piece]
                                + 4*z[second_piece]**2
                                - 4/3*z[second_piece]**3)
        derivative[second_piece] = (-4 + 8*z[second_piece]
                                    - 4*z[second_piece]**2)
        second_derivative[second_piece] = 8 - 8*z[second_piece]
        return weight, derivative, second_derivative

    def _tensor_product_kernel_with_derivatives(self, relative_position):
        """Axis-aligned tensor-product cubic B-spline and exact derivatives."""
        support = self.horizon
        z = np.abs(relative_position)/support
        wx, dwx_z, ddwx_z = self._cubic_bspline_1d(z[:, 0])
        wy, dwy_z, ddwy_z = self._cubic_bspline_1d(z[:, 1])
        dwx = -np.sign(relative_position[:, 0])*dwx_z/support
        dwy = -np.sign(relative_position[:, 1])*dwy_z/support
        ddwx = ddwx_z/support**2
        ddwy = ddwy_z/support**2
        weight = wx*wy
        gradient = np.column_stack((dwx*wy, wx*dwy))
        hessian = np.zeros((relative_position.shape[0], self.nDim, self.nDim))
        hessian[:, 0, 0] = ddwx*wy
        hessian[:, 1, 1] = wx*ddwy
        hessian[:, 0, 1] = dwx*dwy
        hessian[:, 1, 0] = hessian[:, 0, 1]
        return weight, gradient, hessian

    def _kernel_with_derivatives(self, relative_position):
        """Cubic B-spline kernel and exact first/second derivatives."""
        if self.influence_function != 'B-spline':
            raise ValueError('NSRKPMDEV currently supports the B-spline kernel only.')
        if self.kernel_geometry == 'tensor-product':
            return self._tensor_product_kernel_with_derivatives(
                relative_position)
        support = self.horizon
        radius = np.linalg.norm(relative_position, axis=1)
        z = radius/support
        weight, derivative_z, second_derivative_z = self._cubic_bspline_1d(z)

        gradient = np.zeros((radius.size, self.nDim))
        hessian = np.zeros((radius.size, self.nDim, self.nDim))
        nonzero = radius > 1e-14*support
        if np.any(nonzero):
            rel = relative_position[nonzero]
            rho = radius[nonzero]
            dz = -rel/(support*rho[:, None])
            gradient[nonzero] = derivative_z[nonzero, None]*dz
            for a in range(self.nDim):
                for b in range(self.nDim):
                    d2z = ((1.0 if a == b else 0.0)/(support*rho)
                            - rel[:, a]*rel[:, b]/(support*rho**3))
                    hessian[nonzero, a, b] = (
                        second_derivative_z[nonzero]*dz[:, a]*dz[:, b]
                        + derivative_z[nonzero]*d2z)
        at_origin = ~nonzero
        for a in range(self.nDim):
            hessian[at_origin, a, a] = -8/support**2
        return weight, gradient, hessian

    def _rkpm_shape_at(self, evaluation_point, support_indices):
        """Classical scalar RKPM shape functions and exact derivatives."""
        relative_position = self.nodes[support_indices] - evaluation_point
        p, dp, ddp = self._polynomial_basis(relative_position)
        weight, dweight, ddweight = self._kernel_with_derivatives(relative_position)
        particle_volume = self.vol[support_indices]
        weighted_volume = weight*particle_volume
        basis_size = p.shape[1]

        moment = np.einsum('i,ik,il->kl', weighted_volume, p, p)
        condition_number = np.linalg.cond(moment)
        if not np.isfinite(condition_number) or condition_number > 1e14:
            raise np.linalg.LinAlgError(
                'RKPM moment matrix is singular/ill-conditioned at '
                f'{evaluation_point}; cond(M)={condition_number:.3e}. '
                'Increase the horizon or add ghost particles.')
        moment_inverse = np.linalg.inv(moment)

        dmoment = np.zeros((self.nDim, basis_size, basis_size))
        ddmoment = np.zeros((self.nDim, self.nDim, basis_size, basis_size))
        for a in range(self.nDim):
            dmoment[a] = (
                np.einsum('i,ik,il->kl', particle_volume*dweight[:, a], p, p)
                + np.einsum('i,ik,il->kl', weighted_volume, dp[:, :, a], p)
                + np.einsum('i,ik,il->kl', weighted_volume, p, dp[:, :, a]))
            for b in range(self.nDim):
                ddmoment[a, b] = (
                    np.einsum('i,ik,il->kl', particle_volume*ddweight[:, a, b], p, p)
                    + np.einsum('i,ik,il->kl', particle_volume*dweight[:, a], dp[:, :, b], p)
                    + np.einsum('i,ik,il->kl', particle_volume*dweight[:, a], p, dp[:, :, b])
                    + np.einsum('i,ik,il->kl', particle_volume*dweight[:, b], dp[:, :, a], p)
                    + np.einsum('i,ik,il->kl', weighted_volume, ddp[:, :, a, b], p)
                    + np.einsum('i,ik,il->kl', weighted_volume, dp[:, :, a], dp[:, :, b])
                    + np.einsum('i,ik,il->kl', particle_volume*dweight[:, b], p, dp[:, :, a])
                    + np.einsum('i,ik,il->kl', weighted_volume, dp[:, :, b], dp[:, :, a])
                    + np.einsum('i,ik,il->kl', weighted_volume, p, ddp[:, :, a, b]))

        dinverse = np.empty_like(dmoment)
        ddinverse = np.empty_like(ddmoment)
        for a in range(self.nDim):
            dinverse[a] = -moment_inverse @ dmoment[a] @ moment_inverse
        for a in range(self.nDim):
            for b in range(self.nDim):
                ddinverse[a, b] = (
                    moment_inverse @ dmoment[b] @ moment_inverse @ dmoment[a] @ moment_inverse
                    + moment_inverse @ dmoment[a] @ moment_inverse @ dmoment[b] @ moment_inverse
                    - moment_inverse @ ddmoment[a, b] @ moment_inverse)

        selector = np.zeros(basis_size)
        selector[0] = 1.0
        row = selector @ moment_inverse
        row_derivative = np.array([selector @ dinverse[a] for a in range(self.nDim)])
        row_hessian = np.empty((self.nDim, self.nDim, basis_size))
        for a in range(self.nDim):
            for b in range(self.nDim):
                row_hessian[a, b] = selector @ ddinverse[a, b]

        row_p = p @ row
        shape = particle_volume*weight*row_p
        gradient = np.zeros((support_indices.size, self.nDim))
        hessian = np.zeros((support_indices.size, self.nDim, self.nDim))
        for a in range(self.nDim):
            gradient[:, a] = particle_volume*(
                weight*(p @ row_derivative[a] + dp[:, :, a] @ row)
                + dweight[:, a]*row_p)
            for b in range(self.nDim):
                hessian[:, a, b] = particle_volume*(
                    weight*(p @ row_hessian[a, b]
                            + dp[:, :, b] @ row_derivative[a]
                            + dp[:, :, a] @ row_derivative[b]
                            + ddp[:, :, a, b] @ row)
                    + dweight[:, b]*(p @ row_derivative[a] + dp[:, :, a] @ row)
                    + dweight[:, a]*(p @ row_derivative[b] + dp[:, :, b] @ row)
                    + ddweight[:, a, b]*row_p)
        implicit_gradient = np.zeros((support_indices.size, self.nDim))
        for direction, exponent in enumerate(((1, 0), (0, 1))):
            derivative_selector = np.zeros(basis_size)
            derivative_selector[self.rkpm_exponents.index(exponent)] = 1.0
            implicit_row = derivative_selector @ moment_inverse
            implicit_gradient[:, direction] = (
                particle_volume*weight*(p @ implicit_row))
        return shape, gradient, hessian, implicit_gradient, condition_number

    def compute_rkpm_shape_functions(self):
        """Generate standard RKPM shapes at every particle location."""
        self.rkpm_exponents = self._monomial_exponents(self.N_order)
        tree = scipy.spatial.cKDTree(self.nodes)
        self.rkpm_supports = []
        self.rkpm_shape = []
        self.rkpm_gradient = []
        self.rkpm_hessian = []
        self.rkpm_implicit_gradient = []
        self.rkpm_moment_condition = np.zeros(self.num_nodes)
        partition_error = 0.0
        linear_error = 0.0
        gradient_error = 0.0
        implicit_gradient_error = 0.0
        implicit_constant_gradient_error = 0.0
        constant_hessian_error = 0.0
        linear_hessian_error = 0.0
        hessian_symmetry_error = 0.0
        identity = np.eye(self.nDim)
        query_radius = self.horizon
        if self.kernel_geometry == 'tensor-product':
            query_radius *= np.sqrt(self.nDim)
        for node, evaluation_point in enumerate(self.nodes):
            support_indices = np.asarray(
                tree.query_ball_point(evaluation_point, query_radius*(1+1e-12)),
                dtype=int)
            relative_position = self.nodes[support_indices] - evaluation_point
            kernel = self._kernel_with_derivatives(relative_position)[0]
            support_indices = support_indices[kernel > 1e-14]
            shape, gradient, hessian, implicit_gradient, condition_number = (
                self._rkpm_shape_at(evaluation_point, support_indices))
            self.rkpm_supports.append(support_indices)
            self.rkpm_shape.append(shape)
            self.rkpm_gradient.append(gradient)
            self.rkpm_hessian.append(hessian)
            self.rkpm_implicit_gradient.append(implicit_gradient)
            self.rkpm_moment_condition[node] = condition_number
            partition_error = max(partition_error, abs(np.sum(shape)-1.0))
            reproduced_position = shape @ self.nodes[support_indices]
            linear_error = max(linear_error, np.max(np.abs(reproduced_position-evaluation_point)))
            reproduced_gradient = self.nodes[support_indices].T @ gradient
            gradient_error = max(gradient_error, np.max(np.abs(reproduced_gradient-identity)))
            reproduced_implicit_gradient = (
                self.nodes[support_indices].T @ implicit_gradient)
            implicit_gradient_error = max(
                implicit_gradient_error,
                np.max(np.abs(reproduced_implicit_gradient-identity)))
            implicit_constant_gradient_error = max(
                implicit_constant_gradient_error,
                np.max(np.abs(np.sum(implicit_gradient, axis=0))))
            constant_hessian_error = max(
                constant_hessian_error,
                np.max(np.abs(np.sum(hessian, axis=0))))
            reproduced_linear_hessian = np.einsum(
                'ia,ijk->ajk', self.nodes[support_indices], hessian)
            linear_hessian_error = max(
                linear_hessian_error,
                np.max(np.abs(reproduced_linear_hessian)))
            hessian_symmetry_error = max(
                hessian_symmetry_error,
                np.max(np.abs(hessian-hessian.transpose(0, 2, 1))))
        self.rkpm_partition_error = partition_error
        self.rkpm_linear_reproduction_error = linear_error
        self.rkpm_gradient_reproduction_error = gradient_error
        self.rkpm_implicit_gradient_reproduction_error = implicit_gradient_error
        self.rkpm_implicit_constant_gradient_error = implicit_constant_gradient_error
        self.rkpm_constant_hessian_reproduction_error = constant_hessian_error
        self.rkpm_linear_hessian_reproduction_error = linear_hessian_error
        self.rkpm_hessian_symmetry_error = hessian_symmetry_error

    @staticmethod
    def _clip_polygon_to_box(polygon, xmin, xmax, ymin, ymax):
        def clip(points, inside, intersection):
            if len(points) == 0:
                return points
            result = []
            previous = points[-1]
            previous_inside = inside(previous)
            for current in points:
                current_inside = inside(current)
                if current_inside:
                    if not previous_inside:
                        result.append(intersection(previous, current))
                    result.append(current)
                elif previous_inside:
                    result.append(intersection(previous, current))
                previous = current
                previous_inside = current_inside
            return result

        points = [np.asarray(point, dtype=float) for point in polygon]
        tiny = 1e-15
        points = clip(points, lambda p: p[0] >= xmin,
                      lambda a, b: a+(b-a)*((xmin-a[0])/(b[0]-a[0]+tiny)))
        points = clip(points, lambda p: p[0] <= xmax,
                      lambda a, b: a+(b-a)*((xmax-a[0])/(b[0]-a[0]+tiny)))
        points = clip(points, lambda p: p[1] >= ymin,
                      lambda a, b: a+(b-a)*((ymin-a[1])/(b[1]-a[1]+tiny)))
        points = clip(points, lambda p: p[1] <= ymax,
                      lambda a, b: a+(b-a)*((ymax-a[1])/(b[1]-a[1]+tiny)))
        return np.asarray(points)

    @staticmethod
    def _polygon_moments(polygon, center):
        """Area and normalized first/second moments about a particle."""
        if polygon.shape[0] < 3:
            return 0.0, np.zeros(2), np.zeros((2, 2))
        x = polygon[:, 0]
        y = polygon[:, 1]
        xn = np.roll(x, -1)
        yn = np.roll(y, -1)
        cross = x*yn-xn*y
        area = 0.5*np.sum(cross)
        if abs(area) < 1e-20:
            return 0.0, np.zeros(2), np.zeros((2, 2))
        if area < 0:
            cross = -cross
            area = -area
        mean_x = np.sum((x+xn)*cross)/(6*area)
        mean_y = np.sum((y+yn)*cross)/(6*area)
        mean_xx = np.sum((x*x+x*xn+xn*xn)*cross)/(12*area)
        mean_yy = np.sum((y*y+y*yn+yn*yn)*cross)/(12*area)
        mean_xy = np.sum((2*x*y+x*yn+xn*y+2*xn*yn)*cross)/(24*area)
        first = np.array([mean_x-center[0], mean_y-center[1]])
        second = np.empty((2, 2))
        second[0, 0] = mean_xx-2*center[0]*mean_x+center[0]**2
        second[1, 1] = mean_yy-2*center[1]*mean_y+center[1]**2
        second[0, 1] = mean_xy-center[0]*mean_y-center[1]*mean_x+center[0]*center[1]
        second[1, 0] = second[0, 1]
        return area, first, second

    def compute_nodal_integration_cells(self):
        """Create conforming Voronoi nodal cells clipped to the physical body."""
        xmin, xmax = -self.LxN, self.LxP
        ymin, ymax = -self.LyN, self.LyP
        tolerance = 1e-10*(self.dx+self.dy)
        self.integration_node_flag = (
            (self.nodes[:, 0] >= xmin-tolerance)
            & (self.nodes[:, 0] <= xmax+tolerance)
            & (self.nodes[:, 1] >= ymin-tolerance)
            & (self.nodes[:, 1] <= ymax+tolerance))
        self.integration_node_ind = np.where(self.integration_node_flag)[0]
        self.integration_volume = np.zeros(self.num_nodes)
        self.integration_first_moment = np.zeros((self.num_nodes, self.nDim))
        self.integration_second_moment = np.zeros((self.num_nodes, self.nDim, self.nDim))
        voronoi = Voronoi(self.nodes)
        for node in self.integration_node_ind:
            region = voronoi.regions[voronoi.point_region[node]]
            if len(region) > 0 and -1 not in region:
                polygon = self._clip_polygon_to_box(
                    voronoi.vertices[region], xmin, xmax, ymin, ymax)
            else:
                xa = max(xmin, self.nodes[node, 0]-self.dx/2)
                xb = min(xmax, self.nodes[node, 0]+self.dx/2)
                ya = max(ymin, self.nodes[node, 1]-self.dy/2)
                yb = min(ymax, self.nodes[node, 1]+self.dy/2)
                polygon = np.array([[xa, ya], [xb, ya], [xb, yb], [xa, yb]])
            area, first, second = self._polygon_moments(polygon, self.nodes[node])
            if area <= 0:
                raise ValueError(f'Invalid nodal integration cell at node {node}.')
            self.integration_volume[node] = area
            self.integration_first_moment[node] = first
            self.integration_second_moment[node] = second

    def _strain_displacement_matrices(self, gradient, hessian):
        support_size = gradient.shape[0]
        B = np.zeros((3, 2*support_size))
        B[0, 0::2] = gradient[:, 0]
        B[1, 1::2] = gradient[:, 1]
        B[2, 0::2] = gradient[:, 1]
        B[2, 1::2] = gradient[:, 0]
        B_gradient = np.zeros((self.nDim, 3, 2*support_size))
        for direction in range(self.nDim):
            B_gradient[direction, 0, 0::2] = hessian[:, 0, direction]
            B_gradient[direction, 1, 1::2] = hessian[:, 1, direction]
            B_gradient[direction, 2, 0::2] = hessian[:, 1, direction]
            B_gradient[direction, 2, 1::2] = hessian[:, 0, direction]
        return B, B_gradient

    def _stabilization_material_matrix(self):
        """Return the constitutive matrix used only by the Taylor terms."""
        return self.C_DEV_VOIGT

    def _global_strain_displacement_matrix(self):
        """Return the direct RKPM strain operator at every particle."""
        rows, columns, values = [], [], []
        for node, support in enumerate(self.rkpm_supports):
            gradient = self.rkpm_gradient[node]
            gx = gradient[:, 0]
            gy = gradient[:, 1]
            rows.extend(np.full(support.size, 3*node, dtype=int))
            columns.extend(2*support)
            values.extend(gx)
            rows.extend(np.full(support.size, 3*node+1, dtype=int))
            columns.extend(2*support+1)
            values.extend(gy)
            rows.extend(np.full(support.size, 3*node+2, dtype=int))
            columns.extend(2*support)
            values.extend(gy)
            rows.extend(np.full(support.size, 3*node+2, dtype=int))
            columns.extend(2*support+1)
            values.extend(gx)
        return coo_matrix(
            (values, (rows, columns)),
            shape=(3*self.num_nodes, 2*self.num_nodes)).tocsr()

    def _global_scalar_shape_matrix(self):
        """Return ``P`` with ``(P q)_I = sum_J Phi_J(x_I) q_J``."""
        rows, columns, values = [], [], []
        for node, support in enumerate(self.rkpm_supports):
            rows.extend(np.full(support.size, node, dtype=int))
            columns.extend(support)
            values.extend(self.rkpm_shape[node])
        return coo_matrix(
            (values, (rows, columns)),
            shape=(self.num_nodes, self.num_nodes)).tocsr()

    def _global_volumetric_strain_matrix(self):
        """Return ``D`` such that the nodal small-strain trace is ``D @ u``."""
        rows, columns, values = [], [], []
        for node, support in enumerate(self.rkpm_supports):
            gradient = self.rkpm_gradient[node]
            rows.extend(np.full(support.size, node, dtype=int))
            columns.extend(2*support)
            values.extend(gradient[:, 0])
            rows.extend(np.full(support.size, node, dtype=int))
            columns.extend(2*support+1)
            values.extend(gradient[:, 1])
        return coo_matrix(
            (values, (rows, columns)),
            shape=(self.num_nodes, 2*self.num_nodes)).tocsr()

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
        if not np.isfinite(bulk) or bulk <= 0.0:
            raise ValueError(
                'Pressure projection requires a positive finite bulk modulus.')

        shape_operator = self._global_scalar_shape_matrix()
        divergence_operator = self._global_volumetric_strain_matrix()
        fluctuation_operator = (
            eye(self.num_nodes, format='csr')-shape_operator)
        pressure_operator = bulk*(fluctuation_operator @ divergence_operator)

        h_squared = np.zeros(self.num_nodes)
        h_squared[self.integration_node_ind] = (
            self.integration_volume[self.integration_node_ind])
        tau = self.pressure_projection_scale*h_squared/bulk
        weights = tau*self.integration_volume
        stiffness = pressure_operator.T @ diags(weights) @ pressure_operator

        self.pressure_projection_operator = pressure_operator.tocsr()
        self.pressure_projection_tau = tau
        return stiffness.tocsr()

    def _global_implicit_gradient_matrix(self, direction):
        """Return the diffuse/implicit RKPM derivative operator."""
        rows, columns, values = [], [], []
        for node, support in enumerate(self.rkpm_supports):
            rows.extend(np.full(support.size, node, dtype=int))
            columns.extend(support)
            values.extend(self.rkpm_implicit_gradient[node][:, direction])
        return coo_matrix(
            (values, (rows, columns)),
            shape=(self.num_nodes, self.num_nodes)).tocsr()

    def _implicit_stabilization_stiffness(self, material):
        """Assemble NSNI Taylor terms with two-stage implicit gradients.

        The implicit operator first evaluates ``u_,a`` at all particles.  The
        ordinary RKPM strain operator is then applied to that nodal derivative
        field, giving ``epsilon(hat(u_,a)) = B H_a u``.  This is the standard
        implicit-gradient construction and does not differentiate the kernel
        or the moment-matrix inverse a second time.
        """
        size = self.num_nodes*self.nDim
        strain_operator = self._global_strain_displacement_matrix()
        component_identity = eye(self.nDim, format='csr')
        implicit_strain_gradient = []
        for direction in range(self.nDim):
            scalar_gradient = self._global_implicit_gradient_matrix(direction)
            vector_gradient = kron(
                scalar_gradient, component_identity, format='csr')
            implicit_strain_gradient.append(strain_operator @ vector_gradient)

        stabilization = coo_matrix((size, size)).tocsr()
        volume = self.integration_volume
        material_sparse = coo_matrix(material)
        for a in range(self.nDim):
            # Standard NSNI uses only M_Lx and M_Ly, the diagonal second
            # moments of the nodal domain about particle L (Eq. 64).  It does
            # not retain the first-moment cross terms used by the older
            # explicit full Taylor expansion.
            second_weight = volume*self.integration_second_moment[:, a, a]
            second_material = kron(
                diags(second_weight), material_sparse, format='csr')
            stabilization = stabilization + (
                implicit_strain_gradient[a].T
                @ second_material
                @ implicit_strain_gradient[a])
        return stabilization.tocsr()

    def assemble_system(self):
        """Assemble DNI, deviatoric NSNI, and linear pressure projection."""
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
        stabilization_material = self._stabilization_material_matrix()

        rows, columns, values = [], [], []
        external_force = np.zeros(self.num_nodes*self.nDim)
        for node in self.integration_node_ind:
            support = self.rkpm_supports[node]
            shape = self.rkpm_shape[node]
            gradient = self.rkpm_gradient[node]
            hessian = self.rkpm_hessian[node]
            volume = self.integration_volume[node]
            B, B_gradient = self._strain_displacement_matrices(gradient, hessian)
            local_stiffness = volume*(B.T @ self.C_MAT_VOIGT @ B)
            if self.gradient_mode == 'explicit':
                first_moment = self.integration_first_moment[node]
                second_moment = self.integration_second_moment[node]
                stabilization = np.zeros_like(local_stiffness)
                for a in range(self.nDim):
                    stabilization += first_moment[a]*(
                        B_gradient[a].T @ stabilization_material @ B
                        + B.T @ stabilization_material @ B_gradient[a])
                    for b in range(self.nDim):
                        stabilization += second_moment[a, b]*(
                            B_gradient[a].T @ stabilization_material @ B_gradient[b])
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
        if self.gradient_mode == 'implicit' and self.stabilization_scale > 0.0:
            self.stiffness = self.stiffness + self.stabilization_scale*(
                self._implicit_stabilization_stiffness(stabilization_material))
        self.pressure_projection_stiffness = coo_matrix(
            (size, size)).tocsr()
        self.pressure_projection_operator = coo_matrix(
            (self.num_nodes, size)).tocsr()
        self.pressure_projection_tau = np.zeros(self.num_nodes)
        if (self.use_linearized_model
                and self.pressure_projection_scale > 0.0):
            self.pressure_projection_stiffness = (
                self._pressure_projection_stabilization_stiffness(bulk))
            self.stiffness = (
                self.stiffness+self.pressure_projection_stiffness)
        self.stiffness = 0.5*(self.stiffness+self.stiffness.T)
        self.external_force = external_force

    def setup_problem(self):
        self.create_grid()
        self.initialize_nodal_data()
        self.calculate_volumes_by_voronoi()
        self.set_bc()
        self.find_neighbors()
        self.initialize_bond_data()
        self.evaluate_influence_state()
        self.set_exact_sol_and_body_forces()
        self.compute_nodal_integration_cells()
        self.compute_rkpm_shape_functions()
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
        """Solve with exact RKPM boundary constraints and ghost elimination."""
        all_dofs = np.arange(self.num_nodes*self.nDim)
        ghost_nodes = np.where(~self.integration_node_flag)[0]
        fixed = np.empty(2*ghost_nodes.size, dtype=int)
        fixed[0::2] = 2*ghost_nodes
        fixed[1::2] = 2*ghost_nodes+1
        free = np.setdiff1d(all_dofs, fixed, assume_unique=True)
        prescribed = self.disp_ex.ravel()[fixed]

        constraint_rows = []
        constraint_columns = []
        constraint_values = []
        constraint_rhs = []
        row = 0
        for node in self.integration_node_ind:
            support = self.rkpm_supports[node]
            shape = self.rkpm_shape[node]
            for component in range(self.nDim):
                if self.essential_bc_flag[node, component]:
                    constraint_rows.extend(np.full(support.size, row, dtype=int))
                    constraint_columns.extend(2*support+component)
                    constraint_values.extend(shape)
                    constraint_rhs.append(self.disp_ex[node, component])
                    row += 1
        constraint = coo_matrix(
            (constraint_values, (constraint_rows, constraint_columns)),
            shape=(row, self.num_nodes*self.nDim)).tocsr()
        constraint_rhs = np.asarray(constraint_rhs)

        force_rhs = self.external_force[free]-self.stiffness[free][:, fixed] @ prescribed
        constraint_free = constraint[:, free]
        constrained_rhs = constraint_rhs-constraint[:, fixed] @ prescribed
        print('Residual before solve: %e' % np.linalg.norm(force_rhs))
        if constraint.shape[0] > 0:
            saddle_matrix = bmat([
                [self.stiffness[free][:, free], constraint_free.T],
                [constraint_free, None]], format='csr')
            saddle_rhs = np.concatenate((force_rhs, constrained_rhs))
            solution = spsolve(saddle_matrix, saddle_rhs)
            free_solution = solution[:free.size]
            self.boundary_multipliers = solution[free.size:]
        else:
            free_solution = spsolve(self.stiffness[free][:, free], force_rhs)
            self.boundary_multipliers = np.zeros(0)

        coefficient_vector = np.zeros(self.num_nodes*self.nDim)
        coefficient_vector[fixed] = prescribed
        coefficient_vector[free] = free_solution
        self.disp = coefficient_vector.reshape(self.num_nodes, self.nDim)
        self.disp_coeff = self.disp.copy()
        equilibrium_residual = self.stiffness @ coefficient_vector-self.external_force
        if constraint.shape[0] > 0:
            equilibrium_residual += constraint.T @ self.boundary_multipliers
        constraint_residual = constraint @ coefficient_vector-constraint_rhs
        self.residual_norm = np.sqrt(
            np.linalg.norm(equilibrium_residual[free])**2
            + np.linalg.norm(constraint_residual)**2)
        self.relative_residual_norm = self.residual_norm/max(np.linalg.norm(force_rhs), 1.0)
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

        all_dofs = np.arange(self.num_nodes*self.nDim)
        ghost_nodes = np.where(~self.integration_node_flag)[0]
        fixed = np.empty(2*ghost_nodes.size, dtype=int)
        fixed[0::2] = 2*ghost_nodes
        fixed[1::2] = 2*ghost_nodes+1
        free = np.setdiff1d(all_dofs, fixed, assume_unique=True)
        prescribed = self.disp_ex.ravel()[fixed]

        rows, columns, values, right_hand_side = [], [], [], []
        row = 0
        for node in self.integration_node_ind:
            support = self.rkpm_supports[node]
            shape = self.rkpm_shape[node]
            for component in range(self.nDim):
                if self.essential_bc_flag[node, component]:
                    rows.extend(np.full(support.size, row, dtype=int))
                    columns.extend(2*support+component)
                    values.extend(shape)
                    right_hand_side.append(self.disp_ex[node, component])
                    row += 1
        constraint = coo_matrix(
            (values, (rows, columns)),
            shape=(row, self.num_nodes*self.nDim)).tocsr()
        constraint_rhs = np.asarray(right_hand_side)

        stiffness_free = self.stiffness[free][:, free]
        force_rhs = self.external_force[free]-self.stiffness[free][:, fixed] @ prescribed
        constraint_free = constraint[:, free]
        constrained_rhs = constraint_rhs-constraint[:, fixed] @ prescribed
        penalty_stiffness = penalty_parameter*(constraint_free.T @ constraint_free)
        penalty_force = penalty_parameter*(constraint_free.T @ constrained_rhs)
        reduced_matrix = stiffness_free+penalty_stiffness
        reduced_rhs = force_rhs+penalty_force
        free_solution = spsolve(reduced_matrix, reduced_rhs)

        coefficient_vector = np.zeros(self.num_nodes*self.nDim)
        coefficient_vector[fixed] = prescribed
        coefficient_vector[free] = free_solution
        self.disp = coefficient_vector.reshape(self.num_nodes, self.nDim)
        self.disp_coeff = self.disp.copy()
        constraint_residual = constraint @ coefficient_vector-constraint_rhs
        equilibrium_residual = (
            self.stiffness @ coefficient_vector-self.external_force
            + penalty_parameter*(constraint.T @ constraint_residual))
        self.residual_norm = np.linalg.norm(equilibrium_residual[free])
        self.relative_residual_norm = self.residual_norm/max(
            np.linalg.norm(reduced_rhs), 1.0)
        self.penalty_constraint_error = np.max(np.abs(constraint_residual))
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
        all_dofs = np.arange(self.num_nodes*self.nDim)
        ghost_nodes = np.where(~self.integration_node_flag)[0]
        ghost_dofs = np.empty(self.nDim*ghost_nodes.size, dtype=int)
        for component in range(self.nDim):
            ghost_dofs[component::self.nDim] = self.nDim*ghost_nodes+component
        essential_dofs = np.flatnonzero(self.essential_bc_flag.ravel())
        fixed = np.union1d(ghost_dofs, essential_dofs)
        free = np.setdiff1d(all_dofs, fixed, assume_unique=True)
        prescribed = self.disp_ex.ravel()[fixed]

        force_rhs = self.external_force[free]-self.stiffness[free][:, fixed] @ prescribed
        free_solution = spsolve(self.stiffness[free][:, free], force_rhs)
        coefficient_vector = np.zeros(self.num_nodes*self.nDim)
        coefficient_vector[fixed] = prescribed
        coefficient_vector[free] = free_solution
        self.disp = coefficient_vector.reshape(self.num_nodes, self.nDim)
        self.disp_coeff = self.disp.copy()
        equilibrium_residual = self.stiffness @ coefficient_vector-self.external_force
        self.residual_norm = np.linalg.norm(equilibrium_residual[free])
        self.relative_residual_norm = self.residual_norm/max(
            np.linalg.norm(force_rhs), 1.0)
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
            coefficients = self.disp_coeff[support]
            self.disp_eval[node] = self.rkpm_shape[node] @ coefficients
            displacement_gradient = coefficients.T @ self.rkpm_gradient[node]
            self.disp_gradient_eval[node] = displacement_gradient
            strain = np.array([
                displacement_gradient[0, 0],
                displacement_gradient[1, 1],
                displacement_gradient[0, 1]+displacement_gradient[1, 0]])
            stress_voigt = self.C_MAT_VOIGT @ strain
            self.stress[node, 0, 0] = stress_voigt[0]
            self.stress[node, 1, 1] = stress_voigt[1]
            self.stress[node, 0, 1] = stress_voigt[2]
            self.stress[node, 1, 0] = stress_voigt[2]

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
        indices = self.integration_node_ind
        error = self.disp_ex[indices]-self.disp_eval[indices]
        volume = self.integration_volume[indices]
        self.L2_err_disp_absolute = np.sqrt(
            np.sum(np.sum(error*error, axis=1)*volume))
        self.L2_exact_disp = np.sqrt(
            np.sum(np.sum(self.disp_ex[indices]**2, axis=1)*volume))
        if not np.isfinite(self.L2_exact_disp) or self.L2_exact_disp <= 0.0:
            raise ValueError('The exact displacement L2 norm must be positive and finite.')
        self.L2_err_disp = self.L2_err_disp_absolute/self.L2_exact_disp
        self.write('Absolute L2-error in disp = %e\n' % self.L2_err_disp_absolute)
        self.write('Relative L2-error in disp = %e\n' % self.L2_err_disp)
        return self.L2_err_disp

    def eval_RMS_error_disp(self):
        indices = self.integration_node_ind
        error = self.disp_ex[indices]-self.disp_eval[indices]
        self.RMS_err_disp = np.sqrt(np.mean(error*error))
        self.write('RMS-error in disp = %e\n' % self.RMS_err_disp)
        return self.RMS_err_disp

    def eval_H1_error_disp(self):
        """Return the relative gradient-only H1 seminorm error.

        The full tensor-gradient error is integrated with the clipped Voronoi
        nodal-cell volumes used by assembly.  The former full H1 norm,
        containing both displacement and gradient terms, is retained as
        ``H1_full_err_disp`` for diagnostics.
        """
        if not hasattr(self, 'disp_gradient_ex'):
            raise ValueError(
                'Exact displacement gradients are unavailable for this problem.')
        indices = self.integration_node_ind
        volume = self.integration_volume[indices]
        displacement_error = self.disp_ex[indices]-self.disp_eval[indices]
        gradient_error = (
            self.disp_gradient_ex[indices]-self.disp_gradient_eval[indices])

        displacement_error_squared = np.sum(
            displacement_error*displacement_error, axis=1)
        exact_displacement_squared = np.sum(
            self.disp_ex[indices]*self.disp_ex[indices], axis=1)
        gradient_error_squared = np.sum(
            gradient_error*gradient_error, axis=(1, 2))
        exact_gradient_squared = np.sum(
            self.disp_gradient_ex[indices]*self.disp_gradient_ex[indices],
            axis=(1, 2))

        gradient_error_absolute = np.sqrt(
            np.sum(gradient_error_squared*volume))
        exact_gradient_norm = np.sqrt(
            np.sum(exact_gradient_squared*volume))
        self.H1_full_err_disp_absolute = np.sqrt(np.sum(
            (displacement_error_squared+gradient_error_squared)*volume))
        self.H1_full_exact_disp = np.sqrt(np.sum(
            (exact_displacement_squared+exact_gradient_squared)*volume))
        if (not np.isfinite(exact_gradient_norm)
                or exact_gradient_norm <= 0.0):
            raise ValueError(
                'The exact displacement H1 seminorm must be positive and finite.')
        if (not np.isfinite(self.H1_full_exact_disp)
                or self.H1_full_exact_disp <= 0.0):
            raise ValueError(
                'The exact displacement full H1 norm must be positive and finite.')

        self.H1_err_disp_absolute = gradient_error_absolute
        self.H1_exact_disp = exact_gradient_norm
        self.H1_err_disp = gradient_error_absolute/exact_gradient_norm
        # Backward-compatible explicit seminorm attributes.
        self.H1_seminorm_err_disp_absolute = self.H1_err_disp_absolute
        self.H1_exact_seminorm_disp = self.H1_exact_disp
        self.H1_seminorm_err_disp = self.H1_err_disp
        self.H1_full_err_disp = (
            self.H1_full_err_disp_absolute/self.H1_full_exact_disp)
        self.write('Relative gradient-only H1-error in disp = %e\n'
                   % self.H1_err_disp)
        self.write('Relative full H1-error in disp = %e\n'
                   % self.H1_full_err_disp)
        return self.H1_err_disp

    def save_data_to_file(self, folder_name):
        np.savetxt(folder_name+'/disp.txt', self.disp_eval)
        np.savetxt(folder_name+'/disp_coeff.txt', self.disp_coeff)
        np.savetxt(folder_name+'/nodes.txt', self.ref_pos)
        np.savetxt(folder_name+'/exact.txt', self.disp_ex)
        # stress tensor in Voigt form [s_xx, s_yy, s_xy] and the hydrostatic
        # pressure p = -(s_xx+s_yy+s_zz)/3 (plane strain: s_zz = nu*(s_xx+s_yy))
        stress_voigt = np.column_stack([
            self.stress[:, 0, 0], self.stress[:, 1, 1], self.stress[:, 0, 1]])
        np.savetxt(folder_name+'/stress.txt', stress_voigt)
        mean_stress = (1.0+self.poisson_ratio)*(
            self.stress[:, 0, 0]+self.stress[:, 1, 1])/3.0
        np.savetxt(folder_name+'/pressure.txt', -mean_stress)
        l2_error = self.eval_L2_error_disp()
        rms_error = self.eval_RMS_error_disp()
        h1_error = self.eval_H1_error_disp() if hasattr(
            self, 'disp_gradient_ex') else None
        with open(folder_name+'/L2_error_disp.txt', 'w') as output:
            output.write(str(l2_error))
        with open(folder_name+'/L2_error_disp_absolute.txt', 'w') as output:
            output.write(str(self.L2_err_disp_absolute))
        with open(folder_name+'/L2_exact_disp.txt', 'w') as output:
            output.write(str(self.L2_exact_disp))
        with open(folder_name+'/RMS_error_disp.txt', 'w') as output:
            output.write(str(rms_error))
        if h1_error is not None:
            np.savetxt(
                folder_name+'/disp_gradient.txt',
                self.disp_gradient_eval.reshape(self.num_nodes, -1))
            np.savetxt(
                folder_name+'/exact_gradient.txt',
                self.disp_gradient_ex.reshape(self.num_nodes, -1))
            with open(folder_name+'/H1_error_disp.txt', 'w') as output:
                output.write(str(h1_error))
            with open(folder_name+'/H1_error_disp_absolute.txt', 'w') as output:
                output.write(str(self.H1_err_disp_absolute))
            with open(folder_name+'/H1_exact_disp.txt', 'w') as output:
                output.write(str(self.H1_exact_disp))
            with open(folder_name+'/H1_full_error_disp.txt', 'w') as output:
                output.write(str(self.H1_full_err_disp))
            with open(folder_name+'/H1_full_error_disp_absolute.txt',
                      'w') as output:
                output.write(str(self.H1_full_err_disp_absolute))
            with open(folder_name+'/H1_full_exact_disp.txt', 'w') as output:
                output.write(str(self.H1_full_exact_disp))
            with open(folder_name+'/H1_seminorm_error_disp.txt', 'w') as output:
                output.write(str(self.H1_seminorm_err_disp))
            with open(folder_name+'/H1_seminorm_error_disp_absolute.txt',
                      'w') as output:
                output.write(str(self.H1_seminorm_err_disp_absolute))
            with open(folder_name+'/H1_exact_seminorm_disp.txt', 'w') as output:
                output.write(str(self.H1_exact_seminorm_disp))
        with open(folder_name+'/RKPM_diagnostics.txt', 'w') as output:
            for key, value in self.shape_function_diagnostics().items():
                output.write('%s = %.16e\n' % (key, value))
            output.write('relative_solver_residual = %.16e\n' % self.relative_residual_norm)
