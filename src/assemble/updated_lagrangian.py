"""Spatial RKPM residual and consistent updated-Lagrangian tangent.

Weak form (current configuration)
---------------------------------
Integration is performed at the centroid ``X_K`` of every nodal cell, using
the reference gradients ``G_I``, the spatial gradients ``g_I = G_I F^-1``
and the spatial test-function matrix ``A`` (rows ``g_I`` per DOF).  The
standard internal force is

.. math::

   f_{\\mathrm{int}} = \\sum_K \\omega_K J_K\\, A_K : \\sigma_K,

where ``sigma`` is the Cauchy stress.  The NSRKPMDEV Taylor correction reads

.. math::

   f^{\\mathrm{stab}} = \\sum_K \\gamma\\,\\omega_K J_K\\,
   M_K^{ab}\\, A^{\\mathrm{dev}}_{,a} : \\sigma^{\\mathrm{iso}}_{,b},

where ``M`` is the normalized second M_I about the integration point
(its first M_I vanishes by centering), ``A_dev`` the deviatoric
projection of the test-function derivative and ``sigma_iso`` the isochoric
Cauchy stress.  The stress grad_φ_I is

.. math::

   \\sigma_{,a} = -\\alpha_a\\,\\sigma
   + \\frac{1}{J}\\left( F_{,a} S F^T + F \\dot S_{,a} F^T
   + F S F_{,a}^T \\right), \\qquad
   \\alpha_a = \\operatorname{tr}\\left(F^{-1} F_{,a}\\right),

obtained by differentiating ``sigma = F S F^T / J``.

Linearization
-------------
The tangent is the full directional derivative of the residual.  For each
increment direction ``delta d`` the code computes ``delta F``,
``delta F_,a``, ``delta sigma``, ``delta A``, ``delta A_,a``,
``delta sigma_,a`` and the third-order material term
``d(D)/d(E) : delta E`` (central-difference), then contracts them with the
cell V_I; the tangent is assembled column by column, which keeps every
term analytic except the optional third-order one.

For F-bar, each integration point owns an overlapping, fixed-reference
dilatational domain and uses ``barJ_I=P_IC J_C`` in its volume energy
``V_I U(barJ_I)``.  The residual and tangent include the complete first and
second displacement derivatives through ``P`` without altering DEV Taylor.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.sparse import bsr_matrix, coo_matrix, csr_matrix

from approximation.meshfree.geometry import RkpmApproximationData
from core.model import ComputationalModel
from formulations.updated_lagrangian.kinematics import (
    deformation_kinematics,
    deviatoric,
    spatial_shape_kinematics,
)
from . import numba_punch
from . import taichi_updated_lagrangian
from core.tensor import strain_to_voigt, stress_from_voigt
from materials.updated_lagrangian import (
    UpdatedLagrangianNeoHookean,
    UpdatedLagrangianPunchNeoHookean,
)
from integration.quadrature import (
    resolve_quadrature,
    validate_quadrature_evaluation,
)
from .elasticity import assemble_model_body_force
from .fbar import (
    FBarDomainSet,
    FBarProjectionState,
    reconstruct_fbar_deformation_gradients,
)


ASSEMBLY_BACKENDS = ("python", "numba", "taichi_cpu")

AUTO_ASSEMBLY_THREADS = 0
"""Sentinel for ``assembly_threads``: use every CPU available to the process."""


def available_cpu_count() -> int:
    """Return the CPUs this process may actually use.

    ``os.cpu_count()`` ignores the scheduler and cgroup restrictions that
    apply to the current process, so an affinity query is preferred whenever
    the platform provides one.
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            available = len(os.sched_getaffinity(0))
        except OSError:  # pragma: no cover - platform-specific failure
            available = 0
        if available > 0:
            return available
    return max(1, int(os.cpu_count() or 1))


def resolve_assembly_threads(assembly_threads: int) -> int:
    """Turn an ``assembly_threads`` request into a concrete worker count.

    ``0`` selects every CPU available to the process; a positive value is
    honoured as-is.  Resolution happens once, at assembler construction, so
    the value handed to Taichi/Numba is always explicit.
    """
    requested = int(assembly_threads)
    if requested == AUTO_ASSEMBLY_THREADS:
        return available_cpu_count()
    if requested < 0:
        raise ValueError(
            "assembly_threads must be non-negative "
            "(0 selects all available CPUs)")
    return requested


@dataclass(frozen=True)
class SpatialAssemblyResult:
    """Equilibrium state assembled in the current configuration.

    ``tangent`` uses assembler-owned reusable BSR storage and remains valid
    until the next tangent assembly on the same assembler.  Call ``copy()``
    when a caller needs to retain multiple tangent states simultaneously.
    """

    residual: np.ndarray
    internal_force: np.ndarray
    tangent: bsr_matrix | csr_matrix | None
    minimum_jacobian: float
    strain_energy: float


class UpdatedLagrangianRKPMAssembler:
    r"""Two- or three-dimensional RKPM assembler for the spatial weak form.

    The standard term is

    ``sum_K omega_K J_K A_K:sigma_K``.

    The optional NSRKPMDEV correction is

    ``sum_K omega_K J_K M_K**ab A_dev_,a:sigma_iso_,b``.

    ``M`` must be the normalized second M_I about the integration point;
    the corresponding normalized first M_I is therefore zero.  This is the
    centering assumption used in the supplied updated-Lagrangian derivation.
    """

    def __init__(
            self,
            model: ComputationalModel,
            approximation: RkpmApproximationData,
            material: UpdatedLagrangianNeoHookean,
            stabilization_scale: float = 1.0,
            stabilization_mode: str = "isochoric",
            higher_tangent_step: float = 1.0e-6,
            fbar_domains: FBarDomainSet | None = None,
            assembly_backend: str = "auto",
            assembly_threads: int = 1,
            assembly_chunk_size: int = 64):
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if not isinstance(approximation, RkpmApproximationData):
            raise TypeError("approximation must be RkpmApproximationData")
        if model.integration_data is None:
            raise ValueError("model.integration_data is required for assembly")
        if model.dimension not in (2, 3):
            raise ValueError("model dimension must be 2 or 3")
        if stabilization_scale < 0.0:
            raise ValueError("stabilization_scale must be non-negative")
        if higher_tangent_step <= 0.0:
            raise ValueError("higher_tangent_step must be positive")
        if stabilization_mode not in ("none", "full", "isochoric"):
            raise ValueError("stabilization_mode must be none, full, or isochoric")
        if assembly_backend not in (
                "auto", "python", "numba", "taichi_cpu", "taichi_cuda"):
            raise ValueError(
                "assembly_backend must be auto, python, numba, taichi_cpu, "
                "or taichi_cuda")
        if assembly_threads < 0:
            raise ValueError(
                "assembly_threads must be non-negative "
                "(0 selects all available CPUs)")
        if assembly_chunk_size < 1:
            raise ValueError("assembly_chunk_size must be positive")
        if fbar_domains is not None and not isinstance(fbar_domains, FBarDomainSet):
            raise TypeError("fbar_domains must be an FBarDomainSet")
        if fbar_domains is not None and stabilization_mode == "full":
            raise ValueError(
                "F-bar requires none or isochoric DEV Taylor stabilization")
        quadrature = resolve_quadrature(model.nodes, model.integration_data)
        validate_quadrature_evaluation(approximation, quadrature)
        if fbar_domains is not None and not quadrature.is_nodal:
            raise ValueError(
                "F-bar requires nodal integration with one point per node")
        if (not quadrature.is_nodal
                and assembly_backend in ("numba", "taichi_cpu", "taichi_cuda")):
            raise ValueError(
                "the numba and Taichi assembly backends require nodal "
                "integration; use assembly_backend='python' for "
                "background-cell Gauss quadrature")
        if (not quadrature.is_nodal and stabilization_scale > 0.0
                and stabilization_mode != "none"):
            raise ValueError(
                "Taylor stabilization requires nodal integration; "
                "background-cell Gauss quadrature must use "
                "stabilization_scale=0 or stabilization_mode='none'")
        self.model = model
        self.quadrature = quadrature
        self.approximation = approximation
        self.supports = [
            np.asarray(item, dtype=int) for item in approximation.supports]
        self.gradients = [
            np.asarray(item, dtype=float) for item in approximation.gradients]
        self.hessians = [
            np.asarray(item, dtype=float) for item in approximation.hessians]
        self.integration_volume = quadrature.weights.copy()
        self.centered_second_moment = quadrature.second_moments.copy()
        self.material = material
        self.fbar_domains = fbar_domains
        self.stabilization_scale = float(stabilization_scale)
        self.stabilization_mode = stabilization_mode
        self.higher_tangent_step = float(higher_tangent_step)
        self.dimension = model.dimension
        self.assembly_backend = assembly_backend
        self.assembly_threads = resolve_assembly_threads(assembly_threads)
        self.assembly_chunk_size = int(assembly_chunk_size)
        self.num_nodes = model.number_of_nodes
        self.num_points = quadrature.point_count
        self.num_dofs = self.dimension*self.num_nodes
        self.integration_indices = quadrature.active.copy()
        if self.fbar_domains is not None:
            if self.fbar_domains.number_of_domains != self.num_points:
                raise ValueError(
                    "F-bar must contain one domain per integration point")
            if not np.array_equal(
                    np.sort(self.integration_indices), np.arange(self.num_points)):
                raise ValueError(
                    "F-bar currently requires one active integration point per node")
            for domain in self.fbar_domains.domains:
                sources = domain.source_point_ids
                expected_volume = float(np.sum(self.integration_volume[sources]))
                if not np.isclose(
                        domain.reference_volume, expected_volume,
                        rtol=1.0e-13, atol=1.0e-14):
                    raise ValueError(
                        f"F-bar domain {domain.target_point_id} volume does not "
                        "match the assembler integration weights")
                expected_weights = self.integration_volume[sources]/expected_volume
                if not np.allclose(
                        domain.weights, expected_weights,
                        rtol=1.0e-13, atol=1.0e-14):
                    raise ValueError(
                        f"F-bar domain {domain.target_point_id} weights are not "
                        "reference-volume weights")
            try:
                self.material.volumetric_response(1.0)
            except (AttributeError, NotImplementedError) as error:
                raise TypeError(
                    "F-bar requires an additive material volumetric_response") from error
        self._validate_geometry()
        self.model_external_force = assemble_model_body_force(
            model, approximation, quadrature)
        self.dof_I = tuple(
            self._local_dofs(support) for support in self.supports)
        self._build_fbar_supports()
        self._build_block_sparsity()
        self._configure_compiled_backend()

    def _configure_compiled_backend(self) -> None:
        if self.fbar_domains is not None:
            if self.assembly_backend not in ("auto", "python"):
                raise ValueError(
                    "nonlocal volumetric projection currently requires the "
                    "python assembly backend")
            self.use_compiled_assembly = False
            self.assembly_backend_used = "python"
            return
        common_compiled_geometry = (
            self.quadrature.is_nodal
            and self.dimension == 3
            and np.array_equal(
                self.integration_indices, np.arange(self.num_nodes)))
        numba_supported = (
            common_compiled_geometry
            and isinstance(self.material, UpdatedLagrangianPunchNeoHookean))
        taichi_supported = (
            common_compiled_geometry
            and isinstance(self.material, UpdatedLagrangianNeoHookean))
        if self.assembly_backend == "numba" and not numba_punch.AVAILABLE:
            raise ImportError(
                "the numba assembly backend requires the optional 'numba' package")
        if self.assembly_backend == "numba" and not numba_supported:
            raise ValueError(
                "the numba backend currently supports only the 3-D punch material")
        if self.assembly_backend in ("taichi_cpu", "taichi_cuda"):
            if not taichi_supported:
                raise ValueError(
                    "the Taichi backend requires a 3-D updated-Lagrangian "
                    "Neo-Hookean model with one integration point per node")
            if not taichi_updated_lagrangian.AVAILABLE:
                raise ImportError(
                    "the selected Taichi assembly backend requires the optional "
                    "'taichi' package")
            self._build_packed_assembly_data()
            self._taichi_backend = (
                taichi_updated_lagrangian.TaichiUpdatedLagrangianBackend(
                    "cpu" if self.assembly_backend == "taichi_cpu" else "cuda",
                    self,
                )
            )
            self.use_compiled_assembly = False
            self.assembly_backend_used = self.assembly_backend
            return
        self.use_compiled_assembly = (
            numba_supported and numba_punch.AVAILABLE
            and self.assembly_backend != "python")
        self.assembly_backend_used = (
            "numba" if self.use_compiled_assembly else "python")
        if not self.use_compiled_assembly:
            return

        self.assembly_threads = numba_punch.set_num_threads(
            self.assembly_threads)
        self._build_packed_assembly_data()

    def _build_fbar_supports(self) -> None:
        """Cache every target domain's RKPM support union and global DOF map."""
        if self.fbar_domains is None:
            self.fbar_supports = ()
            self.fbar_dofs = ()
            self.fbar_local_support_positions = ()
            return
        patch_supports = []
        patch_dofs = []
        patch_positions = []
        for domain in self.fbar_domains.domains:
            support = np.unique(np.concatenate([
                self.supports[ip] for ip in domain.source_point_ids]))
            positions = {int(node): index for index, node in enumerate(support)}
            patch_supports.append(support)
            patch_dofs.append(self._local_dofs(support))
            patch_positions.append(tuple(np.asarray(
                [positions[int(node)] for node in self.supports[ip]], dtype=int)
                for ip in domain.source_point_ids))
        self.fbar_supports = tuple(patch_supports)
        self.fbar_dofs = tuple(patch_dofs)
        self.fbar_local_support_positions = tuple(patch_positions)

    @property
    def available_assembly_backends(self) -> tuple[str, ...]:
        """Return the stable backend names accepted by the public API."""
        return ASSEMBLY_BACKENDS

    def _build_packed_assembly_data(self) -> None:
        """Build contiguous support arrays shared by compiled backends."""
        self.support_sizes = np.asarray(
            [support.size for support in self.supports], dtype=np.int64)
        maximum_support = int(np.max(self.support_sizes))
        self.packed_supports = np.full(
            (self.num_points, maximum_support), -1, dtype=np.int64)
        self.packed_gradients = np.zeros(
            (self.num_points, maximum_support, 3), dtype=float)
        self.packed_hessians = np.zeros(
            (self.num_points, maximum_support, 3, 3), dtype=float)
        for point, support in enumerate(self.supports):
            size = support.size
            self.packed_supports[point, :size] = support
            self.packed_gradients[point, :size] = self.gradients[point]
            self.packed_hessians[point, :size] = self.hessians[point]
        self.packed_supports = np.ascontiguousarray(self.packed_supports)
        self.packed_gradients = np.ascontiguousarray(self.packed_gradients)
        self.packed_hessians = np.ascontiguousarray(self.packed_hessians)

    def _build_block_sparsity(self) -> None:
        """Precompute the block graph and every cell-to-BSR scatter index.

        RKPM shape-function supports are fixed throughout the nonlinear solve,
        so the tangent sparsity pattern never changes.  Store one block for
        each interacting particle pair (3-by-3 in the punch problem) and map
        every local block to its final BSR data position once at construction.
        Subsequent assemblies only zero and update ``self._tangent_data``.
        """
        block_counts = np.fromiter(
            (support.size*support.size for support in self.supports),
            dtype=np.int64, count=self.num_points)
        self.local_block_offsets = np.empty(self.num_points+1, dtype=np.int64)
        self.local_block_offsets[0] = 0
        np.cumsum(block_counts, out=self.local_block_offsets[1:])
        total_blocks = int(self.local_block_offsets[-1])
        block_rows = np.empty(total_blocks, dtype=np.int64)
        block_columns = np.empty(total_blocks, dtype=np.int64)
        for point, support in enumerate(self.supports):
            start = self.local_block_offsets[point]
            stop = self.local_block_offsets[point+1]
            block_rows[start:stop] = np.repeat(support, support.size)
            block_columns[start:stop] = np.tile(support, support.size)

        graph = coo_matrix(
            (np.ones(total_blocks, dtype=np.int8),
             (block_rows, block_columns)),
            shape=(self.num_nodes, self.num_nodes)).tocsr()
        graph.sort_indices()
        self.block_indptr = np.asarray(graph.indptr, dtype=np.int64)
        self.block_indices = np.asarray(graph.indices, dtype=np.int64)
        self.local_block_positions = np.empty(total_blocks, dtype=np.int64)
        for point, support in enumerate(self.supports):
            start = self.local_block_offsets[point]
            cursor = start
            for row in support:
                row_start = self.block_indptr[row]
                row_stop = self.block_indptr[row+1]
                row_columns = self.block_indices[row_start:row_stop]
                positions = np.searchsorted(row_columns, support)
                if (np.any(positions >= row_columns.size)
                        or np.any(row_columns[positions] != support)):
                    raise RuntimeError("failed to map a local block into BSR sparsity")
                next_cursor = cursor+support.size
                self.local_block_positions[cursor:next_cursor] = (
                    row_start+positions)
                cursor = next_cursor
            if cursor != self.local_block_offsets[point+1]:
                raise RuntimeError("invalid local block offset")

        self._tangent_data = np.zeros(
            (self.block_indices.size, self.dimension, self.dimension),
            dtype=float)
        self._tangent_bsr = bsr_matrix(
            (self._tangent_data, self.block_indices, self.block_indptr),
            shape=(self.num_dofs, self.num_dofs))

    def _validate_geometry(self) -> None:
        if len(self.supports) != self.num_points:
            raise ValueError(
                "approximation must have one evaluation per integration point")
        if (len(self.gradients) != self.num_points
                or len(self.hessians) != self.num_points):
            raise ValueError("support, grad_φ_I and Hessian lists must have equal length")
        if self.integration_volume.shape != (self.num_points,):
            raise ValueError("integration_volume has an invalid shape")
        expected_moment = (self.num_points, self.dimension, self.dimension)
        if self.centered_second_moment.shape != expected_moment:
            raise ValueError("centered_second_moment has an invalid shape")
        for point in self.integration_indices:
            support_size = self.supports[point].size
            if self.gradients[point].shape != (support_size, self.dimension):
                raise ValueError(f"invalid grad_φ_I shape at point {point}")
            if self.hessians[point].shape != (
                    support_size, self.dimension, self.dimension):
                raise ValueError(f"invalid Hessian shape at point {point}")
            if self.integration_volume[point] <= 0.0:
                raise ValueError(f"non-positive integration V_I at point {point}")
            M_I = self.centered_second_moment[point]
            if not np.allclose(M_I, M_I.T, atol=1.0e-13):
                raise ValueError(f"second M_I is not symmetric at point {point}")
            if np.min(np.linalg.eigvalsh(M_I)) < -1.0e-12:
                raise ValueError(f"second M_I is not positive semidefinite at point {point}")

    def assemble(
            self, displacement_coefficients: np.ndarray,
            external_force: np.ndarray | None = None,
            need_tangent: bool = True) -> SpatialAssemblyResult:
        """Assemble through the selected numerical backend."""
        if self.assembly_backend_used in ("taichi_cpu", "taichi_cuda"):
            u = np.ascontiguousarray(displacement_coefficients, dtype=float)
            if u.shape != (self.num_nodes, self.dimension):
                raise ValueError(
                    f"displacement u must have shape "
                    f"({self.num_nodes}, {self.dimension})")
            if external_force is None:
                f_ext = self.model_external_force
            else:
                f_add = np.asarray(external_force, dtype=float)
                if f_add.shape != (self.num_dofs,):
                    raise ValueError("external force has an invalid shape")
                f_ext = self.model_external_force+f_add
            return self._taichi_backend.assemble(u, f_ext, need_tangent)
        return self._assemble_reference(
            displacement_coefficients, external_force, need_tangent)

    def _assemble_reference(
            self, displacement_coefficients: np.ndarray,
            external_force: np.ndarray | None = None,
            need_tangent: bool = True) -> SpatialAssemblyResult:
        u = np.asarray(displacement_coefficients, dtype=float)
        if u.shape != (self.num_nodes, self.dimension):
            raise ValueError(
                f"displacement u must have shape "
                f"({self.num_nodes}, {self.dimension})")
        if external_force is None:
            f_ext = self.model_external_force
        else:
            f_add = np.asarray(external_force, dtype=float)
            if f_add.shape != (self.num_dofs,):
                raise ValueError("external force has an invalid shape")
            f_ext = self.model_external_force+f_add

        if self.use_compiled_assembly:
            return self._assemble_compiled_punch(
                np.ascontiguousarray(u), f_ext,
                need_tangent)
        f_int = np.zeros(self.num_dofs)
        if need_tangent:
            self._tangent_data.fill(0.0)
        J_min = np.inf
        W = 0.0

        for ip in self.integration_indices:
            support = self.supports[ip]
            u_I = u[support]
            grad_φ_I = self.gradients[ip]
            hess_φ_I = self.hessians[ip]
            V_I = self.integration_volume[ip]
            M_I = self.centered_second_moment[ip]
            f_I, K_I, J, W_I = self._point_response(
                u_I, grad_φ_I, hess_φ_I, V_I, M_I,
                need_tangent)
            dof_I = self.dof_I[ip]
            f_int[dof_I] += f_I
            J_min = min(J_min, J)
            W += V_I*W_I
            if need_tangent:
                support_size = support.size
                local_blocks = K_I.reshape(
                    support_size, self.dimension,
                    support_size, self.dimension).transpose(0, 2, 1, 3)
                start = self.local_block_offsets[ip]
                stop = self.local_block_offsets[ip+1]
                np.add.at(
                    self._tangent_data,
                    self.local_block_positions[start:stop],
                    local_blocks.reshape(-1, self.dimension, self.dimension))

        nonlocal_tangent = None
        if self.fbar_domains is not None:
            fbar_force, nonlocal_tangent, fbar_energy = (
                self._assemble_fbar_volume(u, need_tangent=need_tangent))
            f_int += fbar_force
            W += fbar_energy
        K_T = None
        if need_tangent:
            K_T = self._tangent_bsr
            if nonlocal_tangent is not None:
                K_T = (K_T.tocsr()+nonlocal_tangent).tocsr()
        return SpatialAssemblyResult(
            residual=f_int-f_ext,
            internal_force=f_int,
            tangent=K_T,
            minimum_jacobian=float(J_min),
            strain_energy=float(W),
        )

    def _assemble_fbar_volume(self, u, need_tangent):
        r"""Assemble overlapping-domain F-bar volume energy and derivatives.

        For every target integration point ``I``, ``barJ_I=P_IC J_C`` and

        ``R_I = V_I U'(barJ_I) bar_g_I``,

        ``K_I = V_I [U'' outer(bar_g_I,bar_g_I) + U' bar_H_I]``.

        The fixed reference-volume projection is fully differentiated, so
        each target couples the union of the RKPM supports of its source-cell
        domain.  Existing DEV Taylor terms remain outside this method.
        """
        force = np.zeros(self.num_dofs)
        tangent_rows = []
        tangent_columns = []
        tangent_values = []
        energy = 0.0

        # Pass A: raw direct-NSRKPM kinematics for every source cell.  These
        # quantities are shared by several overlapping target domains.
        # J_C = det(F_C), and a_CA = Grad(phi_A)^T F_C^-1 satisfies
        # delta(J_C) = J_C a_CA . delta(u_A).
        source_states = [None]*self.num_points
        for source in self.integration_indices:
            support = self.supports[source]
            F, _ = deformation_kinematics(
                u[support], self.gradients[source], self.hessians[source])
            J = float(np.linalg.det(F))
            if not np.isfinite(J) or J <= 0.0:
                raise ValueError(
                    f"integration point {source} has non-positive deformation "
                    f"Jacobian; J={J}")
            F_inv = np.linalg.inv(F)
            # Row A is a_CA^T = Grad(Phi_A)^T F_C^-1.
            a = self.gradients[source] @ F_inv[
                :self.dimension, :self.dimension]
            source_states[source] = (J, a)

        for target, domain in enumerate(self.fbar_domains.domains):
            support_union = self.fbar_supports[target]
            dofs = self.fbar_dofs[target]
            local_positions = self.fbar_local_support_positions[target]
            support_count = support_union.size
            bar_g_blocks = np.zeros((support_count, self.dimension))
            bar_H = (np.zeros((self.dimension*support_count,)*2)
                     if need_tangent else None)
            bar_J = 0.0
            for local_source, (source, weight) in enumerate(zip(
                    domain.source_point_ids, domain.weights)):
                J, a = source_states[source]
                positions = local_positions[local_source]
                # barJ_I = sum_C P_IC J_C,
                # bar_g_IA = d(barJ_I)/d(u_A) = sum_C P_IC J_C a_CA.
                bar_g_blocks[positions] += weight*J*a
                bar_J += weight*J
                if not need_tangent:
                    continue
                for local_a, position_a in enumerate(positions):
                    row = slice(
                        self.dimension*position_a,
                        self.dimension*(position_a+1))
                    for local_b, position_b in enumerate(positions):
                        column = slice(
                            self.dimension*position_b,
                            self.dimension*(position_b+1))
                        # bar_H_IAB = d2(barJ_I)/(du_A du_B).
                        bar_H[row, column] += weight*J*(
                            np.outer(a[local_a], a[local_b])
                            - np.outer(a[local_b], a[local_a]))
            if not np.isfinite(bar_J) or bar_J <= 0.0:
                raise ValueError(
                    f"F-bar domain {target} has non-positive projected "
                    f"Jacobian; barJ={bar_J}")
            response = self.material.volumetric_response(bar_J)
            target_volume = self.integration_volume[target]
            bar_g = bar_g_blocks.reshape(-1)
            # Pi_vol,I = V_I U(barJ_I), hence
            # R_vol,I = V_I U'(barJ_I) bar_g_I.
            force[dofs] += target_volume*response.pressure*bar_g
            energy += target_volume*response.energy
            if not need_tangent:
                continue
            # K_vol,I = V_I[U'' bar_g (x) bar_g + U' bar_H].
            K_domain = target_volume*(
                response.tangent*np.outer(bar_g, bar_g)
                + response.pressure*bar_H)
            tangent_rows.append(np.repeat(dofs, dofs.size))
            tangent_columns.append(np.tile(dofs, dofs.size))
            tangent_values.append(K_domain.reshape(-1))

        tangent = None
        if need_tangent:
            tangent = coo_matrix((
                np.concatenate(tangent_values),
                (np.concatenate(tangent_rows),
                 np.concatenate(tangent_columns))),
                shape=(self.num_dofs, self.num_dofs)).tocsr()
        return force, tangent, float(energy)

    def evaluate_fbar_state(self, displacement_coefficients) -> FBarProjectionState:
        """Recover raw/projected J and tension-positive volume pressures."""
        if self.fbar_domains is None:
            raise ValueError("F-bar is not enabled on this assembler")
        u = np.asarray(displacement_coefficients, dtype=float)
        if u.shape != (self.num_nodes, self.dimension):
            raise ValueError(
                f"displacement u must have shape "
                f"({self.num_nodes}, {self.dimension})")
        raw_jacobian = np.empty(self.num_points)
        raw_deformation = np.empty((self.num_points, 3, 3))
        for ip in self.integration_indices:
            support = self.supports[ip]
            F, _ = deformation_kinematics(
                u[support], self.gradients[ip], self.hessians[ip])
            raw_deformation[ip] = F
            raw_jacobian[ip] = np.linalg.det(F)
        if np.any(~np.isfinite(raw_jacobian)) or np.any(raw_jacobian <= 0.0):
            invalid = int(np.flatnonzero(
                (~np.isfinite(raw_jacobian)) | (raw_jacobian <= 0.0))[0])
            raise ValueError(
                f"integration point {invalid} has non-positive deformation "
                f"Jacobian; J={raw_jacobian[invalid]}")
        projected_jacobian = self.fbar_domains.project(raw_jacobian)
        raw_pressure = np.array([
            self.material.volumetric_response(J).pressure
            for J in raw_jacobian])
        projected_pressure = np.array([
            self.material.volumetric_response(J).pressure
            for J in projected_jacobian])
        effective_pressure = self.fbar_domains.effective_source_values(
            projected_pressure, self.integration_volume,
            self.integration_volume)
        projected_deformation = reconstruct_fbar_deformation_gradients(
            raw_deformation, raw_jacobian, projected_jacobian,
            self.dimension)
        return FBarProjectionState(
            raw_jacobian=raw_jacobian,
            projected_jacobian=projected_jacobian,
            raw_pressure=raw_pressure,
            projected_pressure=projected_pressure,
            effective_pressure=effective_pressure,
            raw_deformation_gradient=raw_deformation,
            projected_deformation_gradient=projected_deformation,
            domain_size=self.fbar_domains.domain_sizes,
            domain_volume=self.fbar_domains.domain_volumes,
        )

    def _assemble_compiled_punch(
            self, u, f_ext, need_tangent):
        """Evaluate point chunks in parallel, then reduce without races."""
        f_int = np.zeros(self.num_dofs)
        if need_tangent:
            self._tangent_data.fill(0.0)
        J_min = np.inf
        W = 0.0
        channel = {
            "none": 0,
            "full": 1,
            "isochoric": 2,
        }[self.stabilization_mode]
        K_empty = np.empty((1, 1, 1))
        for start in range(0, self.num_points, self.assembly_chunk_size):
            stop = min(self.num_points, start+self.assembly_chunk_size)
            common = (
                u, self.packed_supports, self.support_sizes,
                self.packed_gradients, self.packed_hessians,
                self.integration_volume, self.centered_second_moment,
                self.material.shear_modulus, self.material.lame_lambda,
                self.stabilization_scale, channel, start, stop)
            if need_tangent:
                f_pts, K_pts, J_pts, W_pts, valid = (
                    numba_punch.assemble_tangent_chunk(*common))
            else:
                f_pts, J_pts, W_pts, valid = (
                    numba_punch.assemble_residual_chunk(*common))
                K_pts = K_empty
            if not np.all(valid):
                invalid = int(start+np.flatnonzero(~valid)[0])
                raise ValueError(
                    f"integration point {invalid} has non-positive "
                    f"deformation Jacobian; J={J_pts[invalid-start]}")
            numba_punch.reduce_chunk(
                start, stop, self.packed_supports, self.support_sizes,
                self.local_block_offsets, self.local_block_positions,
                f_pts, K_pts, need_tangent, f_int,
                self._tangent_data)
            J_min = min(J_min, float(np.min(J_pts)))
            W += float(np.dot(
                self.integration_volume[start:stop], W_pts))
        return SpatialAssemblyResult(
            residual=f_int-f_ext,
            internal_force=f_int,
            tangent=self._tangent_bsr if need_tangent else None,
            minimum_jacobian=float(J_min),
            strain_energy=float(W),
        )

    def _point_response(
            self, u, grad_φ_I, hess_φ_I, V_I, M_I,
            need_tangent):
        """Local residual (and tangent) of one integration cell.

        Per cell the code computes ``F``, ``F_,a``, the Cauchy resp, the
        spatial gradients ``g``, ``g_,a``, the test tensors ``A``/``A_,a``
        (deviatorically projected for the isochoric channel), the stress
        grad_φ_I ``sigma_,a`` from ``α = tr(F^-1 F_,a)`` and then the
        standard and stabilized force contributions.
        """
        # F = I + sum_A u_A (x) Grad(phi_A),
        # F_,a = sum_A u_A (x) Grad(phi_A)_,a.
        F, grad_F = deformation_kinematics(u, grad_φ_I, hess_φ_I)
        F_inv = np.linalg.inv(F)
        resp = self.material.evaluate(F)
        # Spatial pull-back: g_A = Grad(phi_A) F^-1.  grad_g contains
        # g_A,a, including the spatial derivative of F^-1.
        g, grad_g = spatial_shape_kinematics(
            F, grad_F, grad_φ_I, hess_φ_I)
        A, grad_A, A_dev = self._test_tensors(g, grad_g)
        # full mode stabilizes with the full test-function derivative A_,a;
        # isochoric mode projects it deviatorically (A_dev_,a).
        A_stab = grad_A if self.stabilization_mode == "full" else A_dev
        grad_E_GL = np.array([
            self._sym(F.T @ grad_F[direction])
            for direction in range(self.dimension)])
        grad_e_GL = np.array([strain_to_voigt(item) for item in grad_E_GL])
        if self.stabilization_mode == "full":
            S_stab = resp.second_piola
            D_stab = resp.tangent
            σ_stab = resp.cauchy
        else:
            S_stab = resp.second_piola_iso
            D_stab = resp.tangent_iso
            σ_stab = resp.cauchy_iso
        if self.fbar_domains is None:
            D_standard = resp.tangent
            σ_standard = resp.cauchy
            W_standard = resp.energy
        else:
            # F-bar is the only active volume-energy channel.  The existing
            # DEV Taylor stabilization above remains exactly isochoric.
            D_standard = resp.tangent_iso
            σ_standard = resp.cauchy_iso
            W_standard = resp.energy_iso
        # S_,a = dS/dE : E_,a  (reference stress grad_φ_I), Voigt form
        grad_S_stab = np.array([
            stress_from_voigt(D_stab @ item) for item in grad_e_GL])
        # alpha_a = tr(F^-1 F_,a)  -- logarithmic V_I-derivative factor
        α = np.array([
            np.trace(F_inv @ grad_F[direction])
            for direction in range(self.dimension)])
        Q = np.empty((self.dimension, 3, 3))
        grad_σ_stab = np.empty((self.dimension, 3, 3))
        for direction in range(self.dimension):
            # Q_a = F_,a S F^T + F S_,a F^T + F S F_,a^T
            Q[direction] = (
                grad_F[direction] @ S_stab @ F.T
                + F @ grad_S_stab[direction] @ F.T
                + F @ S_stab @ grad_F[direction].T)
            # sigma_,a = -alpha_a sigma + Q_a / J
            grad_σ_stab[direction] = (
                -α[direction]*σ_stab
                + Q[direction]/resp.jacobian)

        # Standard internal force:  f = omega J (A : sigma)
        f_I = V_I*resp.jacobian*np.einsum(
            "qij,ij->q", A, σ_standard)
        use_stab = (
            self.stabilization_mode != "none"
            and self.stabilization_scale > 0.0)
        if use_stab:
            # Stabilized force:  gamma omega J M_ab (A_dev_,a : sigma_iso_,b)
            f_I += (
                self.stabilization_scale*V_I*resp.jacobian
                * np.einsum(
                    "ab,qaij,bij->q", M_I, A_stab, grad_σ_stab))
        if not need_tangent:
            return f_I, None, resp.jacobian, W_standard

        H_stab = None
        if use_stab:
            H_stab = self.material.tangent_derivative(
                F, channel=(
                    "total" if self.stabilization_mode == "full"
                    else "isochoric"),
                relative_step=self.higher_tangent_step)
        n_dof = f_I.size
        K_I = np.empty((n_dof, n_dof))
        for col in range(n_dof):
            particle, component = divmod(col, self.dimension)
            # Directional increment:  delta F = e_component (x) g_particle,
            # delta F_,a = e_component (x) (N_particle),Aa
            dF = np.zeros((3, 3))
            dF[component, :self.dimension] = grad_φ_I[particle]
            grad_dF = np.zeros((self.dimension, 3, 3))
            for direction in range(self.dimension):
                grad_dF[direction, component, :self.dimension] = (
                    hess_φ_I[particle, :, direction])
            K_I[:, col] = self._point_directional_tangent(
                V_I, M_I, F, grad_F, F_inv, resp, grad_E_GL, grad_e_GL,
                S_stab, D_stab, σ_stab, grad_S_stab,
                α, Q, grad_σ_stab, A, grad_A, A_stab,
                D_standard, σ_standard, dF, grad_dF, H_stab,
                use_stab)
        return f_I, K_I, resp.jacobian, W_standard

    def _point_directional_tangent(
            self, V_I, M_I, F, grad_F, F_inv, resp, grad_E_GL, grad_e_GL,
            S_stab, D_stab, σ_stab, grad_S_stab,
            α, Q, grad_σ_stab, A, grad_A, A_stab,
            D_standard, σ_standard, dF, grad_dF, H_stab,
            use_stab):
        """Tangent column for one increment direction ``(particle, component)``.

        The standard tangent linearizes ``f = omega J (A : sigma)``:

        * ``delta J / J = tr(delta F F^-1)`` multiplies the base term;
        * ``delta A = -A delta F F^-1`` (spatial grad_φ_I pull-back);
        * ``delta sigma`` combines the geometric part (``L sigma + sigma L^T``
          with ``L = delta F F^-1``) and the material part
          ``F (dS/dE : delta E) F^T / J``.

        The stabilized tangent additionally linearizes the Taylor correction:
        ``delta sigma_,a`` (which involves ``delta α``, ``delta Q`` and
        ``delta S_,a``), ``delta A_dev_,a`` and the third-order term
        ``d(D)/dE : delta E``.
        """
        L = dF @ F_inv
        tr_L = float(np.trace(L))
        dE = self._sym(F.T @ dF)
        de = strain_to_voigt(dE)
        dS = stress_from_voigt(D_standard @ de)
        # delta sigma = -tr(L) sigma + L sigma + sigma L^T + F (dS:dE) F^T / J
        dσ = (
            -tr_L*σ_standard
            + L @ σ_standard
            + σ_standard @ L.T
            + F @ dS @ F.T/resp.jacobian)
        dA = -np.einsum("qij,jk->qik", A, L)
        # d(omega J A:sigma)/du  =  omega J [ tr(L)(A:sigma) + delta A:sigma + A:dσ ]
        K_col = V_I*resp.jacobian*(
            tr_L*np.einsum("qij,ij->q", A, σ_standard)
            + np.einsum("qij,ij->q", dA, σ_standard)
            + np.einsum("qij,ij->q", A, dσ))
        if not use_stab:
            return K_col

        grad_L = np.empty((self.dimension, 3, 3))
        grad_dσ_stab = np.empty((self.dimension, 3, 3))
        dA_stab = np.empty_like(A_stab)
        dS_stab = stress_from_voigt(D_stab @ de)
        dσ_stab = (
            -tr_L*σ_stab
            + L @ σ_stab
            + σ_stab @ L.T
            + F @ dS_stab @ F.T/resp.jacobian)
        # Third-order material term:  delta D = (dD/dE) : dE
        dD_stab = np.einsum(
            "ijg,g->ij", H_stab, de)
        for direction in range(self.dimension):
            # delta(F_,a F^-1) = delta F_,a F^-1 - L F_,a F^-1
            grad_L[direction] = (
                grad_dF[direction] @ F_inv
                - dF @ F_inv @ grad_F[direction] @ F_inv)
            dα = np.trace(
                -F_inv @ dF @ F_inv @ grad_F[direction]
                + F_inv @ grad_dF[direction])
            grad_dE = self._sym(
                dF.T @ grad_F[direction]
                + F.T @ grad_dF[direction])
            grad_dS_stab = stress_from_voigt(
                dD_stab @ grad_e_GL[direction]
                + D_stab @ strain_to_voigt(grad_dE))
            # delta Q_a = delta(F_,a S F^T + F S_,a F^T + F S F_,a^T)
            dQ = (
                grad_dF[direction] @ S_stab @ F.T
                + grad_F[direction] @ dS_stab @ F.T
                + grad_F[direction] @ S_stab @ dF.T
                + dF @ grad_S_stab[direction] @ F.T
                + F @ grad_dS_stab @ F.T
                + F @ grad_S_stab[direction] @ dF.T
                + dF @ S_stab @ grad_F[direction].T
                + F @ dS_stab @ grad_F[direction].T
                + F @ S_stab @ grad_dF[direction].T)
            # delta sigma_,a = -delta alpha_a sigma - alpha_a delta sigma
            #                 - tr(L) Q_a/J + delta Q_a/J
            grad_dσ_stab[direction] = (
                -dα*σ_stab
                - α[direction]*dσ_stab
                - tr_L*Q[direction]/resp.jacobian
                + dQ/resp.jacobian)
            dA_raw = (
                np.einsum("qij,jk->qik", grad_A[:, direction], L)
                + np.einsum(
                    "qij,jk->qik", A,
                    grad_L[direction]))
            if self.stabilization_mode == "full":
                dA_stab[:, direction] = -dA_raw
            else:
                dA_stab[:, direction] = -deviatoric(dA_raw)

        # Linearization of  gamma omega J M_ab (A_dev_,a : sigma_iso_,b):
        # three channels -- the J factor, the test grad_φ_I and the stress
        # grad_φ_I each get differentiated.
        q0 = np.einsum(
            "ab,qaij,bij->q", M_I, A_stab, grad_σ_stab)
        qA = np.einsum(
            "ab,qaij,bij->q", M_I, dA_stab, grad_σ_stab)
        qσ = np.einsum(
            "ab,qaij,bij->q", M_I, A_stab, grad_dσ_stab)
        K_col += self.stabilization_scale*V_I*resp.jacobian*(
            tr_L*q0
            + qA+qσ)
        return K_col

    def _test_tensors(self, grad_φ_I, grad2_φ_I):
        """Build the spatial test matrices ``A``, ``A_,a`` and ``A_dev_,a``.

        ``A`` has one row per local DOF ``(particle, component)`` holding the
        spatial grad_φ_I ``g_particle`` in slot ``component``; ``Agrad``
        holds ``g_,a`` and ``Htest`` its deviatoric projection
        ``dev(g_,a)``.  Contracting ``A`` with the Cauchy stress yields the
        standard internal force per DOF; ``Htest`` is the NSRKPMDEV test
        channel.
        """
        support_size = grad_φ_I.shape[0]
        n_dof = self.dimension*support_size
        A = np.zeros((n_dof, 3, 3))
        grad_A = np.zeros((n_dof, self.dimension, 3, 3))
        A_dev = np.zeros_like(grad_A)
        for particle in range(support_size):
            for component in range(self.dimension):
                dof = self.dimension*particle+component
                A[dof, component] = grad_φ_I[particle]
                for direction in range(self.dimension):
                    grad_A[dof, direction, component] = (
                        grad2_φ_I[particle, direction])
                    A_dev[dof, direction] = deviatoric(
                        grad_A[dof, direction])
        return A, grad_A, A_dev

    @staticmethod
    def _sym(tensor):
        return 0.5*(tensor+tensor.T)

    def _local_dofs(self, support):
        dofs = np.empty(self.dimension*support.size, dtype=int)
        for component in range(self.dimension):
            dofs[component::self.dimension] = self.dimension*support+component
        return dofs
