"""Typed correspondence-peridynamic gradient operators.

The classes in this module only evaluate reference-configuration bond data
and nonlocal gradients.  They do not own a grid, material, load, boundary
condition, global matrix, or nonlinear solver; those belong to preprocessing,
assembly, and analysis respectively.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement, permutations
from math import factorial

import numpy as np

from approximation.kernels import radial_bspline
from approximation.result import ShapeFunctionData
from core.model import ComputationalModel
from integration.nodal import NodalIntegrationData
from preprocessing.neighborhoods import radius_supports


@dataclass(frozen=True)
class PDOptions:
    """Configuration shared by correspondence-peridynamic operators."""

    horizon: float
    order: int = 1
    influence_function: str = "B-spline"
    condition_limit: float = 1.0e14
    support_tolerance: float = 1.0e-14

    def __post_init__(self) -> None:
        if not np.isfinite(self.horizon) or self.horizon <= 0.0:
            raise ValueError("horizon must be positive and finite")
        if self.order < 1:
            raise ValueError("order must be positive")
        if self.influence_function != "B-spline":
            raise ValueError("PD currently supports the B-spline kernel only")
        if not np.isfinite(self.condition_limit) or self.condition_limit <= 1.0:
            raise ValueError("condition_limit must be finite and greater than one")
        if not np.isfinite(self.support_tolerance) or self.support_tolerance < 0.0:
            raise ValueError("support_tolerance must be non-negative and finite")


@dataclass(frozen=True)
class PeridynamicBondData:
    """Variable-length reference bonds and their particle quadrature data.

    Entry ``i`` describes bonds that start at model node ``i``.  Self bonds
    are excluded, so every relative vector has a strictly positive length.
    """

    neighbors: tuple[np.ndarray, ...]
    relative_positions: tuple[np.ndarray, ...]
    lengths: tuple[np.ndarray, ...]
    influences: tuple[np.ndarray, ...]
    normalized_influences: tuple[np.ndarray, ...]
    neighbor_volumes: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        count = len(self.neighbors)
        fields = (
            self.relative_positions,
            self.lengths,
            self.influences,
            self.normalized_influences,
            self.neighbor_volumes,
        )
        if any(len(field) != count for field in fields):
            raise ValueError("all bond-data fields must have equal lengths")
        neighbor_items: list[np.ndarray] = []
        relative_items: list[np.ndarray] = []
        length_items: list[np.ndarray] = []
        influence_items: list[np.ndarray] = []
        normalized_items: list[np.ndarray] = []
        volume_items: list[np.ndarray] = []
        for center in range(count):
            neighbors = np.asarray(self.neighbors[center], dtype=int).reshape(-1)
            relative = np.asarray(self.relative_positions[center], dtype=float)
            lengths = np.asarray(self.lengths[center], dtype=float).reshape(-1)
            influence = np.asarray(self.influences[center], dtype=float).reshape(-1)
            normalized = np.asarray(
                self.normalized_influences[center], dtype=float).reshape(-1)
            volumes = np.asarray(self.neighbor_volumes[center], dtype=float).reshape(-1)
            size = neighbors.size
            if relative.ndim != 2 or relative.shape[0] != size:
                raise ValueError(f"invalid relative positions at node {center}")
            if any(array.shape != (size,) for array in (
                    lengths, influence, normalized, volumes)):
                raise ValueError(f"inconsistent bond arrays at node {center}")
            if size and (np.any(neighbors < 0) or np.any(neighbors >= count)):
                raise ValueError(f"invalid neighbor index at node {center}")
            if np.any(neighbors == center):
                raise ValueError(f"self bond found at node {center}")
            if (not np.all(np.isfinite(relative))
                    or not np.all(np.isfinite(lengths))
                    or not np.all(np.isfinite(influence))
                    or not np.all(np.isfinite(normalized))
                    or not np.all(np.isfinite(volumes))):
                raise ValueError(f"non-finite bond data at node {center}")
            if (np.any(lengths <= 0.0) or np.any(influence <= 0.0)
                    or np.any(normalized <= 0.0) or np.any(volumes <= 0.0)):
                raise ValueError(f"bond weights must be positive at node {center}")
            neighbor_items.append(neighbors.copy())
            relative_items.append(relative.copy())
            length_items.append(lengths.copy())
            influence_items.append(influence.copy())
            normalized_items.append(normalized.copy())
            volume_items.append(volumes.copy())
        object.__setattr__(self, "neighbors", tuple(neighbor_items))
        object.__setattr__(self, "relative_positions", tuple(relative_items))
        object.__setattr__(self, "lengths", tuple(length_items))
        object.__setattr__(self, "influences", tuple(influence_items))
        object.__setattr__(self, "normalized_influences", tuple(normalized_items))
        object.__setattr__(self, "neighbor_volumes", tuple(volume_items))

    @property
    def number_of_nodes(self) -> int:
        return len(self.neighbors)


@dataclass(frozen=True)
class PeridynamicGradientData:
    """Nonlocal gradient evaluated at every model node."""

    evaluation_points: np.ndarray
    shape_data: ShapeFunctionData
    bonds: PeridynamicBondData
    moment_condition: np.ndarray
    order: int
    operator: str

    def __post_init__(self) -> None:
        points = np.asarray(self.evaluation_points, dtype=float)
        conditions = np.asarray(self.moment_condition, dtype=float)
        if (points.ndim != 2 or points.shape[1] not in (1, 2, 3)
                or not np.all(np.isfinite(points))):
            raise ValueError("evaluation_points must be a finite coordinate matrix")
        if len(self.shape_data.supports) != points.shape[0]:
            raise ValueError("shape data must have one entry per model node")
        if self.bonds.number_of_nodes != points.shape[0]:
            raise ValueError("bond data must have one entry per model node")
        if conditions.shape != (points.shape[0],) or not np.all(np.isfinite(conditions)):
            raise ValueError("moment_condition must have one finite entry per node")
        if self.order < 1:
            raise ValueError("order must be positive")
        if not self.operator:
            raise ValueError("operator must be a non-empty name")
        object.__setattr__(self, "evaluation_points", points.copy())
        object.__setattr__(self, "moment_condition", conditions.copy())

    @property
    def supports(self) -> tuple[np.ndarray, ...]:
        return self.shape_data.supports

    @property
    def values(self) -> tuple[np.ndarray, ...]:
        return self.shape_data.values

    @property
    def gradients(self) -> tuple[np.ndarray, ...]:
        assert self.shape_data.gradients is not None
        return self.shape_data.gradients

    @property
    def hessians(self) -> tuple[np.ndarray, ...]:
        assert self.shape_data.hessians is not None
        return self.shape_data.hessians

    @property
    def third_derivatives(self) -> tuple[np.ndarray, ...] | None:
        return self.shape_data.third_derivatives


def _nonconstant_monomial_exponents(
        dimension: int, order: int) -> tuple[tuple[int, ...], ...]:
    exponents: list[tuple[int, ...]] = []
    for degree in range(1, order+1):
        for combination in combinations_with_replacement(range(dimension), degree):
            exponent = [0]*dimension
            for direction in combination:
                exponent[direction] += 1
            exponents.append(tuple(exponent))
    return tuple(exponents)


def _evaluate_monomials(
        relative_positions: np.ndarray,
        exponents: tuple[tuple[int, ...], ...],
        ) -> np.ndarray:
    values = np.ones((relative_positions.shape[0], len(exponents)))
    for column, exponent in enumerate(exponents):
        for direction, power in enumerate(exponent):
            if power:
                values[:, column] *= relative_positions[:, direction]**power
    return values


def _evaluate_monomial_gradients(
        relative_positions: np.ndarray,
        exponents: tuple[tuple[int, ...], ...],
        ) -> np.ndarray:
    """Differentiate bond monomials with respect to the center coordinate."""
    count, dimension = relative_positions.shape
    derivatives = np.zeros((count, len(exponents), dimension))
    for column, exponent in enumerate(exponents):
        for derivative in range(dimension):
            power = exponent[derivative]
            if power == 0:
                continue
            values = np.full(count, -float(power))
            for direction, direction_power in enumerate(exponent):
                reduced_power = direction_power-(direction == derivative)
                if reduced_power:
                    values *= relative_positions[:, direction]**reduced_power
            derivatives[:, column, derivative] = values
    return derivatives


class PD:
    r"""Evaluate the reproducing correspondence-PD gradient.

    For center particle ``K`` and neighbor ``I``, the moment matrix and the
    volume-complete gradient coefficient are

    ``M_K = sum_I omega_KI Q_KI Q_KI^T V_I`` and
    ``g_KI = Qhat^T M_K^-1 Q_KI omega_KI V_I``.

    The center coefficient is ``g_KK = -sum_I g_KI``.  Consequently the
    gradient annihilates translations and reproduces affine fields.
    """

    def __init__(self, options: PDOptions):
        if not isinstance(options, PDOptions):
            raise TypeError("options must be PDOptions")
        self.options = options

    def _normalized_influences(
            self,
            center: int,
            neighbors: np.ndarray,
            influence: np.ndarray,
            nodal_influence_volume: np.ndarray,
            ) -> np.ndarray:
        """Return the force-state normalization for one directed family."""
        del neighbors
        return influence/nodal_influence_volume[center]

    @staticmethod
    def _particle_volumes(model: ComputationalModel) -> np.ndarray:
        if model.nodal_weights is not None:
            return model.nodal_weights
        integration = model.integration_data
        if isinstance(integration, NodalIntegrationData):
            return integration.volumes
        if integration is not None:
            raise ValueError(
                "peridynamic approximation requires nodal integration data "
                "or model.nodal_weights; background-cell Gauss quadrature is "
                "not supported")
        raise ValueError(
            "PD requires model.nodal_weights or model.integration_data volumes")

    def evaluate(
            self,
            model: ComputationalModel,
            evaluation_points: np.ndarray | None = None,
            ) -> PeridynamicGradientData:
        """Build bonds and gradients at model nodes in the reference body."""
        if not isinstance(model, ComputationalModel):
            raise TypeError("model must be a ComputationalModel")
        if evaluation_points is not None:
            points = np.asarray(evaluation_points, dtype=float)
            if points.shape != model.nodes.shape or not np.allclose(
                    points, model.nodes, rtol=1.0e-12, atol=1.0e-14):
                raise ValueError("PD gradients are currently evaluated at model nodes")
        points = model.nodes
        dimension = model.dimension
        volumes = self._particle_volumes(model)
        exponents = _nonconstant_monomial_exponents(
            dimension, self.options.order)
        q_hat = np.zeros((len(exponents), dimension))
        for direction in range(dimension):
            unit = tuple(1 if axis == direction else 0 for axis in range(dimension))
            try:
                q_hat[exponents.index(unit), direction] = 1.0
            except ValueError as error:
                raise RuntimeError("PD basis does not contain its linear terms") from error

        raw_supports = radius_supports(
            points, None, self.options.horizon*(1.0+1.0e-12))
        neighbors_all: list[np.ndarray] = []
        relative_all: list[np.ndarray] = []
        lengths_all: list[np.ndarray] = []
        influences_all: list[np.ndarray] = []
        neighbor_volumes_all: list[np.ndarray] = []
        supports: list[np.ndarray] = []
        shapes: list[np.ndarray] = []
        gradients: list[np.ndarray] = []
        hessians: list[np.ndarray] = []
        conditions = np.zeros(model.number_of_nodes)

        for center, raw_support in enumerate(raw_supports):
            neighbors = raw_support[raw_support != center]
            relative = points[neighbors]-points[center]
            influence = radial_bspline(
                relative, self.options.horizon, exclude_origin=True)[0]
            retained = influence > self.options.support_tolerance
            neighbors = neighbors[retained]
            relative = relative[retained]
            influence = influence[retained]
            neighbor_volumes = volumes[neighbors]
            lengths = np.linalg.norm(relative, axis=1)

            Q = _evaluate_monomials(relative, exponents)
            weighted_influence = influence*neighbor_volumes
            moment = np.einsum("i,ij,ik->jk", weighted_influence, Q, Q)
            condition = float(np.linalg.cond(moment))
            conditions[center] = condition
            if not np.isfinite(condition) or condition > self.options.condition_limit:
                raise np.linalg.LinAlgError(
                    "PD moment matrix is singular/ill-conditioned at node "
                    f"{center}; cond(M)={condition:.3e}. Increase the horizon "
                    "or add ghost particles.")
            moment_inverse = np.linalg.inv(moment)
            neighbor_gradient = (
                Q @ moment_inverse @ q_hat
            )*weighted_influence[:, None]
            center_gradient = -np.sum(neighbor_gradient, axis=0)
            support = np.concatenate((np.array([center], dtype=int), neighbors))
            gradient = np.vstack((center_gradient, neighbor_gradient))
            shape = np.zeros(support.size)
            shape[0] = 1.0

            neighbors_all.append(neighbors)
            relative_all.append(relative)
            lengths_all.append(lengths)
            influences_all.append(influence)
            neighbor_volumes_all.append(neighbor_volumes)
            supports.append(support)
            shapes.append(shape)
            gradients.append(gradient)
            hessians.append(np.zeros((support.size, dimension, dimension)))

        nodal_influence_volume = np.asarray([
            float(influence @ neighbor_volumes)
            for influence, neighbor_volumes in zip(
                influences_all, neighbor_volumes_all)
        ])
        if np.any(nodal_influence_volume <= 0.0):
            raise np.linalg.LinAlgError("each PD node must have positive influence volume")
        normalized_influences = tuple(
            self._normalized_influences(
                center, neighbors, influence, nodal_influence_volume)
            for center, (neighbors, influence) in enumerate(zip(
                neighbors_all, influences_all))
        )
        bonds = PeridynamicBondData(
            neighbors=tuple(neighbors_all),
            relative_positions=tuple(relative_all),
            lengths=tuple(lengths_all),
            influences=tuple(influences_all),
            normalized_influences=normalized_influences,
            neighbor_volumes=tuple(neighbor_volumes_all),
        )
        return PeridynamicGradientData(
            evaluation_points=points,
            shape_data=ShapeFunctionData(
                supports=tuple(supports),
                values=tuple(shapes),
                gradients=tuple(gradients),
                hessians=tuple(hessians),
            ),
            bonds=bonds,
            moment_condition=conditions,
            order=self.options.order,
            operator=type(self).__name__,
        )


class CPDGL(PD):
    """Galerkin correspondence-PD gradient approximation."""


class NSCPD(PD):
    r"""NSNI correspondence-PD gradient and its centered spatial derivative.

    In addition to ``g_KI``, this evaluator differentiates the moment matrix
    and kernel with respect to the center coordinate.  The resulting symmetric
    Hessian coefficients are stored in ``shape_data.hessians`` and can be
    contracted with nodal-cell second moments by :class:`NSCPDAssembler`.
    """

    def __init__(self, options: PDOptions):
        super().__init__(options)
        if options.order != 1:
            raise ValueError(
                "typed NSCPD currently supports the verified first-order basis")

    def evaluate(
            self,
            model: ComputationalModel,
            evaluation_points: np.ndarray | None = None,
            ) -> PeridynamicGradientData:
        base = super().evaluate(model, evaluation_points)
        dimension = model.dimension
        exponents = _nonconstant_monomial_exponents(dimension, self.options.order)
        q_hat = np.eye(len(exponents), dimension)
        hessians: list[np.ndarray] = []
        for center in range(model.number_of_nodes):
            relative = base.bonds.relative_positions[center]
            influence = base.bonds.influences[center]
            volumes = base.bonds.neighbor_volumes[center]
            _, influence_gradient, _ = radial_bspline(
                relative, self.options.horizon, exclude_origin=True)
            Q = _evaluate_monomials(relative, exponents)
            dQ = _evaluate_monomial_gradients(relative, exponents)
            moment = np.einsum("i,ij,ik->jk", influence*volumes, Q, Q)
            moment_inverse = np.linalg.inv(moment)
            dmoment = np.zeros((dimension, len(exponents), len(exponents)))
            for derivative in range(dimension):
                dmoment[derivative] = (
                    np.einsum(
                        "i,ij,ik->jk",
                        influence_gradient[:, derivative]*volumes, Q, Q)
                    + np.einsum(
                        "i,ij,ik->jk",
                        influence*volumes, dQ[:, :, derivative], Q)
                    + np.einsum(
                        "i,ij,ik->jk",
                        influence*volumes, Q, dQ[:, :, derivative])
                )
            dmoment_inverse = np.asarray([
                -moment_inverse @ dmoment[derivative] @ moment_inverse
                for derivative in range(dimension)
            ])
            phi = (Q @ moment_inverse @ q_hat)*influence[:, None]
            dphi = np.zeros((relative.shape[0], dimension, dimension))
            for derivative in range(dimension):
                dphi[:, :, derivative] = (
                    (dQ[:, :, derivative] @ moment_inverse @ q_hat)
                    * influence[:, None]
                    + (Q @ dmoment_inverse[derivative] @ q_hat)
                    * influence[:, None]
                    + (Q @ moment_inverse @ q_hat)
                    * influence_gradient[:, derivative, None]
                )

            # The centered NSNI correction is the variable-support equivalent
            # of the historical Phi2 construction.  Symmetrization retains a
            # scalar Hessian for the engineering-strain Taylor operator.
            integrated_phi = np.einsum("ia,i->a", phi, volumes)
            correction = 0.5*(
                np.einsum("ia,b->iab", phi, integrated_phi)
                + np.einsum("ib,a->iab", phi, integrated_phi))
            neighbor_hessian = 0.5*(dphi+dphi.swapaxes(1, 2))-correction
            neighbor_hessian *= volumes[:, None, None]
            center_hessian = -np.sum(neighbor_hessian, axis=0)
            hessians.append(np.concatenate((
                center_hessian[None, :, :], neighbor_hessian), axis=0))

        return PeridynamicGradientData(
            evaluation_points=base.evaluation_points,
            shape_data=ShapeFunctionData(
                supports=base.supports,
                values=base.values,
                gradients=base.gradients,
                hessians=tuple(hessians),
            ),
            bonds=base.bonds,
            moment_condition=base.moment_condition,
            order=base.order,
            operator=base.operator,
        )


class NSCPDDEV(NSCPD):
    """NSCPD kinematics used with a deviatoric stabilization material."""


class BAPD(PD):
    r"""Bond-associated PD polynomial-gradient data through third order.

    If ``alpha`` is a monomial multi-index, its coefficient is
    ``D^alpha Q(0)^T M^-1 Q_KI omega_KI V_I``.  First-, second-, and
    third-order coefficients are exposed through the ordinary
    ``ShapeFunctionData`` derivative fields, so bond-level formulations do
    not need padded ``Phi1/Phi2/Phi3`` member arrays.
    """

    def __init__(self, options: PDOptions):
        super().__init__(options)
        if options.order > 3:
            raise ValueError("typed BAPD supports polynomial orders one through three")

    def evaluate(
            self,
            model: ComputationalModel,
            evaluation_points: np.ndarray | None = None,
            ) -> PeridynamicGradientData:
        base = super().evaluate(model, evaluation_points)
        dimension = model.dimension
        exponents = _nonconstant_monomial_exponents(dimension, self.options.order)
        derivative_scale = np.asarray([
            np.prod([factorial(power) for power in exponent])
            for exponent in exponents
        ])
        gradients: list[np.ndarray] = []
        hessians: list[np.ndarray] = []
        third_derivatives: list[np.ndarray] = []
        for center in range(model.number_of_nodes):
            relative = base.bonds.relative_positions[center]
            influence = base.bonds.influences[center]
            volumes = base.bonds.neighbor_volumes[center]
            Q = _evaluate_monomials(relative, exponents)
            weighted_influence = influence*volumes
            moment = np.einsum("i,ij,ik->jk", weighted_influence, Q, Q)
            coefficients = (
                Q @ np.linalg.inv(moment)
                * derivative_scale[None, :]
                * weighted_influence[:, None]
            )
            neighbor_gradient = np.zeros((relative.shape[0], dimension))
            neighbor_hessian = np.zeros(
                (relative.shape[0], dimension, dimension))
            neighbor_third = np.zeros(
                (relative.shape[0], dimension, dimension, dimension))
            for column, exponent in enumerate(exponents):
                degree = sum(exponent)
                directions = tuple(
                    direction
                    for direction, power in enumerate(exponent)
                    for _ in range(power))
                if degree == 1:
                    neighbor_gradient[:, directions[0]] = coefficients[:, column]
                elif degree == 2:
                    first, second = directions
                    neighbor_hessian[:, first, second] = coefficients[:, column]
                    neighbor_hessian[:, second, first] = coefficients[:, column]
                elif degree == 3:
                    for permutation in set(permutations(directions)):
                        neighbor_third[(slice(None),)+permutation] = coefficients[:, column]
            gradients.append(np.vstack((
                -np.sum(neighbor_gradient, axis=0), neighbor_gradient)))
            hessians.append(np.concatenate((
                -np.sum(neighbor_hessian, axis=0)[None, :, :],
                neighbor_hessian), axis=0))
            third_derivatives.append(np.concatenate((
                -np.sum(neighbor_third, axis=0)[None, :, :, :],
                neighbor_third), axis=0))
        return PeridynamicGradientData(
            evaluation_points=base.evaluation_points,
            shape_data=ShapeFunctionData(
                supports=base.supports,
                values=base.values,
                gradients=tuple(gradients),
                hessians=tuple(hessians),
                third_derivatives=tuple(third_derivatives),
            ),
            bonds=base.bonds,
            moment_condition=base.moment_condition,
            order=base.order,
            operator=base.operator,
        )


class BAPDSYM(PD):
    """Symmetric bond-associated PD first-gradient kinematics."""

    def _normalized_influences(
            self,
            center: int,
            neighbors: np.ndarray,
            influence: np.ndarray,
            nodal_influence_volume: np.ndarray,
            ) -> np.ndarray:
        return influence*0.5*(
            1.0/nodal_influence_volume[center]
            + 1.0/nodal_influence_volume[neighbors])


CPD_GL = CPDGL


__all__ = [
    "CPD_GL",
    "CPDGL",
    "BAPD",
    "BAPDSYM",
    "NSCPD",
    "NSCPDDEV",
    "PD",
    "PDOptions",
    "PeridynamicBondData",
    "PeridynamicGradientData",
]
