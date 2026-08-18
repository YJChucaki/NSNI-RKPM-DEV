"""Decoupled compressible Neo-Hookean material in PK2 form.

The stored energy is split into an isochoric (shape-change) and a
volumetric part.  The volumetric channel is deliberately stiff in the
near-incompressible limit, which is why the RKPM stabilization only ever
touches the isochoric channel (see ``assembly.TotalLagrangianRKPMAssembler``).

All stresses are second Piola--Kirchhoff tensors ``S`` on the reference
configuration and the tangent is the material tangent ``dS/dE``, where
``E`` is the Green--Lagrange strain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .voigt import (
    PLANE_STRAIN_ACTIVE,
    engineering_strain_basis,
    strain_from_voigt,
    strain_to_voigt,
    stress_to_voigt,
)


@dataclass(frozen=True)
class MaterialResponse:
    """Constitutive response per unit reference volume.

    The isochoric/volumetric split is carried through energy, PK2 stress
    and tangent so that the assembler can build the deviatoric-only
    stabilization channel without re-evaluating the material.
    """

    energy_iso: float
    energy_vol: float
    second_piola_iso: np.ndarray
    second_piola_vol: np.ndarray
    tangent_iso: np.ndarray
    tangent_vol: np.ndarray
    jacobian: float

    @property
    def energy(self) -> float:
        return self.energy_iso+self.energy_vol

    @property
    def second_piola(self) -> np.ndarray:
        return self.second_piola_iso+self.second_piola_vol

    @property
    def tangent(self) -> np.ndarray:
        return self.tangent_iso+self.tangent_vol


class NeoHookean:
    r"""Decoupled Neo-Hookean material.

    .. math::
       \Psi = \frac{\mu}{2}(J^{-2/3}\operatorname{tr}C-3)
              +\frac{\kappa}{2}(\ln J)^2.

    Here ``C = F^T F`` is the right Cauchy--Green tensor, ``J = det(F)``
    and ``mu``, ``kappa`` are the shear and bulk moduli.  The PK2 stress
    follows from ``S = 2 dPsi/dC`` (equivalently ``dPsi/dE``):

    .. math::
       S_{\mathrm{iso}} = \mu J^{-2/3}\left(I-\frac{I_1}{3}C^{-1}\right),
       \qquad
       S_{\mathrm{vol}} = \kappa \ln J\, C^{-1},
       \qquad I_1 = \operatorname{tr} C.

    The public entry point accepts ``F`` so an inverted configuration cannot
    be hidden by reconstructing ``J`` from ``C = F.T @ F``.
    """

    def __init__(self, shear_modulus: float, bulk_modulus: float):
        if not np.isfinite(shear_modulus) or shear_modulus <= 0:
            raise ValueError("shear_modulus must be positive and finite")
        if not np.isfinite(bulk_modulus) or bulk_modulus <= 0:
            raise ValueError("bulk_modulus must be positive and finite")
        self.shear_modulus = float(shear_modulus)
        self.bulk_modulus = float(bulk_modulus)

    @classmethod
    def from_young_poisson(cls, young_modulus: float, poisson_ratio: float):
        """Create the material from ``E`` and ``nu``.

        ``mu = E/(2(1+nu))``, ``kappa = E/(3(1-2nu))``; the restriction
        ``nu < 0.5`` guarantees a positive bulk modulus.
        """
        if not np.isfinite(young_modulus) or young_modulus <= 0:
            raise ValueError("young_modulus must be positive and finite")
        if not -1.0 < poisson_ratio < 0.5:
            raise ValueError("Poisson ratio must satisfy -1 < nu < 0.5")
        shear = young_modulus/(2.0*(1.0+poisson_ratio))
        bulk = young_modulus/(3.0*(1.0-2.0*poisson_ratio))
        return cls(shear, bulk)

    def evaluate(self, deformation_gradient: np.ndarray) -> MaterialResponse:
        """Evaluate energy, split PK2 stresses and consistent ``dS/dE``."""
        deformation = np.asarray(deformation_gradient, dtype=float)
        if deformation.shape != (3, 3):
            raise ValueError("NeoHookean.evaluate expects a 3-by-3 F")
        jacobian = float(np.linalg.det(deformation))
        if not np.isfinite(jacobian) or jacobian <= 0.0:
            raise ValueError(
                f"deformation gradient must have positive determinant; J={jacobian}")
        right_cauchy_green = deformation.T @ deformation
        return self._evaluate_from_c_and_j(right_cauchy_green, jacobian)

    def evaluate_plane_strain(self, deformation_gradient_2d: np.ndarray):
        """Evaluate a three-dimensional material under plane strain.

        The 2x2 in-plane gradient is embedded as ``F33 = 1``; the full 3x3
        response is returned so the caller can select the active
        ``[11, 22, 12]`` plane-strain components.
        """
        deformation = np.asarray(deformation_gradient_2d, dtype=float)
        if deformation.shape != (2, 2):
            raise ValueError("plane-strain deformation gradient must be 2-by-2")
        embedded = np.eye(3)
        embedded[:2, :2] = deformation
        return self.evaluate(embedded)

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray, jacobian: float) -> MaterialResponse:
        """Constitutive evaluation from ``C`` and ``J = det(F)``.

        Stress formulas (see the class docstring)::

            S_iso = mu * J^(-2/3) * (I - (I1/3) * C^-1)
            S_vol = kappa * ln(J) * C^-1

        The tangent columns are obtained by probing the stress along each
        engineering-strain basis direction ``delta_e``::

            dS/dE : delta_e  ~  [S(C + 2*delta_E) - S(C)] / |delta_e|

        evaluated analytically (not by finite differences) inside
        ``_iso_tangent_action`` / ``_vol_tangent_action``.
        """
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        first_invariant = float(np.trace(c_tensor))
        j_minus_two_thirds = jacobian**(-2.0/3.0)
        log_j = np.log(jacobian)
        identity = np.eye(3)
        mu = self.shear_modulus
        kappa = self.bulk_modulus

        energy_iso = 0.5*mu*(j_minus_two_thirds*first_invariant-3.0)
        energy_vol = 0.5*kappa*log_j**2
        stress_iso = mu*j_minus_two_thirds*(
            identity-(first_invariant/3.0)*c_inverse)
        stress_vol = kappa*log_j*c_inverse

        tangent_iso = np.empty((6, 6))
        tangent_vol = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            tangent_iso[:, component] = stress_to_voigt(self._iso_tangent_action(
                c_inverse, first_invariant, j_minus_two_thirds, increment))
            tangent_vol[:, component] = stress_to_voigt(self._vol_tangent_action(
                c_inverse, log_j, increment))

        return MaterialResponse(
            energy_iso=float(energy_iso),
            energy_vol=float(energy_vol),
            second_piola_iso=stress_iso,
            second_piola_vol=stress_vol,
            tangent_iso=tangent_iso,
            tangent_vol=tangent_vol,
            jacobian=jacobian,
        )

    def _iso_tangent_action(
            self,
            c_inverse: np.ndarray,
            first_invariant: float,
            j_minus_two_thirds: float,
            increment: np.ndarray) -> np.ndarray:
        """Directional derivative ``dS_iso/dE : delta_E``.

        Linearizing ``S_iso(C)`` with ``delta_C = 2*delta_E`` and
        ``delta J^{-2/3} = -(1/3) J^{-2/3} (C^-1 : delta_C)`` yields::

            dS_iso = mu J^(-2/3) [ -(2/3)(C^-1:delta_C)(I - (I1/3)C^-1)
                                    -(2/3) tr(delta_C) C^-1
                                    +(2 I1/3) C^-1 delta_C C^-1 ].
        """
        contraction = float(np.sum(c_inverse*increment))
        inverse_increment_inverse = c_inverse @ increment @ c_inverse
        result = self.shear_modulus*j_minus_two_thirds*(
            -(2.0/3.0)*contraction*(
                np.eye(3)-(first_invariant/3.0)*c_inverse)
            -(2.0/3.0)*np.trace(increment)*c_inverse
            +(2.0*first_invariant/3.0)*inverse_increment_inverse)
        return 0.5*(result+result.T)

    def _vol_tangent_action(
            self,
            c_inverse: np.ndarray,
            log_j: float,
            increment: np.ndarray) -> np.ndarray:
        """Directional derivative ``dS_vol/dE : delta_E``.

        With ``delta ln J = (C^-1 : delta_E)`` and ``delta C^-1 =
        -C^-1 delta_C C^-1``, ``delta_C = 2*delta_E``::

            dS_vol = kappa [ (C^-1:delta_E) C^-1
                             - 2 ln(J) C^-1 delta_E C^-1 ].
        """
        contraction = float(np.sum(c_inverse*increment))
        result = self.bulk_modulus*(
            contraction*c_inverse
            - 2.0*log_j*(c_inverse @ increment @ c_inverse))
        return 0.5*(result+result.T)

    def iso_tangent_derivative(
            self,
            deformation_gradient: np.ndarray,
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(D_iso)/d(e)`` by a guarded central difference.

        This is intentionally optional: the third derivative is only needed
        by the strictly consistent stress-gradient stabilization tangent.
        """
        return self.tangent_derivative(
            deformation_gradient, channel="isochoric", active=active,
            relative_step=relative_step)

    def tangent_derivative(
            self,
            deformation_gradient: np.ndarray,
            channel: str = "total",
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(D_channel)/d(e)``.

        The base implementation uses a guarded central difference (see
        :meth:`tangent_derivative_finite_difference`); materials that provide
        a closed-form third derivative override this method directly.
        """
        return self.tangent_derivative_finite_difference(
            deformation_gradient, channel=channel, active=active,
            relative_step=relative_step)

    def tangent_derivative_finite_difference(
            self,
            deformation_gradient: np.ndarray,
            channel: str = "total",
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(D_channel)/d(e)`` by a guarded central difference.

        Result axes are ``[row, column, component]``; entry
        ``[i, j, k] = d D_ij / d e_k`` for the active Voigt block.  The
        derivative is computed as

        .. math::

           \\frac{dD}{de_k} \\approx
           \\frac{D(e + h e_k) - D(e - h e_k)}{2h},
           \\qquad h = r \\, \\|e\\|,

        with ``D`` the tangent ``dS/dE`` of the selected channel.  This
        third-order tensor feeds the ``delta(S,a)`` term of the stabilized
        tangent.
        """
        if channel not in ("isochoric", "volumetric", "total"):
            raise ValueError("channel must be isochoric, volumetric, or total")
        if relative_step <= 0:
            raise ValueError("relative_step must be positive")
        deformation = np.asarray(deformation_gradient, dtype=float)
        response = self.evaluate(deformation)
        green_strain = 0.5*(deformation.T @ deformation-np.eye(3))
        engineering = strain_to_voigt(green_strain)
        active_indices = (
            np.arange(6, dtype=int) if active is None
            else np.asarray(active, dtype=int))
        if active_indices.ndim != 1 or np.any(active_indices < 0) or np.any(active_indices > 5):
            raise ValueError("active Voigt indices are invalid")
        step = relative_step*max(1.0, float(np.linalg.norm(engineering)))
        base_rows = active_indices
        result = np.empty((active_indices.size, active_indices.size, active_indices.size))
        for local_component, global_component in enumerate(active_indices):
            plus = engineering.copy()
            minus = engineering.copy()
            plus[global_component] += step
            minus[global_component] -= step
            plus_response = self._evaluate_from_engineering_strain(plus)
            minus_response = self._evaluate_from_engineering_strain(minus)
            if channel == "isochoric":
                plus_full = plus_response.tangent_iso
                minus_full = minus_response.tangent_iso
            elif channel == "volumetric":
                plus_full = plus_response.tangent_vol
                minus_full = minus_response.tangent_vol
            else:
                plus_full = plus_response.tangent
                minus_full = minus_response.tangent
            plus_tangent = plus_full[np.ix_(base_rows, base_rows)]
            minus_tangent = minus_full[np.ix_(base_rows, base_rows)]
            result[:, :, local_component] = (
                plus_tangent-minus_tangent)/(2.0*step)
        # Keep the base evaluation above: it validates the supplied F and
        # makes the intended expansion state explicit.
        _ = response
        return result

    def _evaluate_from_engineering_strain(self, engineering_strain: np.ndarray):
        """Evaluate the material from a Voigt Green--Lagrange strain vector.

        Uses ``C = I + 2*E`` and ``J = sqrt(det(C))``; the positive
        determinant check rejects inverted trial configurations during the
        finite-difference probing.
        """
        green_strain = strain_from_voigt(engineering_strain)
        c_tensor = np.eye(3)+2.0*green_strain
        determinant = float(np.linalg.det(c_tensor))
        if not np.isfinite(determinant) or determinant <= 0.0:
            raise ValueError("finite-difference perturbation produced non-positive det(C)")
        return self._evaluate_from_c_and_j(c_tensor, np.sqrt(determinant))

    def plane_strain_response(self, deformation_gradient_2d: np.ndarray):
        """Return full response plus active plane-strain stress and tangent.

        The returned ``stress`` and ``tangent`` are restricted to the
        active components ``[11, 22, 12]`` (Voigt indices ``[0, 1, 3]``).
        """
        response = self.evaluate_plane_strain(deformation_gradient_2d)
        active = PLANE_STRAIN_ACTIVE
        stress = stress_to_voigt(response.second_piola)[active]
        tangent = response.tangent[np.ix_(active, active)]
        return response, stress, tangent


class ElguedjNeoHookean(NeoHookean):
    r"""Decoupled Neo-Hookean material used by the Cook membrane benchmark.

    The isochoric energy is identical to :class:`NeoHookean`, while the
    volumetric energy is

    .. math::
       U(J)=\frac{\kappa}{2}\left[\frac{1}{2}(J^2-1)-\ln J\right].

    This model must remain distinct from the logarithmic-squared volumetric
    energy in ``NeoHookean`` because the two produce different finite-strain
    benchmark responses even when ``mu`` and ``kappa`` are identical.
    """

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray, jacobian: float) -> MaterialResponse:
        response = super()._evaluate_from_c_and_j(
            right_cauchy_green, jacobian)
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        kappa = self.bulk_modulus
        j_squared = jacobian*jacobian

        # Volumetric channel of U(J) = kappa/2 [(J^2-1)/2 - ln J]:
        #   S_vol = kappa/2 (J^2 - 1) C^-1      (since dU/dJ = kappa/2 (J - 1/J))
        energy_vol = 0.5*kappa*(0.5*(j_squared-1.0)-np.log(jacobian))
        stress_vol = 0.5*kappa*(j_squared-1.0)*c_inverse
        tangent_vol = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            tangent_vol[:, component] = stress_to_voigt(
                self._vol_tangent_action_elguedj(
                    c_inverse, j_squared, increment))

        return MaterialResponse(
            energy_iso=response.energy_iso,
            energy_vol=float(energy_vol),
            second_piola_iso=response.second_piola_iso,
            second_piola_vol=stress_vol,
            tangent_iso=response.tangent_iso,
            tangent_vol=tangent_vol,
            jacobian=response.jacobian,
        )

    def _vol_tangent_action_elguedj(
            self,
            c_inverse: np.ndarray,
            j_squared: float,
            increment: np.ndarray) -> np.ndarray:
        """Directional derivative of the Elguedj volumetric PK2 stress.

        ``dS_vol = kappa [ J^2 (C^-1:delta_E) C^-1
                           - (J^2 - 1) C^-1 delta_E C^-1 ]``.
        """
        contraction = float(np.sum(c_inverse*increment))
        result = self.bulk_modulus*(
            j_squared*contraction*c_inverse
            -(j_squared-1.0)*(c_inverse @ increment @ c_inverse))
        return 0.5*(result+result.T)


class PunchNeoHookean(NeoHookean):
    r"""Compressible Neo-Hookean law used by Wang et al.'s 3-D punch test.

    .. math::
       \Psi=\frac{\lambda}{2}(\ln J)^2-\mu\ln J
             +\frac{\mu}{2}(\operatorname{tr}C-3).

    The total response follows Wang's energy exactly.  For NSRKPMDEV only,
    ``second_piola_iso`` provides the same decoupled isochoric PK2 channel as
    the project's two-dimensional hyperelastic formulation,

    .. math::
       S_{\mathrm{stab}}^{\mathrm{iso}}
       =\mu J^{-2/3}\left(I-\frac{I_1}{3}C^{-1}\right).

    This stabilization channel is an explicitly selected numerical split; it
    is not an additive energy split of Wang's constitutive law and it is not
    Wang et al.'s deviatoric-Cauchy stabilization.  The complementary channel
    is defined algebraically so their sum remains the exact Wang response.
    """

    def __init__(self, shear_modulus: float, bulk_modulus: float):
        super().__init__(shear_modulus, bulk_modulus)
        # lambda = kappa - 2*mu/3 follows from kappa = lambda + 2*mu/3.
        self.lame_lambda = self.bulk_modulus-2.0*self.shear_modulus/3.0

    def _evaluate_from_c_and_j(
            self, right_cauchy_green: np.ndarray,
            jacobian: float) -> MaterialResponse:
        c_tensor = np.asarray(right_cauchy_green, dtype=float)
        c_inverse = np.linalg.inv(c_tensor)
        invariant = float(np.trace(c_tensor))
        log_j = float(np.log(jacobian))
        j_minus_two_thirds = jacobian**(-2.0/3.0)
        identity = np.eye(3)
        mu = self.shear_modulus
        lam = self.lame_lambda

        # S = 2 dPsi/dC = mu I + (lambda ln J - mu) C^-1  (Wang et al.)
        energy = 0.5*lam*log_j**2-mu*log_j+0.5*mu*(invariant-3.0)
        stress_total = mu*identity+(lam*log_j-mu)*c_inverse
        # Stabilization-only channel: the decoupled isochoric PK2 stress.
        stress_stabilization_iso = mu*j_minus_two_thirds*(
            identity-(invariant/3.0)*c_inverse)
        tangent_total = np.empty((6, 6))
        tangent_stabilization_iso = np.empty((6, 6))
        for component in range(6):
            increment = engineering_strain_basis(component)
            contraction = float(np.sum(c_inverse*increment))
            inverse_increment_inverse = c_inverse @ increment @ c_inverse
            # dS/dE : delta_E = lambda (C^-1:delta_E) C^-1
            #                 - 2 (lambda ln J - mu) C^-1 delta_E C^-1
            total_action = (
                lam*contraction*c_inverse
                - 2.0*(lam*log_j-mu)*inverse_increment_inverse)
            stabilization_iso_action = self._iso_tangent_action(
                c_inverse, invariant, j_minus_two_thirds, increment)
            tangent_total[:, component] = stress_to_voigt(
                0.5*(total_action+total_action.T))
            tangent_stabilization_iso[:, component] = stress_to_voigt(
                stabilization_iso_action)

        return MaterialResponse(
            energy_iso=float(energy),
            energy_vol=0.0,
            second_piola_iso=stress_stabilization_iso,
            second_piola_vol=stress_total-stress_stabilization_iso,
            tangent_iso=tangent_stabilization_iso,
            tangent_vol=tangent_total-tangent_stabilization_iso,
            jacobian=jacobian)

    def tangent_derivative(
            self,
            deformation_gradient: np.ndarray,
            channel: str = "total",
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Analytic ``d(D_channel)/d(e)`` for the punch Neo-Hookean law.

        Result axes are ``[row, column, component]``; entry
        ``[i, j, k] = d D_ij / d e_k`` for the active Voigt block, with
        ``D = dS/dE`` of the selected channel and ``e`` the engineering
        Green--Lagrange strain.  The closed form replaces the base-class
        central difference, removing twelve material re-evaluations per call.

        Derivation: with ``E_c`` the engineering basis tensor ``B_c`` and
        ``C = I + 2E`` (``dC/dE_c = 2 B_c``), each column of ``D`` is the
        action ``A_b = D : B_b``; the third derivative is the product-rule
        derivative of ``A_b`` along ``B_c``,

        .. math::

           H_{abc} = \\frac{\\partial A_b}{\\partial e_c} : B_a,
           \\qquad
           A_b = \\lambda (C^{-1}:B_b) C^{-1}
                 - 2g\\, C^{-1} B_b C^{-1},
           \\qquad g = \\lambda\\ln J - \\mu,

        using ``d(C^{-1}:B) = -2(C^{-1}B_c C^{-1}):B`` and
        ``d\\ln J = C^{-1}:B_c``.  The isochoric channel follows by
        differentiating the decoupled ``S_iso`` action, and the volumetric
        channel is the algebraic complement ``H_vol = H_total - H_iso``.
        The result is fully symmetric in ``(a, b, c)`` as required for a
        hyperelastic energy.  ``relative_step`` is accepted for interface
        compatibility and unused.
        """
        if channel not in ("isochoric", "volumetric", "total"):
            raise ValueError("channel must be isochoric, volumetric, or total")
        if relative_step <= 0:
            raise ValueError("relative_step must be positive")
        deformation = np.asarray(deformation_gradient, dtype=float)
        response = self.evaluate(deformation)
        c_tensor = deformation.T @ deformation
        c_inverse = np.linalg.inv(c_tensor)
        jacobian = response.jacobian
        log_j = float(np.log(jacobian))
        first_invariant = float(np.trace(c_tensor))
        j_minus_two_thirds = jacobian**(-2.0/3.0)
        mu = self.shear_modulus
        lam = self.lame_lambda
        identity = np.eye(3)
        g = lam*log_j-mu

        basis = np.asarray(
            [engineering_strain_basis(index) for index in range(6)])
        q = np.einsum("ab,iab->i", c_inverse, basis)
        t = np.trace(basis, axis1=1, axis2=2)
        cb = np.einsum("ab,ibc,cd->iad", c_inverse, basis, c_inverse)
        # All terms are gathered with probe index ``i`` and derivative
        # direction ``j``; ``s[i, j] = C^-1 B_j C^-1 : B_i``.
        s = np.einsum("iab,jab->ij", basis, cb)
        cross = (
            np.einsum("jab,ibc,cd->ijad", cb, basis, c_inverse)
            + np.einsum("ab,ibc,jcd->ijad", c_inverse, basis, cb))
        m_total = (
            -2.0*lam*np.einsum("ij,ab->ijab", s, c_inverse)
            - 2.0*lam*np.einsum("i,jab->ijab", q, cb)
            - 2.0*lam*np.einsum("j,iab->ijab", q, cb)
            + 4.0*g*cross)
        u = identity-(first_invariant/3.0)*c_inverse
        w = (
            -(2.0/3.0)*np.einsum("i,ab->iab", q, u)
            -(2.0/3.0)*np.einsum("i,ab->iab", t, c_inverse)
            +(2.0*first_invariant/3.0)*cb)
        dw = (
            (4.0/3.0)*np.einsum("ij,ab->ijab", s, u)
            +(4.0/9.0)*np.einsum("i,j,ab->ijab", q, t, c_inverse)
            -(4.0/9.0)*np.einsum("i,jab->ijab", q, cb)*first_invariant
            +(4.0/3.0)*np.einsum("i,jab->ijab", t, cb)
            +(4.0/3.0)*np.einsum("j,iab->ijab", t, cb)
            -(4.0*first_invariant/3.0)*cross)
        m_iso = mu*j_minus_two_thirds*(
            dw-(2.0/3.0)*np.einsum("j,iab->ijab", q, w))

        def to_voigt_third(tensor_field):
            # tensor_field[i, j, a, b] -> H[a, i, j].
            symmetric = 0.5*(tensor_field+tensor_field.transpose(0, 1, 3, 2))
            return np.stack([
                symmetric[:, :, 0, 0], symmetric[:, :, 1, 1],
                symmetric[:, :, 2, 2], symmetric[:, :, 0, 1],
                symmetric[:, :, 1, 2], symmetric[:, :, 0, 2],
            ], axis=0)

        total = to_voigt_third(m_total)
        iso = to_voigt_third(m_iso)
        if channel == "isochoric":
            full = iso
        elif channel == "total":
            full = total
        else:
            full = total-iso
        if active is None:
            return full
        indices = np.asarray(active, dtype=int)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices > 5):
            raise ValueError("active Voigt indices are invalid")
        return full[np.ix_(indices, indices, indices)]
