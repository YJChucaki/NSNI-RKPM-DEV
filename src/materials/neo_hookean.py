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

from .linear_elastic import LinearElasticIsotropic
from core.tensor import (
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
       \Psi = \frac{\μ}{2}(J^{-2/3}\operatorname{tr}C-3)
              +\frac{\κ}{2}(\ln J)^2.

    Here ``C = F^T F`` is the right Cauchy--Green tensor, ``J = det(F)``
    and ``μ``, ``κ`` are the shear and bulk moduli.  The PK2 stress
    follows from ``S = 2 dPsi/dC`` (equivalently ``dPsi/dE``):

    .. math::
       S_{\mathrm{iso}} = \μ J^{-2/3}\left(I-\frac{I_1}{3}C^{-1}\right),
       \qquad
       S_{\mathrm{vol}} = \κ \ln J\, C^{-1},
       \qquad I_1 = \operatorname{tr} C.

    The public entry point accepts ``F`` so an inverted configuration cannot
    be hidden by reconstructing ``J`` from ``C = F.T @ F``.
    """

    def __init__(self, μ: float, κ: float):
        if not np.isfinite(μ) or μ <= 0:
            raise ValueError("shear_modulus must be positive and finite")
        if not np.isfinite(κ) or κ <= 0:
            raise ValueError("bulk_modulus must be positive and finite")
        self.shear_modulus = float(μ)
        self.bulk_modulus = float(κ)

    @classmethod
    def from_young_poisson(cls, E: float, ν: float):
        """Create the material from ``E`` and ``nu``.

        ``μ = E/(2(1+nu))``, ``κ = E/(3(1-2nu))``; the restriction
        ``nu < 0.5`` guarantees a positive bulk modulus.
        """
        mat = LinearElasticIsotropic.from_young_poisson(E, ν)
        return cls(mat.shear_modulus, mat.bulk_modulus)

    def evaluate(self, F: np.ndarray) -> MaterialResponse:
        """Evaluate energy, split PK2 stresses and consistent ``dS/dE``."""
        F = np.asarray(F, dtype=float)
        if F.shape != (3, 3):
            raise ValueError("NeoHookean.evaluate expects a 3-by-3 F")
        J = float(np.linalg.det(F))
        if not np.isfinite(J) or J <= 0.0:
            raise ValueError(
                f"F gradient must have positive det_C; J={J}")
        C = F.T @ F
        return self._evaluate_from_c_and_j(C, J)

    def evaluate_plane_strain(self, deformation_gradient_2d: np.ndarray):
        """Evaluate a three-dimensional material under plane strain.

        The 2x2 in-plane gradient is embedded as ``F33 = 1``; the full 3x3
        response is returned so the caller can select the active
        ``[11, 22, 12]`` plane-strain components.
        """
        F = np.asarray(deformation_gradient_2d, dtype=float)
        if F.shape != (2, 2):
            raise ValueError("plane-strain F gradient must be 2-by-2")
        embedded = np.eye(3)
        embedded[:2, :2] = F
        return self.evaluate(embedded)

    def _evaluate_from_c_and_j(
            self, C: np.ndarray, J: float) -> MaterialResponse:
        """Constitutive evaluation from ``C`` and ``J = det(F)``.

        Stress formulas (see the class docstring)::

            S_iso = μ * J^(-2/3) * (I - (I1/3) * C^-1)
            S_vol = κ * ln(J) * C^-1

        The tangent columns are obtained by probing the stress along each
        e_GL-strain basis direction ``delta_e``::

            dS/dE : delta_e  ~  [S(C + 2*delta_E) - S(C)] / |delta_e|

        evaluated analytically (not by finite differences) inside
        ``_iso_tangent_action`` / ``_vol_tangent_action``.
        """
        C = np.asarray(C, dtype=float)
        C_inv = np.linalg.inv(C)
        I1 = float(np.trace(C))
        Jm23 = J**(-2.0/3.0)
        lnJ = np.log(J)
        I3 = np.eye(3)
        μ = self.shear_modulus
        κ = self.bulk_modulus

        energy_iso = 0.5*μ*(Jm23*I1-3.0)
        energy_vol = 0.5*κ*lnJ**2
        stress_iso = μ*Jm23*(
            I3-(I1/3.0)*C_inv)
        stress_vol = κ*lnJ*C_inv

        tangent_iso = np.empty((6, 6))
        tangent_vol = np.empty((6, 6))
        for component in range(6):
            dE = engineering_strain_basis(component)
            tangent_iso[:, component] = stress_to_voigt(self._iso_tangent_action(
                C_inv, I1, Jm23, dE))
            tangent_vol[:, component] = stress_to_voigt(self._vol_tangent_action(
                C_inv, lnJ, dE))

        return MaterialResponse(
            energy_iso=float(energy_iso),
            energy_vol=float(energy_vol),
            second_piola_iso=stress_iso,
            second_piola_vol=stress_vol,
            tangent_iso=tangent_iso,
            tangent_vol=tangent_vol,
            jacobian=J,
        )

    def _iso_tangent_action(
            self,
            C_inv: np.ndarray,
            I1: float,
            Jm23: float,
            dE: np.ndarray) -> np.ndarray:
        """Directional derivative ``dS_iso/dE : delta_E``.

        Linearizing ``S_iso(C)`` with ``delta_C = 2*delta_E`` and
        ``delta J^{-2/3} = -(1/3) J^{-2/3} (C^-1 : delta_C)`` yields::

            dS_iso = μ J^(-2/3) [ -(2/3)(C^-1:delta_C)(I - (I1/3)C^-1)
                                    -(2/3) tr(delta_C) C^-1
                                    +(2 I1/3) C^-1 delta_C C^-1 ].
        """
        contraction = float(np.sum(C_inv*dE))
        inverse_increment_inverse = C_inv @ dE @ C_inv
        result = self.shear_modulus*Jm23*(
            -(2.0/3.0)*contraction*(
                np.eye(3)-(I1/3.0)*C_inv)
            -(2.0/3.0)*np.trace(dE)*C_inv
            +(2.0*I1/3.0)*inverse_increment_inverse)
        return 0.5*(result+result.T)

    def _vol_tangent_action(
            self,
            C_inv: np.ndarray,
            lnJ: float,
            dE: np.ndarray) -> np.ndarray:
        """Directional derivative ``dS_vol/dE : delta_E``.

        With ``delta ln J = (C^-1 : delta_E)`` and ``delta C^-1 =
        -C^-1 delta_C C^-1``, ``delta_C = 2*delta_E``::

            dS_vol = κ [ (C^-1:delta_E) C^-1
                             - 2 ln(J) C^-1 delta_E C^-1 ].
        """
        contraction = float(np.sum(C_inv*dE))
        result = self.bulk_modulus*(
            contraction*C_inv
            - 2.0*lnJ*(C_inv @ dE @ C_inv))
        return 0.5*(result+result.T)

    def iso_tangent_derivative(
            self,
            F: np.ndarray,
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(D_iso)/d(e)`` by a guarded central difference.

        This is intentionally optional: the third derivative is only needed
        by the strictly consistent stress-gradient stabilization tangent.
        """
        return self.tangent_derivative(
            F, channel="isochoric", active=active,
            relative_step=relative_step)

    def tangent_derivative(
            self,
            F: np.ndarray,
            channel: str = "total",
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Return ``d(D_channel)/d(e)``.

        The base implementation uses a guarded central difference (see
        :meth:`tangent_derivative_finite_difference`); materials that provide
        a closed-form third derivative override this method directly.
        """
        return self.tangent_derivative_finite_difference(
            F, channel=channel, active=active,
            relative_step=relative_step)

    def tangent_derivative_finite_difference(
            self,
            F: np.ndarray,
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
        F = np.asarray(F, dtype=float)
        resp = self.evaluate(F)
        E_GL = 0.5*(F.T @ F-np.eye(3))
        e_GL = strain_to_voigt(E_GL)
        active_indices = (
            np.arange(6, dtype=int) if active is None
            else np.asarray(active, dtype=int))
        if active_indices.ndim != 1 or np.any(active_indices < 0) or np.any(active_indices > 5):
            raise ValueError("active Voigt indices are invalid")
        step = relative_step*max(1.0, float(np.linalg.norm(e_GL)))
        base_rows = active_indices
        result = np.empty((active_indices.size, active_indices.size, active_indices.size))
        for local_component, global_component in enumerate(active_indices):
            plus = e_GL.copy()
            minus = e_GL.copy()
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
        _ = resp
        return result

    def _evaluate_from_engineering_strain(self, engineering_strain: np.ndarray):
        """Evaluate the material from a Voigt Green--Lagrange strain vector.

        Uses ``C = I + 2*E`` and ``J = sqrt(det(C))``; the positive
        det_C check rejects inverted trial configurations during the
        finite-difference probing.
        """
        E_GL = strain_from_voigt(engineering_strain)
        C = np.eye(3)+2.0*E_GL
        det_C = float(np.linalg.det(C))
        if not np.isfinite(det_C) or det_C <= 0.0:
            raise ValueError("finite-difference perturbation produced non-positive det(C)")
        return self._evaluate_from_c_and_j(C, np.sqrt(det_C))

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
       U(J)=\frac{\κ}{2}\left[\frac{1}{2}(J^2-1)-\ln J\right].

    This model must remain distinct from the logarithmic-squared volumetric
    energy in ``NeoHookean`` because the two produce different finite-strain
    benchmark responses even when ``μ`` and ``κ`` are identical.
    """

    def _evaluate_from_c_and_j(
            self, C: np.ndarray, J: float) -> MaterialResponse:
        resp = super()._evaluate_from_c_and_j(C, J)
        C = np.asarray(C, dtype=float)
        C_inv = np.linalg.inv(C)
        κ = self.bulk_modulus
        J2 = J*J

        # Volumetric channel of U(J) = κ/2 [(J^2-1)/2 - ln J]:
        #   S_vol = κ/2 (J^2 - 1) C^-1      (since dU/dJ = κ/2 (J - 1/J))
        energy_vol = 0.5*κ*(0.5*(J2-1.0)-np.log(J))
        stress_vol = 0.5*κ*(J2-1.0)*C_inv
        tangent_vol = np.empty((6, 6))
        for component in range(6):
            dE = engineering_strain_basis(component)
            tangent_vol[:, component] = stress_to_voigt(
                self._vol_tangent_action_elguedj(
                    C_inv, J2, dE))

        return MaterialResponse(
            energy_iso=resp.energy_iso,
            energy_vol=float(energy_vol),
            second_piola_iso=resp.second_piola_iso,
            second_piola_vol=stress_vol,
            tangent_iso=resp.tangent_iso,
            tangent_vol=tangent_vol,
            jacobian=resp.jacobian,
        )

    def _vol_tangent_action_elguedj(
            self,
            C_inv: np.ndarray,
            J2: float,
            dE: np.ndarray) -> np.ndarray:
        """Directional derivative of the Elguedj volumetric PK2 stress.

        ``dS_vol = κ [ J^2 (C^-1:delta_E) C^-1
                           - (J^2 - 1) C^-1 delta_E C^-1 ]``.
        """
        contraction = float(np.sum(C_inv*dE))
        result = self.bulk_modulus*(
            J2*contraction*C_inv
            -(J2-1.0)*(C_inv @ dE @ C_inv))
        return 0.5*(result+result.T)


class PunchNeoHookean(NeoHookean):
    r"""Compressible Neo-Hookean law used by Wang et al.'s 3-D punch test.

    .. math::
       \Psi=\frac{\lambda}{2}(\ln J)^2-\μ\ln J
             +\frac{\μ}{2}(\operatorname{tr}C-3).

    The total response follows Wang's energy exactly.  For NSRKPMDEV only,
    ``second_piola_iso`` provides the same decoupled isochoric PK2 channel as
    the project's two-dimensional hyperelastic formulation,

    .. math::
       S_{\mathrm{stab}}^{\mathrm{iso}}
       =\μ J^{-2/3}\left(I-\frac{I_1}{3}C^{-1}\right).

    This stabilization channel is an explicitly selected numerical split; it
    is not an additive energy split of Wang's constitutive law and it is not
    Wang et al.'s deviatoric-Cauchy stabilization.  The complementary channel
    is defined algebraically so their sum remains the exact Wang response.
    """

    def __init__(self, μ: float, κ: float):
        super().__init__(μ, κ)
        # lambda = κ - 2*μ/3 follows from κ = lambda + 2*μ/3.
        self.lame_lambda = self.bulk_modulus-2.0*self.shear_modulus/3.0

    def _evaluate_from_c_and_j(
            self, C: np.ndarray, J: float) -> MaterialResponse:
        C = np.asarray(C, dtype=float)
        C_inv = np.linalg.inv(C)
        I1 = float(np.trace(C))
        lnJ = float(np.log(J))
        Jm23 = J**(-2.0/3.0)
        I3 = np.eye(3)
        μ = self.shear_modulus
        λ = self.lame_lambda

        # S = 2 dPsi/dC = μ I + (lambda ln J - μ) C^-1  (Wang et al.)
        energy = 0.5*λ*lnJ**2-μ*lnJ+0.5*μ*(I1-3.0)
        stress_total = μ*I3+(λ*lnJ-μ)*C_inv
        # Stabilization-only channel: the decoupled isochoric PK2 stress.
        stress_stabilization_iso = μ*Jm23*(
            I3-(I1/3.0)*C_inv)
        tangent_total = np.empty((6, 6))
        tangent_stabilization_iso = np.empty((6, 6))
        for component in range(6):
            dE = engineering_strain_basis(component)
            contraction = float(np.sum(C_inv*dE))
            inverse_increment_inverse = C_inv @ dE @ C_inv
            # dS/dE : delta_E = lambda (C^-1:delta_E) C^-1
            #                 - 2 (lambda ln J - μ) C^-1 delta_E C^-1
            total_action = (
                λ*contraction*C_inv
                - 2.0*(λ*lnJ-μ)*inverse_increment_inverse)
            stabilization_iso_action = self._iso_tangent_action(
                C_inv, I1, Jm23, dE)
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
            jacobian=J)

    def tangent_derivative(
            self,
            F: np.ndarray,
            channel: str = "total",
            active: np.ndarray | None = None,
            relative_step: float = 1.0e-6) -> np.ndarray:
        """Analytic ``d(D_channel)/d(e)`` for the punch Neo-Hookean law.

        Result axes are ``[row, column, component]``; entry
        ``[i, j, k] = d D_ij / d e_k`` for the active Voigt block, with
        ``D = dS/dE`` of the selected channel and ``e`` the e_GL
        Green--Lagrange strain.  The closed form replaces the base-class
        central difference, removing twelve material re-evaluations per call.

        Derivation: with ``E_c`` the e_GL basis tensor ``B_c`` and
        ``C = I + 2E`` (``dC/dE_c = 2 B_c``), each column of ``D`` is the
        action ``A_b = D : B_b``; the third derivative is the product-rule
        derivative of ``A_b`` along ``B_c``,

        .. math::

           H_{abc} = \\frac{\\partial A_b}{\\partial e_c} : B_a,
           \\qquad
           A_b = \\lambda (C^{-1}:B_b) C^{-1}
                 - 2g\\, C^{-1} B_b C^{-1},
           \\qquad g = \\lambda\\ln J - \\μ,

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
        F = np.asarray(F, dtype=float)
        resp = self.evaluate(F)
        C = F.T @ F
        C_inv = np.linalg.inv(C)
        J = resp.jacobian
        lnJ = float(np.log(J))
        I1 = float(np.trace(C))
        Jm23 = J**(-2.0/3.0)
        μ = self.shear_modulus
        λ = self.lame_lambda
        I3 = np.eye(3)
        g = λ*lnJ-μ

        basis = np.asarray(
            [engineering_strain_basis(index) for index in range(6)])
        q = np.einsum("ab,iab->i", C_inv, basis)
        t = np.trace(basis, axis1=1, axis2=2)
        cb = np.einsum("ab,ibc,cd->iad", C_inv, basis, C_inv)
        # All terms are gathered with probe index ``i`` and derivative
        # direction ``j``; ``s[i, j] = C^-1 B_j C^-1 : B_i``.
        s = np.einsum("iab,jab->ij", basis, cb)
        cross = (
            np.einsum("jab,ibc,cd->ijad", cb, basis, C_inv)
            + np.einsum("ab,ibc,jcd->ijad", C_inv, basis, cb))
        m_total = (
            -2.0*λ*np.einsum("ij,ab->ijab", s, C_inv)
            - 2.0*λ*np.einsum("i,jab->ijab", q, cb)
            - 2.0*λ*np.einsum("j,iab->ijab", q, cb)
            + 4.0*g*cross)
        u = I3-(I1/3.0)*C_inv
        w = (
            -(2.0/3.0)*np.einsum("i,ab->iab", q, u)
            -(2.0/3.0)*np.einsum("i,ab->iab", t, C_inv)
            +(2.0*I1/3.0)*cb)
        dw = (
            (4.0/3.0)*np.einsum("ij,ab->ijab", s, u)
            +(4.0/9.0)*np.einsum("i,j,ab->ijab", q, t, C_inv)
            -(4.0/9.0)*np.einsum("i,jab->ijab", q, cb)*I1
            +(4.0/3.0)*np.einsum("i,jab->ijab", t, cb)
            +(4.0/3.0)*np.einsum("j,iab->ijab", t, cb)
            -(4.0*I1/3.0)*cross)
        m_iso = μ*Jm23*(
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
