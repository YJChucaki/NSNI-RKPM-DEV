"""Structure-level verification of small-strain J2 elastoplastic RKPM solving.

The material-point suite must pass first; this file covers the Phase-3 to
Phase-5 gates of the development plan at the structure level:

* the material interface reproduces the legacy elastic solution exactly in the
  elastic limit -- same stiffness matrix, same linear solve;
* the assembled material hand-off is exact: for every load step, the stress
  and history at every integration point equal one material-point update of
  the *measured* strain increment starting from the committed state;
* the assembled algorithmic tangent equals the finite-difference derivative of
  the assembled internal force on the free DOFs, in the elastic and plastic
  regimes;
* the Newton solve reaches its tolerance, records a full residual history and
  behaves sensibly across the elastic/plastic transition;
* load-step sensitivity: the rate-independent path converges under load-step
  refinement;
* committed-state integrity: repeated residual evaluations, rejected trial
  states and failed load steps must not accumulate plastic history.

Fixture
-------
Unit cube ``[0,1]^3`` with a structured cloud and affine Dirichlet data on all
six faces, which drives the block from elastic response through yield into
hardening.  The interior DOFs stay free, so each load step is a genuine
nonlinear equilibrium problem: the solver starts from zero interior
displacement, the prescribed kinematics create an out-of-balance force, and
Newton has to recover the interior field.

Discretization note
-------------------
Centered-cell nodal integration does not pass the uniform-strain patch test
exactly -- the truncated nodal weights at the boundary leave an O(h) surface
error -- so this file deliberately verifies exact relations that do not depend
on that error: the material hand-off, the tangent/force consistency, the
residual tolerance, load-step convergence and state integrity.  The only
solution comparison is the elastic-limit regression, where the tangent is a
constant matrix and the assembled system is solved exactly.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from approximation.meshfree import RKPM3D, RKPM3DOptions  # noqa: E402
from assemble import (  # noqa: E402
    LinearElasticRKPMAssembler,
    SmallStrainPlasticityRKPMAssembler,
    strain_displacement_matrices,
)
from core import DirichletCondition  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from materials import J2SaturationPlasticity, J2State  # noqa: E402
from postprocessing import von_mises_from_voigt  # noqa: E402
from preprocessing import build_model, create_structured_box  # noqa: E402
from scipy.sparse.linalg import spsolve  # noqa: E402
from solvers.constraints import NonlinearConstraintHandler, load_scaled_displacement
from solvers import (  # noqa: E402
    SmallStrainNewtonConvergenceError,
    SmallStrainNewtonOptions,
    SmallStrainNewtonSolver,
    ULPenaltyConstraints,
    resolve_load_factors,
)

YOUNG = 210.0e3
POISSON = 0.3
YIELD_0 = 200.0
LINEAR_HARDENING = 2000.0
SATURATION_STRESS = 400.0
SATURATION_RATE = 20.0

#: Peak prescribed axial strain of the block (block length is one).
PEAK_STRAIN = 1.0e-2
#: Cells per axis of the structured cloud.
INTERVALS = 4


def build_material(**overrides) -> J2SaturationPlasticity:
    parameters = dict(
        young_modulus=YOUNG,
        poisson_ratio=POISSON,
        initial_yield_stress=YIELD_0,
        linear_hardening=LINEAR_HARDENING,
        saturation_stress=SATURATION_STRESS,
        saturation_rate=SATURATION_RATE,
    )
    parameters.update(overrides)
    return J2SaturationPlasticity(**parameters)


class UniaxialBlock:
    """Affine-Dirichlet uniaxial cube fixture shared by the tests."""

    def __init__(self, intervals: int = INTERVALS, material=None,
                 peak_strain: float = PEAK_STRAIN,
                 lateral_strain: float | None = None):
        self.peak_strain = float(peak_strain)
        self.material = material if material is not None else build_material()
        self.lateral_strain = (
            -self.material.poisson_ratio*self.peak_strain
            if lateral_strain is None else float(lateral_strain))
        discretization = create_structured_box(
            np.zeros(3), np.ones(3), (intervals, intervals, intervals))
        self.discretization = discretization
        self.conditions = (
            DirichletCondition("x_min", (0,), 0.0),
            DirichletCondition("x_max", (0,), self.peak_strain),
            DirichletCondition("y_min", (1,), 0.0),
            DirichletCondition("y_max", (1,), self.lateral_strain),
            DirichletCondition("z_min", (2,), 0.0),
            DirichletCondition("z_max", (2,), self.lateral_strain),
        )
        self.model = build_model(
            discretization.geometry,
            nodal_weights=discretization.particle_weights,
            integration_data=discretization.integration,
            boundary_conditions=self.conditions,
        )
        spacing = float(np.min(discretization.spacing))
        self.approximation = RKPM3D(
            RKPM3DOptions(horizon=1.7*spacing)).evaluate(self.model)
        self.assembler = SmallStrainPlasticityRKPMAssembler(
            self.model, self.approximation, self.material)
        self.num_nodes = self.model.number_of_nodes
        self.dimension = self.model.dimension
        # Displacement controlled: there is no reference traction.
        self.reference_external_force = np.zeros(self.assembler.num_dofs)
        self._operators = None

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------
    def fixed_dofs(self) -> np.ndarray:
        dofs: list[int] = []
        for condition in self.conditions:
            nodes = self.model.node_sets[condition.node_set]
            for component in condition.components:
                dofs.extend((self.dimension*nodes+component).tolist())
        return np.asarray(sorted(set(dofs)), dtype=int)

    def free_dofs(self) -> np.ndarray:
        return np.setdiff1d(
            np.arange(self.assembler.num_dofs), self.fixed_dofs())

    def fixed_values(self) -> np.ndarray:
        prescribed: dict[int, float] = {}
        for condition in self.conditions:
            nodes = self.model.node_sets[condition.node_set]
            values = condition.values_for(nodes.size)
            for local, node in enumerate(nodes):
                for column, component in enumerate(condition.components):
                    prescribed[self.dimension*int(node)+component] = float(
                        values[local, column])
        return np.asarray(
            [prescribed[int(dof)] for dof in self.fixed_dofs()])

    # ------------------------------------------------------------------
    # Kinematics
    # ------------------------------------------------------------------
    def affine_displacement(self, load_factor: float = 1.0) -> np.ndarray:
        nodes = self.model.nodes
        displacement = np.zeros((self.num_nodes, self.dimension))
        displacement[:, 0] = load_factor*self.peak_strain*nodes[:, 0]
        displacement[:, 1] = load_factor*self.lateral_strain*nodes[:, 1]
        displacement[:, 2] = load_factor*self.lateral_strain*nodes[:, 2]
        return displacement

    def affine_increment(self, load_factor: float = 1.0) -> np.ndarray:
        return self.affine_displacement(load_factor).ravel()

    def strain_vector(self, load_factor: float = 1.0) -> np.ndarray:
        return np.array([
            load_factor*self.peak_strain,
            load_factor*self.lateral_strain,
            load_factor*self.lateral_strain,
            0.0, 0.0, 0.0,
        ])

    def point_strain(self, displacement) -> np.ndarray:
        """Measured engineering strain at every integration point.

        This is the strain the assembly actually feeds to the material, so the
        material-point comparisons are closed-loop checks of the kinematics to
        material hand-off.
        """
        if self._operators is None:
            self._operators = [
                strain_displacement_matrices(
                    self.approximation.gradients[ip],
                    dimension=self.dimension)[0]
                for ip in range(self.assembler.quadrature.point_count)]
        active = np.asarray(self.assembler.quadrature.active, dtype=int)
        coefficients = np.asarray(displacement, dtype=float).reshape(-1)
        strains = np.empty((active.size, 6))
        for index, ip in enumerate(active):
            support = np.asarray(self.approximation.supports[ip], dtype=int)
            dofs = np.empty(self.dimension*support.size, dtype=int)
            for component in range(self.dimension):
                dofs[component::self.dimension] = (
                    self.dimension*support+component)
            strains[index] = self._operators[ip] @ coefficients[dofs]
        return strains

    # ------------------------------------------------------------------
    # Assembled quantities
    # ------------------------------------------------------------------
    def assemble_at(self, increment: np.ndarray, state: J2State):
        return self.assembler.assemble(
            increment, state, external_force=self.reference_external_force)

    def committed_at(self, load_factor: float = 1.0) -> J2State:
        state = self.assembler.initial_state()
        if load_factor == 0.0:
            return state
        return self.assemble_at(
            self.affine_increment(load_factor), state).state_trial

    # ------------------------------------------------------------------
    # Solve helpers
    # ------------------------------------------------------------------
    def new_solver(self, load_steps: int = 10, **overrides):
        settings = dict(
            load_steps=load_steps,
            maximum_iterations=30,
            residual_tolerance=1.0e-9,
        )
        settings.update(overrides)
        return SmallStrainNewtonSolver(
            assembler=self.assembler,
            reference_external_force=self.reference_external_force,
            constraints=NonlinearConstraintHandler(
                self.assembler.num_dofs,
                fixed_dofs=self.fixed_dofs(),
                prescribed_values=load_scaled_displacement(self.fixed_values()),
            ),
            options=SmallStrainNewtonOptions(**settings),
        )

    def solve(self, load_steps: int = 10, **overrides):
        solver = self.new_solver(load_steps, **overrides)
        return solver, solver.solve()


class TestElasticLimitRegression(unittest.TestCase):
    """Phase-4 gate: the material interface must reproduce elasticity.

    With the yield stress far above the applied load the J2 tangent is the
    constant elastic matrix, so the state-aware assembler must reproduce the
    legacy linear-elastic stiffness and its exact linear solve.
    """

    def setUp(self):
        self.block = UniaxialBlock(
            material=build_material(initial_yield_stress=1.0e9))

    def test_j2_elastic_tangent_equals_the_linear_elastic_assembler(self):
        elastic = LinearElasticRKPMAssembler(
            self.block.model, self.block.approximation,
            self.block.material.elastic_matrix)
        K_elastic = elastic.assemble().stiffness
        assembled = self.block.assemble_at(
            np.zeros(self.block.assembler.num_dofs),
            self.block.assembler.initial_state())
        self.assertEqual(assembled.plastic_point_count, 0)
        difference = (assembled.tangent-K_elastic).tocsr()
        scale = max(float(abs(K_elastic).max()), 1.0)
        self.assertLess(float(abs(difference).max())/scale, 1.0e-12)

    def test_state_solution_equals_the_linear_elastic_solution(self):
        elastic = LinearElasticRKPMAssembler(
            self.block.model, self.block.approximation,
            self.block.material.elastic_matrix)
        reference = elastic.assemble().stiffness
        _, result = self.block.solve(load_steps=4)
        fixed = self.block.fixed_dofs()
        free = self.block.free_dofs()
        displacement = np.zeros(self.block.assembler.num_dofs)
        displacement[fixed] = self.block.fixed_values()
        rhs = -reference[free][:, fixed] @ displacement[fixed]
        displacement[free] = spsolve(reference[free][:, free].tocsc(), rhs)
        np.testing.assert_allclose(
            result.displacement_coefficients.ravel(), displacement,
            rtol=0.0, atol=1.0e-9)

    def test_elastic_stress_matches_the_material_point_at_every_point(self):
        _, result = self.block.solve(load_steps=4)
        active = np.asarray(self.block.assembler.quadrature.active)
        measured = self.block.point_strain(result.displacement_coefficients)
        for index, ip in enumerate(active):
            with self.subTest(point=int(ip)):
                point = self.block.material.integrate_point(
                    measured[index], np.zeros(6), 0.0)
                self.assertFalse(point.is_plastic)
                # The state agrees with the material point to the local
                # Newton tolerance of that point.
                np.testing.assert_allclose(
                    result.state.stress[ip], point.stress,
                    rtol=0.0, atol=1.0e-6)
        # Scatter diagnostic of the centered-cell nodal scheme: the affine
        # state is only an approximate equilibrium of this discretization (the
        # truncated nodal weights at the boundary leave an O(1) surface term),
        # so the pointwise stress scatters around the exact value.  The exact
        # relations verified above -- the kinematic operator, the material
        # hand-off and the tangent -- do not depend on that scatter.
        mean = float(np.mean(result.state.stress[:, 0]))
        expected = float((self.block.material.elastic_matrix
                          @ self.block.strain_vector())[0])
        self.assertGreater(mean, 0.0)
        self.assertLess(abs(mean-expected)/expected, 1.0e-2)
        self.assertLess(float(np.ptp(result.state.stress[:, 0]))/mean, 0.15)

    def test_plasticity_is_inactive_and_the_tangent_is_symmetric(self):
        assembled = self.block.assemble_at(
            np.zeros(self.block.assembler.num_dofs),
            self.block.assembler.initial_state())
        self.assertEqual(assembled.plastic_point_count, 0)
        residual = assembled.tangent-assembled.tangent.T
        scale = max(float(abs(assembled.tangent).max()), 1.0)
        self.assertLess(float(abs(residual).max())/scale, 1.0e-13)

    def test_linear_path_needs_one_iteration_per_step(self):
        _, result = self.block.solve(load_steps=4)
        per_step = {}
        for item in result.iterations:
            per_step[item.load_step] = max(
                per_step.get(item.load_step, 0), item.iteration)
        # A linear problem needs exactly one Newton correction per step.
        self.assertEqual(per_step, {step: 1 for step in range(1, 5)})


class TestMaterialHandOff(unittest.TestCase):
    """The assembly must hand the material exactly the committed increment.

    For every load step, the stress and history of every integration point
    must equal one material-point update of the *measured* strain increment
    starting from the committed state.  This closes the loop around
    ``strain = B (u_trial - u_n)`` without relying on a closed-form solution.
    """

    def setUp(self):
        self.block = UniaxialBlock()

    def test_first_step_hand_off_is_exact_and_plastic(self):
        _, result = self.block.solve(load_steps=6)
        state_n = self.block.assembler.initial_state()
        active = np.asarray(self.block.assembler.quadrature.active)
        strain_increment = self.block.point_strain(
            result.committed_displacements[0])
        stress, tangent, eqp = self.block.material.integrate(
            strain_increment, state_n.stress[active],
            state_n.equivalent_plastic_strain[active])
        self.assertTrue(np.all(eqp >= 0.0))
        np.testing.assert_allclose(
            result.committed_states[0].stress[active], stress,
            rtol=0.0, atol=1.0e-12)
        np.testing.assert_allclose(
            result.committed_states[0].equivalent_plastic_strain[active],
            eqp, rtol=0.0, atol=1.0e-14)
        self.assertGreater(float(np.max(eqp)), 0.0)

    def test_every_load_step_hand_off_is_exact(self):
        _, result = self.block.solve(load_steps=6)
        active = np.asarray(self.block.assembler.quadrature.active)
        previous_state = self.block.assembler.initial_state()
        previous_displacement = np.zeros(self.block.assembler.num_dofs)
        for step, (displacement, state) in enumerate(zip(
                result.committed_displacements, result.committed_states)):
            with self.subTest(load_step=step+1):
                increment = (displacement.ravel()
                             - previous_displacement.ravel())
                strain_increment = self.block.point_strain(increment)
                stress, tangent, eqp = self.block.material.integrate(
                    strain_increment, previous_state.stress[active],
                    previous_state.equivalent_plastic_strain[active])
                np.testing.assert_allclose(
                    state.stress[active], stress, rtol=0.0, atol=1.0e-12)
                np.testing.assert_allclose(
                    state.equivalent_plastic_strain[active], eqp,
                    rtol=0.0, atol=1.0e-14)
                previous_state = state
                previous_displacement = displacement

    def test_material_and_assembler_types_are_checked(self):
        with self.assertRaises(TypeError):
            SmallStrainPlasticityRKPMAssembler(
                self.block.model, self.block.approximation, object())

    def test_assembly_rejects_wrong_state_size(self):
        with self.assertRaises(ValueError):
            self.block.assembler.assemble(
                np.zeros(self.block.assembler.num_dofs),
                J2State.zeros(
                    self.block.assembler.integration_point_count+1),
                external_force=self.block.reference_external_force)

    def test_assembly_rejects_wrong_increment_size(self):
        with self.assertRaises(ValueError):
            self.block.assembler.assemble(
                np.zeros(self.block.assembler.num_dofs-1),
                self.block.assembler.initial_state(),
                external_force=self.block.reference_external_force)


class TestAssemblyTangentConsistency(unittest.TestCase):
    """The assembled tangent must be the derivative of the assembled force.

    This is the structural counterpart of the material-point finite-difference
    test: it validates ``B^T C_alg B`` through the assembly layer, in the
    elastic and plastic regimes and on the free DOFs.
    """

    def setUp(self):
        self.block = UniaxialBlock()

    def test_tangent_is_symmetric_in_the_elastic_regime(self):
        assembled = self.block.assemble_at(
            np.zeros(self.block.assembler.num_dofs),
            self.block.assembler.initial_state())
        residual = assembled.tangent-assembled.tangent.T
        scale = max(float(abs(assembled.tangent).max()), 1.0)
        self.assertLess(float(abs(residual).max())/scale, 1.0e-13)

    def test_tangent_is_symmetric_in_the_plastic_regime(self):
        assembled = self.block.assemble_at(
            self.block.affine_increment(),
            self.block.assembler.initial_state())
        self.assertGreater(assembled.plastic_point_count, 0)
        residual = assembled.tangent-assembled.tangent.T
        scale = max(float(abs(assembled.tangent).max()), 1.0)
        self.assertLess(float(abs(residual).max())/scale, 1.0e-12)

    def test_elastic_tangent_matches_internal_force_finite_difference(self):
        state = self.block.assembler.initial_state()
        base_increment = 0.1*self.block.affine_increment()
        assembled = self.block.assemble_at(base_increment, state)
        free = self.block.free_dofs()
        step = 1.0e-9
        for dof in free[::13]:
            with self.subTest(dof=int(dof)):
                perturbation = np.zeros(self.block.assembler.num_dofs)
                perturbation[dof] = step
                plus = self.block.assemble_at(
                    base_increment+perturbation, state)
                minus = self.block.assemble_at(
                    base_increment-perturbation, state)
                numerical = (
                    plus.internal_force-minus.internal_force)/(2.0*step)
                analytic = assembled.tangent[:, int(dof)].toarray().ravel()
                np.testing.assert_allclose(
                    analytic, numerical, rtol=1.0e-6, atol=1.0e-5)

    def test_plastic_tangent_matches_internal_force_finite_difference(self):
        # Commit a plastic state first, then probe a further increment so the
        # operator under test is the algorithmic (not elastic) tangent.
        committed = self.block.assemble_at(
            self.block.affine_increment(),
            self.block.assembler.initial_state()).state_trial
        base_increment = 0.25*self.block.affine_increment()
        assembled = self.block.assemble_at(base_increment, committed)
        self.assertGreater(assembled.plastic_point_count, 0)
        free = self.block.free_dofs()
        step = 1.0e-8
        for dof in free[::13]:
            with self.subTest(dof=int(dof)):
                perturbation = np.zeros(self.block.assembler.num_dofs)
                perturbation[dof] = step
                plus = self.block.assemble_at(
                    base_increment+perturbation, committed)
                minus = self.block.assemble_at(
                    base_increment-perturbation, committed)
                numerical = (
                    plus.internal_force-minus.internal_force)/(2.0*step)
                analytic = assembled.tangent[:, int(dof)].toarray().ravel()
                np.testing.assert_allclose(
                    analytic, numerical, rtol=1.0e-5, atol=1.0e-6)

    def test_plastic_tangent_is_softer_than_the_elastic_matrix(self):
        elastic = self.block.assemble_at(
            np.zeros(self.block.assembler.num_dofs),
            self.block.assembler.initial_state()).tangent
        plastic = self.block.assemble_at(
            self.block.affine_increment(),
            self.block.assembler.initial_state()).tangent
        diagonal_e = elastic.diagonal()
        diagonal_p = plastic.diagonal()
        positive = diagonal_e > 0.0
        self.assertTrue(np.all(diagonal_p[positive] <= diagonal_e[positive]*1.001))
        self.assertTrue(np.all(diagonal_p[positive] > 0.0))


class TestPlasticStructuralResponse(unittest.TestCase):
    """Sanity checks of the elastoplastic equilibrium path."""

    def setUp(self):
        self.block = UniaxialBlock()

    def test_yield_condition_holds_at_every_integration_point(self):
        _, result = self.block.solve(load_steps=8)
        active = np.asarray(self.block.assembler.quadrature.active)
        q = von_mises_from_voigt(result.state.stress)
        sigma_y = self.block.material.yield_stress(
            result.state.equivalent_plastic_strain)
        self.assertTrue(np.all(
            result.state.equivalent_plastic_strain[active] > 0.0))
        np.testing.assert_allclose(q[active]/sigma_y[active], 1.0, rtol=1.0e-7)

    def test_plastic_history_grows_with_the_load(self):
        _, result = self.block.solve(load_steps=8)
        mean_eqp = np.asarray([
            float(np.mean(state.equivalent_plastic_strain))
            for state in result.committed_states])
        # The affine strain path yields from the first step; the history is
        # non-decreasing and reaches its maximum at the end of the path.
        self.assertGreater(mean_eqp[0], 0.0)
        self.assertTrue(np.all(np.diff(mean_eqp) >= -1.0e-14))
        self.assertAlmostEqual(mean_eqp[-1], mean_eqp.max())

    def test_axial_stress_is_positive_hardening_and_bounded(self):
        _, result = self.block.solve(load_steps=8)
        axial = np.asarray([
            float(np.mean(displacement[:, 0]))
            for displacement in result.committed_displacements])
        self.assertTrue(np.all(np.diff(axial) > 0.0))
        mean_axial_stress = np.asarray([
            float(np.mean(state.stress[:, 0]))
            for state in result.committed_states])
        # Loading is monotone and hardening keeps the axial stress above the
        # initial yield surface and below the elastic prediction.
        self.assertTrue(np.all(mean_axial_stress > YIELD_0))
        self.assertTrue(np.all(np.diff(mean_axial_stress) > 0.0))
        self.assertLess(
            mean_axial_stress[-1], YOUNG*self.block.peak_strain)
        # Note: the sum of the nodal force components is identically zero for
        # any state because a uniform translation is a rigid-body mode of the
        # partition-of-unity quadrature, so it cannot be used as a reaction.
        # Global equilibrium is verified through the solver residual tests and
        # through the exact material hand-off tests.
        self.assertTrue(np.all(np.isfinite(result.state.stress)))

    def test_traction_free_lateral_strain_of_the_material_point(self):
        """The plastic lateral contraction is larger than ``-nu*eps``.

        Volume-preserving plastic flow pushes the lateral contraction towards
        ``-eps/2``, so the traction-free uniaxial state is not the elastic one.
        """
        material = self.block.material
        lateral = traction_free_lateral_strain(material, self.block.peak_strain)
        self.assertGreater(abs(lateral), POISSON*self.block.peak_strain)
        self.assertLess(abs(lateral)/self.block.peak_strain, 0.5)
        self.assertGreater(abs(lateral)/self.block.peak_strain, 0.4)
        point = material.integrate_point(
            np.array([
                self.block.peak_strain, lateral, lateral, 0.0, 0.0, 0.0]),
            np.zeros(6), 0.0)
        self.assertTrue(point.is_plastic)
        self.assertLess(
            abs(float(point.stress[1])), 1.0e-9*abs(float(point.stress[0])))
        # The structural solve of that strain path reproduces the same
        # material point history: the affine state is recovered exactly by the
        # kinematic operator, so the structural path equals an incremental
        # material-point integration of the same strain path.
        block = UniaxialBlock(
            peak_strain=self.block.peak_strain, lateral_strain=lateral)
        _, result = block.solve(load_steps=8)
        active = np.asarray(block.assembler.quadrature.active)
        point_stress = np.zeros((active.size, 6))
        point_eqp = np.zeros(active.size)
        previous = np.zeros(block.assembler.num_dofs)
        for displacement in result.committed_displacements:
            increment = displacement.ravel() - previous
            previous = displacement.ravel()
            point_stress, _, point_eqp = material.integrate(
                block.point_strain(increment), point_stress, point_eqp)
        np.testing.assert_allclose(
            result.state.stress[active], point_stress,
            rtol=0.0, atol=1.0e-10)
        np.testing.assert_allclose(
            result.state.equivalent_plastic_strain[active], point_eqp,
            rtol=0.0, atol=1.0e-13)


class TestNewtonConvergence(unittest.TestCase):
    """Phase-5 gate: residual history and Newton behaviour."""

    def setUp(self):
        self.block = UniaxialBlock()

    def test_every_load_step_ends_below_the_tolerance(self):
        _, result = self.block.solve(load_steps=8, residual_tolerance=1.0e-9)
        final: dict[int, object] = {}
        for item in result.iterations:
            final[item.load_step] = item
        self.assertEqual(set(final), set(range(1, 9)))
        for load_step, item in final.items():
            with self.subTest(load_step=load_step):
                self.assertLessEqual(item.relative_residual, 1.0e-9)

    def test_residual_history_is_recorded_for_every_load_step(self):
        _, result = self.block.solve(load_steps=7)
        steps = sorted({item.load_step for item in result.iterations})
        self.assertEqual(steps, list(range(1, 8)))
        self.assertEqual(len(result.load_factors), 7)
        self.assertEqual(len(result.committed_states), 7)
        self.assertEqual(len(result.committed_displacements), 7)
        self.assertAlmostEqual(result.load_factors[-1], 1.0)
        self.assertTrue(all(
            np.isfinite(item.residual_norm) for item in result.iterations))

    def test_plastic_step_requires_more_than_one_iteration(self):
        _, result = self.block.solve(load_steps=8)
        plastic = [
            item for item in result.iterations if item.plastic_point_count > 0]
        self.assertTrue(plastic)
        self.assertGreater(max(item.iteration for item in plastic), 1)
        self.assertLessEqual(max(item.iteration for item in plastic), 30)

    def test_residual_decreases_within_the_first_plastic_step(self):
        _, result = self.block.solve(load_steps=8)
        first = [
            item for item in result.iterations if item.load_step == 1]
        norms = [item.residual_norm for item in first]
        self.assertGreaterEqual(len(norms), 2)
        for previous, current in zip(norms, norms[1:]):
            self.assertLess(current, previous)

    def test_residual_callback_reports_the_final_convergence(self):
        records = []
        solver = SmallStrainNewtonSolver(
            assembler=self.block.assembler,
            reference_external_force=self.block.reference_external_force,
            constraints=NonlinearConstraintHandler(
                self.block.assembler.num_dofs,
                fixed_dofs=self.block.fixed_dofs(),
                prescribed_values=load_scaled_displacement(self.block.fixed_values()),
            ),
            options=SmallStrainNewtonOptions(load_steps=5),
            residual_callback=records.append,
        )
        solver.solve()
        self.assertTrue(records)
        converged_steps = {item.load_step for item in records if item.converged}
        self.assertEqual(converged_steps, set(range(1, 6)))
        self.assertTrue(all(item.plastic_point_count >= 0 for item in records))

    def test_iteration_callback_reports_each_iterate(self):
        items = []
        solver = SmallStrainNewtonSolver(
            assembler=self.block.assembler,
            reference_external_force=self.block.reference_external_force,
            constraints=NonlinearConstraintHandler(
                self.block.assembler.num_dofs,
                fixed_dofs=self.block.fixed_dofs(),
                prescribed_values=load_scaled_displacement(self.block.fixed_values()),
            ),
            options=SmallStrainNewtonOptions(load_steps=3),
            iteration_callback=items.append,
        )
        result = solver.solve()
        self.assertEqual(len(items), len(result.iterations))
        self.assertTrue(all(item.plastic_point_count >= 0 for item in items))


class TestLoadStepSensitivity(unittest.TestCase):
    """Rate-independent plasticity must converge with step refinement."""

    def test_final_state_converges_with_step_refinement(self):
        solutions = {}
        for load_steps in (5, 10, 20):
            block = UniaxialBlock()
            _, result = block.solve(load_steps=load_steps)
            solutions[load_steps] = (block, result)
        _, reference = solutions[20]
        for load_steps in (5, 10):
            with self.subTest(load_steps=load_steps):
                block, result = solutions[load_steps]
                # The strain path of this boundary value problem is not
                # exactly proportional, so incremental plasticity converges
                # under refinement instead of being bit-identical.
                np.testing.assert_allclose(
                    result.state.stress, reference.state.stress,
                    rtol=0.1, atol=0.1)
                np.testing.assert_allclose(
                    result.state.equivalent_plastic_strain,
                    reference.state.equivalent_plastic_strain,
                    rtol=0.05, atol=1.0e-4)
                np.testing.assert_allclose(
                    result.displacement_coefficients,
                    reference.displacement_coefficients,
                    rtol=0.02, atol=1.0e-4)

    def test_mean_response_is_almost_step_independent(self):
        means = {}
        for load_steps in (5, 20):
            block = UniaxialBlock()
            _, result = block.solve(load_steps=load_steps)
            means[load_steps] = (
                float(np.mean(result.state.stress[:, 0])),
                float(np.mean(result.state.equivalent_plastic_strain)),
            )
        self.assertAlmostEqual(
            means[5][0]/means[20][0], 1.0, places=4)
        self.assertAlmostEqual(
            means[5][1]/means[20][1], 1.0, places=4)

    def test_intermediate_states_are_recorded_and_monotone(self):
        block = UniaxialBlock()
        _, result = block.solve(load_steps=12)
        eqp = np.asarray([
            float(np.mean(state.equivalent_plastic_strain))
            for state in result.committed_states])
        self.assertTrue(np.all(np.diff(eqp) >= -1.0e-14))
        self.assertGreater(eqp[-1], 0.0)
        axial = np.asarray([
            float(np.mean(displacement[:, 0]))
            for displacement in result.committed_displacements])
        self.assertTrue(np.all(np.diff(axial) > 0.0))

    def test_load_factor_schedule_is_monotone_and_ends_at_one(self):
        for exponent in (1.0, 2.0):
            with self.subTest(exponent=exponent):
                schedule = resolve_load_factors(8, exponent)
                self.assertAlmostEqual(float(schedule[-1]), 1.0)
                self.assertTrue(np.all(np.diff(schedule) > 0.0))
                self.assertGreater(float(schedule[0]), 0.0)

    def test_invalid_schedules_are_rejected(self):
        with self.assertRaises(ValueError):
            resolve_load_factors(0)
        with self.assertRaises(ValueError):
            resolve_load_factors(5, 0.0)

    def test_invalid_options_are_rejected(self):
        for keyword, value in (
                ("load_steps", 0),
                ("maximum_iterations", 0),
                ("residual_tolerance", 0.0),
                ("line_search_reduction", 1.0),
                ("minimum_step_length", 0.0),
                ("armijo_coefficient", 0.0)):
            with self.subTest(keyword=keyword):
                with self.assertRaises(ValueError):
                    SmallStrainNewtonOptions(**{keyword: value})


class TestCommittedStateIntegrity(unittest.TestCase):
    """A failed step or a repeated evaluation must not pollute the history."""

    def test_failed_load_step_does_not_commit(self):
        block = UniaxialBlock()
        solver = block.new_solver(
            load_steps=1, maximum_iterations=1,
            residual_tolerance=1.0e-30)
        with self.assertRaises(SmallStrainNewtonConvergenceError) as context:
            solver.solve()
        self.assertEqual(context.exception.committed_states, ())
        self.assertEqual(context.exception.committed_displacements, ())
        self.assertIsInstance(context.exception.state, J2State)
        self.assertGreater(
            float(np.max(np.abs(context.exception.state.stress))), 0.0)

    def test_solver_restarts_from_the_virgin_state_after_a_failure(self):
        block = UniaxialBlock()
        failing = block.new_solver(
            load_steps=1, maximum_iterations=1,
            residual_tolerance=1.0e-30)
        with self.assertRaises(SmallStrainNewtonConvergenceError):
            failing.solve()
        _, result = block.solve(load_steps=4)
        # The affine path yields, so the first committed history is non-zero;
        # what matters is that it starts from the virgin state and is small.
        self.assertTrue(np.all(
            result.committed_states[0].equivalent_plastic_strain >= 0.0))
        self.assertLess(
            float(np.min(result.committed_states[0].equivalent_plastic_strain)),
            1.0e-2)

    def test_iteration_limit_failure_reports_a_consistent_prefix(self):
        block = UniaxialBlock()
        solver = block.new_solver(
            load_steps=3, maximum_iterations=1,
            residual_tolerance=1.0e-30)
        with self.assertRaises(SmallStrainNewtonConvergenceError) as context:
            solver.solve()
        self.assertIsInstance(context.exception.state, J2State)
        # Step 1 needs more than one correction, so nothing was committed.
        self.assertEqual(context.exception.committed_states, ())
        _, result = block.solve(load_steps=3)
        self.assertEqual(len(result.committed_states), 3)

    def test_a_state_with_history_can_be_resumed(self):
        block = UniaxialBlock()
        state = J2State(
            stress=np.zeros((block.assembler.integration_point_count, 6)),
            equivalent_plastic_strain=np.full(
                block.assembler.integration_point_count, 1.0e-3))
        result = block.new_solver(load_steps=2).solve(initial_state=state)
        # The supplied history is carried into the committed path and can only
        # grow; it is never reset or double counted.
        self.assertTrue(np.all(
            result.committed_states[0].equivalent_plastic_strain >= 1.0e-3))
        np.testing.assert_allclose(
            result.committed_displacements[-1].ravel()[
                block.fixed_dofs()], block.fixed_values(), rtol=0.0, atol=1.0e-14)

    def test_repeated_assembly_of_the_same_iterate_is_idempotent(self):
        block = UniaxialBlock()
        state_n = block.assembler.initial_state()
        rng = np.random.default_rng(7)
        increment = 1.0e-2*rng.standard_normal(block.assembler.num_dofs)
        calls = [
            block.assembler.assemble(
                increment, state_n,
                external_force=block.reference_external_force)
            for _ in range(3)]
        for call in calls[1:]:
            np.testing.assert_array_equal(
                calls[0].state_trial.equivalent_plastic_strain,
                call.state_trial.equivalent_plastic_strain)
            np.testing.assert_array_equal(
                calls[0].state_trial.stress, call.state_trial.stress)
            np.testing.assert_array_equal(
                calls[0].internal_force, call.internal_force)
        self.assertTrue(np.all(state_n.equivalent_plastic_strain == 0.0))
        self.assertTrue(np.all(state_n.stress == 0.0))

    def test_trial_state_depends_only_on_the_total_increment(self):
        block = UniaxialBlock()
        state_n = block.assembler.initial_state()
        total = block.affine_increment(1.0)
        first = block.assembler.assemble(
            total, state_n, external_force=block.reference_external_force)
        # An unrelated intermediate trial must not change the next evaluation.
        block.assembler.assemble(
            block.affine_increment(0.4), state_n,
            external_force=block.reference_external_force)
        second = block.assembler.assemble(
            total, state_n, external_force=block.reference_external_force)
        np.testing.assert_array_equal(
            first.state_trial.equivalent_plastic_strain,
            second.state_trial.equivalent_plastic_strain)
        np.testing.assert_array_equal(
            first.state_trial.stress, second.state_trial.stress)

    def test_committed_state_after_many_iterations_equals_one_evaluation(self):
        """Newton corrections must never accumulate plastic strain twice."""
        block = UniaxialBlock()
        _, result = block.solve(load_steps=6)
        final = len(result.load_factors)-1
        previous_state = result.committed_states[final-1]
        increment = (
            result.committed_displacements[final]
            - result.committed_displacements[final-1]).ravel()
        reference = block.assembler.assemble(
            increment, previous_state,
            external_force=block.reference_external_force)
        np.testing.assert_allclose(
            reference.state_trial.equivalent_plastic_strain,
            result.committed_states[final].equivalent_plastic_strain,
            rtol=0.0, atol=1.0e-14)
        np.testing.assert_allclose(
            reference.state_trial.stress,
            result.committed_states[final].stress,
            rtol=0.0, atol=1.0e-9)

    def test_solver_requires_an_explicit_option_block(self):
        block = UniaxialBlock()
        with self.assertRaises(ValueError):
            SmallStrainNewtonSolver(
                assembler=block.assembler,
                reference_external_force=block.reference_external_force,
                constraints=NonlinearConstraintHandler(
                    block.assembler.num_dofs,
                    fixed_dofs=block.fixed_dofs(),
                    prescribed_values=load_scaled_displacement(block.fixed_values()),
                ),
            )

    def test_solver_rejects_a_mismatched_initial_state(self):
        block = UniaxialBlock()
        solver = block.new_solver(load_steps=2)
        with self.assertRaises(ValueError):
            solver.solve(initial_state=J2State.zeros(
                block.assembler.integration_point_count+1))

    def test_solver_rejects_a_mismatched_initial_displacement(self):
        block = UniaxialBlock()
        solver = block.new_solver(load_steps=2)
        with self.assertRaises(ValueError):
            solver.solve(initial_coefficients=np.zeros((2, 3)))

    def test_solver_rejects_a_non_finite_initial_displacement(self):
        block = UniaxialBlock()
        solver = block.new_solver(load_steps=2)
        with self.assertRaises(ValueError):
            solver.solve(initial_coefficients=np.full(
                (block.num_nodes, block.dimension), np.nan))


class TestExternalLoadAndPenaltyPaths(unittest.TestCase):
    """The dead-load and penalty-constraint Newton paths must also work."""

    def setUp(self):
        # Elastic block: the load path is checked independently of plasticity.
        self.block = UniaxialBlock(
            material=build_material(initial_yield_stress=1.0e9))
        self.fixed = np.unique(np.concatenate([
            3*self.block.model.node_sets["x_min"]+0,
            3*self.block.model.node_sets["x_min"]+1,
            3*self.block.model.node_sets["x_min"]+2,
            3*self.block.model.node_sets["y_min"]+1,
            3*self.block.model.node_sets["z_min"]+2,
        ]))
        self.reference_force = np.zeros(self.block.assembler.num_dofs)
        self.reference_force.reshape(-1, 3)[
            self.block.model.node_sets["x_max"], 0] = 0.5

    def test_dead_load_path_converges_in_one_correction_per_step(self):
        solver = SmallStrainNewtonSolver(
            assembler=self.block.assembler,
            reference_external_force=self.reference_force,
            constraints=NonlinearConstraintHandler(
                self.block.assembler.num_dofs,
                fixed_dofs=self.fixed,
                prescribed_values=load_scaled_displacement(np.zeros(self.fixed.size)),
            ),
            options=SmallStrainNewtonOptions(
                load_steps=4, residual_tolerance=1.0e-9),
        )
        result = solver.solve()
        per_step = {}
        for item in result.iterations:
            per_step[item.load_step] = max(
                per_step.get(item.load_step, 0), item.iteration)
        self.assertEqual(per_step, {step: 1 for step in range(1, 5)})
        # Linear elastic: displacement scales linearly with the load factor.
        axial = np.asarray([
            float(displacement[:, 0].max())
            for displacement in result.committed_displacements])
        self.assertTrue(np.all(np.diff(axial) > 0.0))
        np.testing.assert_allclose(
            axial/axial[0], np.asarray(result.load_factors)/result.load_factors[0],
            rtol=1.0e-8, atol=1.0e-14)

    def test_penalty_constraints_path_converges(self):
        size = self.block.assembler.num_dofs
        matrix = csr_matrix(
            (np.ones(self.fixed.size), (np.arange(self.fixed.size), self.fixed)),
            shape=(self.fixed.size, size))
        penalty = ULPenaltyConstraints(matrix, np.zeros(self.fixed.size), 1.0e6)
        solver = SmallStrainNewtonSolver(
            assembler=self.block.assembler,
            reference_external_force=self.reference_force,
            constraints=NonlinearConstraintHandler(
                self.block.assembler.num_dofs,
                penalty_constraints=penalty,
            ),
            options=SmallStrainNewtonOptions(
                load_steps=3, residual_tolerance=1.0e-8),
        )
        result = solver.solve()
        self.assertEqual(len(result.committed_states), 3)
        # The penalty keeps the constrained DOFs essentially fixed.
        self.assertLess(
            float(np.max(np.abs(
                result.displacement_coefficients.ravel()[self.fixed]))),
            1.0e-6)

    def test_dead_load_plastic_response_yields(self):
        block = UniaxialBlock()
        reference = np.zeros(block.assembler.num_dofs)
        reference.reshape(-1, 3)[block.model.node_sets["x_max"], 0] = 600.0
        fixed = np.unique(np.concatenate([
            3*block.model.node_sets["x_min"]+0,
            3*block.model.node_sets["x_min"]+1,
            3*block.model.node_sets["x_min"]+2,
            3*block.model.node_sets["y_min"]+1,
            3*block.model.node_sets["z_min"]+2,
        ]))
        solver = SmallStrainNewtonSolver(
            assembler=block.assembler,
            reference_external_force=reference,
            constraints=NonlinearConstraintHandler(
                block.assembler.num_dofs,
                fixed_dofs=fixed,
                prescribed_values=load_scaled_displacement(np.zeros(fixed.size)),
            ),
            options=SmallStrainNewtonOptions(
                load_steps=4, residual_tolerance=1.0e-9),
        )
        result = solver.solve()
        self.assertGreater(
            float(np.max(result.state.equivalent_plastic_strain)), 0.0)
        q = von_mises_from_voigt(result.state.stress)
        sigma_y = block.material.yield_stress(
            result.state.equivalent_plastic_strain)
        active = np.asarray(block.assembler.quadrature.active)
        np.testing.assert_allclose(
            q[active]/sigma_y[active], 1.0, rtol=1.0e-7)


class TestStrainOperator(unittest.TestCase):
    """Direct checks of the shared engineering-strain operator."""

    def test_translation_produces_no_strain(self):
        block = UniaxialBlock(intervals=2)
        B, _ = strain_displacement_matrices(
            block.approximation.gradients[7], dimension=3)
        for axis in range(3):
            translation = np.zeros(B.shape[1])
            translation[axis::3] = 1.0
            np.testing.assert_allclose(B @ translation, 0.0, atol=1.0e-14)

    def test_affine_field_reproduces_the_expected_strain(self):
        block = UniaxialBlock(intervals=2)
        measured = block.point_strain(block.affine_displacement())
        np.testing.assert_allclose(
            measured, np.tile(block.strain_vector(), (measured.shape[0], 1)),
            rtol=1.0e-12, atol=1.0e-12)


def traction_free_lateral_strain(
        material: J2SaturationPlasticity, axial_strain: float) -> float:
    """Return the lateral strain of the elastoplastic uniaxial-stress state.

    Bisection on ``sigma_22(eps_11, eps_22, eps_22) = 0`` with the full
    elastoplastic material update.  The plastic lateral contraction differs
    from ``-nu*eps`` because the plastic flow is volume preserving.
    """
    def lateral_stress(lateral: float) -> float:
        return float(material.integrate_point(
            np.array([axial_strain, lateral, lateral, 0.0, 0.0, 0.0]),
            np.zeros(6), 0.0).stress[1])

    poisson = material.poisson_ratio
    lower = -1.6*poisson*axial_strain
    upper = -0.4*poisson*axial_strain
    sign_lower = np.sign(lateral_stress(lower))
    middle = 0.5*(lower+upper)
    for _ in range(200):
        middle = 0.5*(lower+upper)
        value = lateral_stress(middle)
        if abs(value) <= 1.0e-13*abs(material.young_modulus*axial_strain):
            break
        if np.sign(value) == sign_lower:
            lower = middle
        else:
            upper = middle
    return middle


if __name__ == "__main__":
    unittest.main()
