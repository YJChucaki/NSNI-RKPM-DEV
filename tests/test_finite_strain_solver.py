"""Global continuation and committed-state checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from materials import (  # noqa: E402
    FiniteStrainMaterialIntegrationError,
    InvalidMaterialStateError,
)
from solvers import (  # noqa: E402
    FiniteStrainExternalLoad,
    FiniteStrainNewtonOptions,
    FiniteStrainPlasticityNewtonSolver,
    NonlinearConstraintHandler,
    dead_external_load,
)
from tests.test_finite_strain_assembly import fixture, nirkpm_fixture  # noqa: E402


class TestFiniteStrainSolver(unittest.TestCase):
    def test_load_path_commits_only_converged_material_states(self):
        assembler = fixture()
        target = np.zeros((2, 3)); target[1, 0] = 0.2
        reference_force = assembler.assemble(
            target, assembler.initial_state()).internal_force
        constraints = NonlinearConstraintHandler(
            6, fixed_dofs=np.array([0, 1, 2, 4, 5]),
            prescribed_values=np.zeros(5))
        solver = FiniteStrainPlasticityNewtonSolver(
            assembler, constraints=constraints,
            external_load=dead_external_load(reference_force),
            options=FiniteStrainNewtonOptions(maximum_iterations=40))
        result = solver.solve(np.linspace(0.25, 1.0, 4))
        np.testing.assert_allclose(result.committed_step.coefficients, target, atol=1.0e-8)
        self.assertGreater(result.committed_step.state.equivalent_plastic_strain[0], 0.0)
        self.assertEqual(len(result.rejected_attempts), 0)
        self.assertEqual(result.accepted_steps[0].path_parameter, 0.0)
        self.assertLess(result.iterations[-1].relative_residual, 1.0e-8)

    def test_rejected_material_trial_is_not_committed(self):
        assembler = fixture()
        target = np.zeros((2, 3)); target[1, 0] = 0.2
        reference_force = assembler.assemble(
            target, assembler.initial_state()).internal_force
        constraints = NonlinearConstraintHandler(
            6, fixed_dofs=np.array([0, 1, 2, 4, 5]),
            prescribed_values=np.zeros(5))
        # The first requested target is deliberately too large for the
        # admissible deformation; the solver must cut back and then continue.
        base_external = dead_external_load(reference_force)
        calls = {"raised": False}
        def fail_once(coefficients, path_parameter, need_tangent):
            if path_parameter >= 0.5 and not calls["raised"]:
                calls["raised"] = True
                raise FiniteStrainMaterialIntegrationError(
                    "injected recoverable trial failure")
            return base_external(coefficients, path_parameter, need_tangent)
        solver = FiniteStrainPlasticityNewtonSolver(
            assembler, constraints=constraints, external_load=fail_once,
            options=FiniteStrainNewtonOptions(
                maximum_iterations=20, maximum_cutbacks=10,
                minimum_path_increment=1.0e-4))
        result = solver.solve(np.array([0.5, 1.0]))
        self.assertEqual(result.committed_step.path_parameter, 1.0)
        self.assertIn(0.25, [step.path_parameter for step in result.accepted_steps])
        self.assertIn(0.5, [step.path_parameter for step in result.accepted_steps])
        self.assertGreaterEqual(len(result.rejected_attempts), 1)
        np.testing.assert_allclose(
            result.committed_step.state.equivalent_plastic_strain,
            assembler.assemble(target, assembler.initial_state()).state_trial
            .equivalent_plastic_strain, rtol=1.0e-7, atol=1.0e-8)

    def test_state_dependent_external_load_uses_its_tangent(self):
        assembler = fixture()
        target = np.zeros((2, 3)); target[1, 0] = 0.2
        target_state = assembler.assemble(target, assembler.initial_state())
        stiffness = 10.0
        reference = target_state.internal_force-stiffness*target.reshape(-1)
        constraints = NonlinearConstraintHandler(
            6, fixed_dofs=np.array([0, 1, 2, 4, 5]),
            prescribed_values=np.zeros(5))
        tangent = stiffness*__import__("scipy.sparse", fromlist=["eye"]).eye(6, format="csr")

        def follower(coefficients, path_parameter, need_tangent):
            return FiniteStrainExternalLoad(
                path_parameter*reference+stiffness*coefficients.reshape(-1),
                tangent if need_tangent else None)

        solver = FiniteStrainPlasticityNewtonSolver(
            assembler, constraints=constraints, external_load=follower,
            options=FiniteStrainNewtonOptions(maximum_iterations=40))
        result = solver.solve(np.linspace(0.25, 1.0, 4))
        np.testing.assert_allclose(result.committed_step.coefficients, target,
                                   atol=1.0e-7)

    def test_invalid_committed_state_error_is_not_hidden_by_cutback(self):
        assembler = fixture()
        constraints = NonlinearConstraintHandler(
            6, fixed_dofs=np.array([0, 1, 2, 4, 5]),
            prescribed_values=np.zeros(5))
        calls = []

        def invalid_load(coefficients, path_parameter, need_tangent):
            del coefficients, need_tangent
            if path_parameter > 0.0:
                calls.append(path_parameter)
                raise InvalidMaterialStateError("corrupt committed history")
            return FiniteStrainExternalLoad(np.zeros(6), None)

        solver = FiniteStrainPlasticityNewtonSolver(
            assembler, constraints=constraints, external_load=invalid_load,
            options=FiniteStrainNewtonOptions())
        with self.assertRaises(InvalidMaterialStateError):
            solver.solve(np.array([1.0]))
        self.assertEqual(calls, [1.0])

    def test_options_reject_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            FiniteStrainNewtonOptions(residual_relative_tolerance=np.inf)
        with self.assertRaisesRegex(ValueError, "integer"):
            FiniteStrainNewtonOptions(maximum_iterations=3.5)

    def test_nonzero_path_zero_constraint_requires_committed_initial_step(self):
        assembler = fixture()
        constraints = NonlinearConstraintHandler(
            6, fixed_dofs=np.array([0, 1, 2, 3, 4, 5]),
            prescribed_values=np.array([0.0, 0.0, 0.0, 0.1, 0.0, 0.0]))
        solver = FiniteStrainPlasticityNewtonSolver(
            assembler, constraints=constraints,
            external_load=dead_external_load(np.zeros(6)),
            options=FiniteStrainNewtonOptions())
        with self.assertRaisesRegex(ValueError, "validated initial_step"):
            solver.solve(np.array([0.5]))

    def test_nirkpm_runs_the_committed_state_newton_path(self):
        assembler = nirkpm_fixture()
        target = np.zeros((2, 3)); target[1, 0] = 0.2
        reference_force = assembler.assemble(
            target, assembler.initial_state()).internal_force
        constraints = NonlinearConstraintHandler(
            6, fixed_dofs=np.array([0, 1, 2, 4, 5]),
            prescribed_values=np.zeros(5))
        solver = FiniteStrainPlasticityNewtonSolver(
            assembler, constraints=constraints,
            external_load=dead_external_load(reference_force),
            options=FiniteStrainNewtonOptions(maximum_iterations=40))
        result = solver.solve(np.linspace(0.25, 1.0, 4))
        self.assertEqual(result.committed_step.path_parameter, 1.0)
        np.testing.assert_allclose(
            result.committed_step.coefficients, target, atol=1.0e-8)
        self.assertTrue(np.all(
            result.committed_step.state.equivalent_plastic_strain > 0.0))


if __name__ == "__main__":
    unittest.main()
