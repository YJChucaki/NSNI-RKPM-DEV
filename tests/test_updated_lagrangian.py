from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from assemble import (  # noqa: E402
    UpdatedLagrangianRKPMAssembler,
)
from core import ComputationalModel  # noqa: E402
from core.tensor import (  # noqa: E402
    strain_to_voigt,
    stress_to_voigt,
)
from integration import NodalIntegrationData  # noqa: E402
from materials import UpdatedLagrangianNeoHookean  # noqa: E402
from solvers.constraints import NonlinearConstraintHandler
from solvers import (  # noqa: E402
    AlgebraicSolveResult,
    LinearSystemSolver,
    NonlinearConstraintHandler,
    PrescribedDofConstraints,
    ULArcLengthOptions,
    ULNewtonOptions,
    UpdatedLagrangianArcLengthSolver,
    UpdatedLagrangianNewtonSolver,
)


def synthetic_spatial_assembler(
        stabilization_scale: float, stabilization_mode: str = "isochoric",
        vary_gradients: bool = False, fbar_domains=None):
    gradients_at_point = np.array([
        [-0.5, -0.4],
        [0.5, -0.3],
        [0.4, 0.5],
        [-0.4, 0.2],
    ])
    hessians_at_point = np.array([
        [[0.10, 0.02], [0.02, -0.05]],
        [[-0.03, 0.04], [0.04, 0.02]],
        [[0.02, -0.01], [-0.01, 0.03]],
        [[-0.09, -0.05], [-0.05, 0.00]],
    ])
    supports = [np.arange(4, dtype=int) for _ in range(4)]
    gradients = [
        (1.0+0.04*point)*gradients_at_point.copy()
        if vary_gradients else gradients_at_point.copy()
        for point in range(4)]
    hessians = [hessians_at_point.copy() for _ in range(4)]
    volume = np.full(4, 0.175)
    moment = np.tile(
        np.array([[0.11, 0.025], [0.025, 0.08]]), (4, 1, 1))
    nodes = np.zeros((4, 2))
    model = ComputationalModel(
        nodes=nodes,
        integration_data=NodalIntegrationData(
            indices=np.arange(4),
            volumes=volume,
            first_moments=np.zeros((4, 2)),
            second_moments=moment,
        ),
    )
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=nodes,
        supports=supports,
        gradients=gradients,
        hessians=hessians,
    )
    return UpdatedLagrangianRKPMAssembler(
        model=model,
        approximation=approximation,
        material=UpdatedLagrangianNeoHookean(384.615384615, 833.333333333),
        stabilization_scale=stabilization_scale,
        stabilization_mode=stabilization_mode,
        fbar_domains=fbar_domains,
    )


class TestUpdatedLagrangianMaterial(unittest.TestCase):
    def setUp(self):
        self.material = UpdatedLagrangianNeoHookean(80.1938, 400942.0)

    def test_reference_state_and_cauchy_split(self):
        response = self.material.evaluate(np.eye(3))
        np.testing.assert_allclose(response.cauchy, 0.0, atol=1.0e-11)
        self.assertAlmostEqual(response.energy, 0.0, places=12)
        F = np.array([
            [1.07, 0.08, 0.0],
            [0.01, 0.96, 0.0],
            [0.0, 0.0, 1.0],
        ])
        response = self.material.evaluate(F)
        self.assertAlmostEqual(np.trace(response.cauchy_iso), 0.0, places=10)
        spherical = np.trace(response.cauchy_vol)*np.eye(3)/3.0
        np.testing.assert_allclose(response.cauchy_vol, spherical, atol=2.0e-10)

    def test_pk2_tangent_directional_derivative(self):
        F = np.array([
            [1.04, 0.08, 0.0],
            [0.02, 0.97, 0.0],
            [0.0, 0.0, 1.0],
        ])
        response = self.material.evaluate(F)
        engineering = strain_to_voigt(0.5*(F.T @ F-np.eye(3)))
        direction = np.array([0.2, -0.1, 0.03, 0.06, -0.02, 0.01])
        step = 1.0e-7
        plus = self.material._evaluate_from_engineering_strain(
            engineering+step*direction)
        minus = self.material._evaluate_from_engineering_strain(
            engineering-step*direction)
        numerical = (
            stress_to_voigt(plus.second_piola)
            - stress_to_voigt(minus.second_piola))/(2.0*step)
        np.testing.assert_allclose(
            numerical, response.tangent @ direction,
            rtol=2.0e-6, atol=2.0e-5)


class TestUpdatedLagrangianAssembly(unittest.TestCase):
    def setUp(self):
        self.displacement = np.array([
            [0.02, -0.01],
            [0.05, 0.01],
            [-0.01, 0.04],
            [0.00, -0.02],
        ])
        self.direction = np.array([
            [0.013, -0.009],
            [-0.006, 0.011],
            [0.008, 0.004],
            [-0.010, -0.005],
        ])

    def check_tangent(self, stabilization_scale, stabilization_mode="isochoric"):
        assembler = synthetic_spatial_assembler(
            stabilization_scale, stabilization_mode)
        state = assembler.assemble(self.displacement, need_tangent=True)
        step = 2.0e-7
        plus = assembler.assemble(
            self.displacement+step*self.direction,
            need_tangent=False).residual
        minus = assembler.assemble(
            self.displacement-step*self.direction,
            need_tangent=False).residual
        numerical = (plus-minus)/(2.0*step)
        analytical = state.tangent @ self.direction.ravel()
        np.testing.assert_allclose(
            numerical, analytical, rtol=8.0e-6, atol=3.0e-7)

    def test_standard_spatial_tangent(self):
        self.check_tangent(0.0)

    def test_standard_spatial_residual_matches_reference_pk2_form(self):
        assembler = synthetic_spatial_assembler(0.0)
        state = assembler.assemble(self.displacement, need_tangent=False)
        gradient = assembler.gradients[0]
        F = np.eye(3)
        F[:2, :2] += self.displacement.T @ gradient
        response = assembler.material.evaluate(F)
        expected = np.zeros((4, 2))
        for particle in range(4):
            reference_gradient = np.zeros(3)
            reference_gradient[:2] = gradient[particle]
            expected[particle] = (
                0.7*(F @ response.second_piola @ reference_gradient)[:2])
        np.testing.assert_allclose(
            state.internal_force, expected.ravel(), rtol=2.0e-13, atol=2.0e-13)

    def test_isochoric_stabilization_consistent_tangent(self):
        self.check_tangent(0.8)

    def test_full_stabilization_consistent_tangent(self):
        self.check_tangent(0.8, "full")

    def test_none_mode_disables_stabilization(self):
        assembler = synthetic_spatial_assembler(0.8, "none")
        reference = synthetic_spatial_assembler(0.0, "isochoric")
        np.testing.assert_allclose(
            assembler.assemble(self.displacement, need_tangent=False).residual,
            reference.assemble(self.displacement, need_tangent=False).residual,
            atol=1.0e-12)

    def test_rigid_translation_is_stress_free(self):
        assembler = synthetic_spatial_assembler(1.0)
        translation = np.tile([0.2, -0.1], (4, 1))
        state = assembler.assemble(translation, need_tangent=False)
        np.testing.assert_allclose(state.residual, 0.0, atol=1.0e-10)
        self.assertAlmostEqual(state.minimum_jacobian, 1.0, places=13)

    def test_independent_newton_solver(self):
        assembler = synthetic_spatial_assembler(0.0)
        force = np.zeros(assembler.num_dofs)
        free_dof = 2
        force[free_dof] = 0.02
        fixed = np.setdiff1d(np.arange(assembler.num_dofs), [free_dof])
        reported_iterations = []
        solver = UpdatedLagrangianNewtonSolver(
            assembler,
            force,
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed,
            ),
            options=ULNewtonOptions(
                load_steps=2, maximum_iterations=15,
                residual_tolerance=1.0e-10,
                line_search_reduction=0.5,
                minimum_step_length=1.0e-7,
                armijo_coefficient=1.0e-4),
            iteration_callback=reported_iterations.append,
        )
        result = solver.solve()
        self.assertEqual(reported_iterations, list(result.iterations))
        state = assembler.assemble(
            result.displacement_coefficients,
            external_force=force, need_tangent=False)
        self.assertLess(abs(state.residual[free_dof]), 1.0e-9)
        self.assertGreater(
            result.displacement_coefficients.ravel()[free_dof], 0.0)

    def test_newton_solver_requires_explicit_options(self):
        assembler = synthetic_spatial_assembler(0.0)
        with self.assertRaisesRegex(ValueError, "requires explicit ULNewtonOptions"):
            UpdatedLagrangianNewtonSolver(
                assembler,
                np.zeros(assembler.num_dofs),
                constraints=NonlinearConstraintHandler(
                    assembler.num_dofs,
                    fixed_dofs=np.arange(assembler.num_dofs),
                ),
            )

    def test_newton_solver_accepts_injected_constraint_and_linear_solvers(self):
        assembler = synthetic_spatial_assembler(0.0)
        force = np.zeros(assembler.num_dofs)
        free_dof = 2
        force[free_dof] = 0.02
        fixed = np.setdiff1d(np.arange(assembler.num_dofs), [free_dof])
        constraints = NonlinearConstraintHandler(
            assembler.num_dofs,
            fixed_dofs=PrescribedDofConstraints(
                fixed, np.zeros(fixed.size), assembler.num_dofs),
        )
        solver = UpdatedLagrangianNewtonSolver(
            assembler, force,
            constraints=constraints,
            linear_solver=LinearSystemSolver(equilibrate=True),
            options=ULNewtonOptions(
                load_steps=2, maximum_iterations=15,
                residual_tolerance=1.0e-10,
                line_search_reduction=0.5,
                minimum_step_length=1.0e-7,
                armijo_coefficient=1.0e-4),
        )

        result = solver.solve()

        state = assembler.assemble(
            result.displacement_coefficients,
            external_force=force, need_tangent=False)
        self.assertLess(abs(state.residual[free_dof]), 1.0e-9)
        self.assertIs(solver.constraints, constraints)

    def test_newton_solver_rejects_unconverged_linear_increment(self):
        class UnconvergedLinearSolver:
            def solve(self, system):
                size = system.right_hand_side.size
                return AlgebraicSolveResult(
                    solution=np.zeros(size),
                    residual=np.ones(size),
                    residual_norm=1.0,
                    relative_residual=1.0,
                    converged=False,
                )

        assembler = synthetic_spatial_assembler(0.0)
        force = np.zeros(assembler.num_dofs)
        force[2] = 0.02
        fixed = np.setdiff1d(np.arange(assembler.num_dofs), [2])
        solver = UpdatedLagrangianNewtonSolver(
            assembler,
            force,
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed,
            ),
            linear_solver=UnconvergedLinearSolver(),
            options=ULNewtonOptions(
                load_steps=1,
                maximum_iterations=15,
                residual_tolerance=1.0e-10,
                line_search_reduction=0.5,
                minimum_step_length=1.0e-7,
                armijo_coefficient=1.0e-4),
        )

        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            solver.solve()

    def test_arc_length_solver_satisfies_equilibrium_and_spherical_constraint(self):
        assembler = synthetic_spatial_assembler(0.0)
        force = np.zeros(assembler.num_dofs)
        free_dof = 2
        force[free_dof] = 0.02
        fixed = np.setdiff1d(np.arange(assembler.num_dofs), [free_dof])
        radius = 0.05
        solver = UpdatedLagrangianArcLengthSolver(
            assembler,
            force,
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed,
            ),
            options=ULArcLengthOptions(
                arc_steps=1,
                arc_length=radius,
                load_scale=0.1,
                maximum_iterations=20,
                residual_tolerance=1.0e-10,
                constraint_tolerance=1.0e-10,
            ),
        )

        result = solver.solve()

        self.assertGreater(result.load_factor, 0.0)
        state = assembler.assemble(
            result.displacement_coefficients,
            external_force=result.load_factor*force,
            need_tangent=False,
        )
        self.assertLess(abs(state.residual[free_dof]), 1.0e-9)
        du = result.displacement_coefficients.ravel()[free_dof]
        metric = du**2+(0.1*result.load_factor)**2
        self.assertAlmostEqual(metric, radius**2, places=10)
        self.assertLess(
            result.iterations[-1].relative_arc_constraint, 1.0e-10)

    def test_arc_length_solver_rejects_load_dependent_direct_values(self):
        assembler = synthetic_spatial_assembler(0.0)
        fixed = np.arange(assembler.num_dofs)
        solver = UpdatedLagrangianArcLengthSolver(
            assembler,
            np.zeros(assembler.num_dofs),
            constraints=NonlinearConstraintHandler(
                assembler.num_dofs,
                fixed_dofs=fixed,
                prescribed_values=lambda load: np.full(fixed.size, load),
            ),
            options=ULArcLengthOptions(
                arc_steps=1,
                arc_length=0.1,
                load_scale=1.0,
                maximum_iterations=5,
                residual_tolerance=1.0e-8,
                constraint_tolerance=1.0e-8,
            ),
        )

        with self.assertRaisesRegex(NotImplementedError, "load-independent"):
            solver.solve()


if __name__ == "__main__":
    unittest.main()
