"""Behavioral regression checks for separated constraints, evaluation and I/O."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from analysis import LinearAnalysis, LinearAnalysisOptions
from approximation.meshfree import RKPM2D, RKPMOptions
from assemble.elasticity import LinearElasticRKPMAssembler
from core import DirichletCondition
from solvers import (
    NonlinearConstraintHandler, SmallStrainNewtonSolver, SmallStrainNewtonOptions,
    load_scaled_displacement, LoadSteppedNewtonSolver, NewtonOptions,
    UpdatedLagrangianNewtonSolver, ULNewtonOptions,
)
from test_gauss_assembly import regular_nodes, gauss_model, plane_strain_matrix
from test_j2_structural import UniaxialBlock
from test_hyperelastic_assembly import synthetic_plane_strain_assembler
from test_updated_lagrangian import synthetic_spatial_assembler

ROOT = Path(__file__).resolve().parents[1]


class TestSeparatedEvaluation(unittest.TestCase):
    def test_gauss_assembly_with_nonzero_reconstructed_boundary(self):
        nodes, spacing = regular_nodes(5)
        model, _ = gauss_model(nodes, 1.0)
        boundary = np.flatnonzero(np.any(np.isclose(np.abs(nodes), 1.0), axis=1))
        exact = np.column_stack((0.01*nodes[:, 0]+0.02,
                                -0.003*nodes[:, 1]+0.01))
        model = replace(model, node_sets={"boundary": boundary},
                        boundary_conditions=(DirichletCondition(
                            "boundary", (0, 1), exact[boundary]),))
        method = RKPM2D(RKPMOptions(horizon=2.5*spacing))

        def assemble(model, approximation):
            return LinearElasticRKPMAssembler(
                model, approximation, plane_strain_matrix()).assemble()

        for enforcement in ("lagrange", "penalty"):
            with self.subTest(enforcement=enforcement):
                analysis = LinearAnalysis(model, method, assemble,
                    options=LinearAnalysisOptions(
                        boundary_enforcement=enforcement,
                        penalty_parameter=1.0e8 if enforcement == "penalty" else None))
                result = analysis.run()
                self.assertEqual(len(result.approximation.evaluation_points), 64)
                self.assertEqual(len(result.boundary_approximation.evaluation_points), 25)
                data = result.boundary_approximation
                reconstructed = np.asarray([
                    values @ result.coefficient_field[support]
                    for support, values in zip(data.supports, data.values)])
                np.testing.assert_allclose(
                    reconstructed[boundary], exact[boundary], atol=2.0e-7)
                self.assertTrue(result.solution.converged)
                explicit = LinearAnalysis(model, options=analysis.options).solve(
                    result.approximation, result.system,
                    boundary_approximation=data)
                np.testing.assert_allclose(explicit.coefficient_field,
                                           result.coefficient_field)


class TestConstraintPaths(unittest.TestCase):
    def test_small_strain_actual_values_and_nonlinear_callback(self):
        block = UniaxialBlock(intervals=2, peak_strain=1.0e-4)
        amplitude = block.fixed_values()
        for path in (amplitude, load_scaled_displacement(amplitude),
                     lambda factor: factor**2*amplitude):
            with self.subTest(callable=callable(path)):
                constraints = NonlinearConstraintHandler(
                    block.assembler.num_dofs, fixed_dofs=block.fixed_dofs(),
                    prescribed_values=path)
                solver = SmallStrainNewtonSolver(
                    block.assembler, constraints=constraints,
                    options=SmallStrainNewtonOptions(load_steps=2))
                result = solver.solve()
                for factor, displacement in zip(result.load_factors,
                                                 result.committed_displacements):
                    expected = path(factor) if callable(path) else path
                    np.testing.assert_allclose(
                        displacement.ravel()[block.fixed_dofs()], expected,
                        atol=1.0e-14)
                # A committed baseline must not be modified by the next trial.
                self.assertGreater(np.linalg.norm(result.state.stress), 0.0)

    def test_tl_and_ul_share_actual_displacement_semantics(self):
        for solver_type, assembler, options in (
                (LoadSteppedNewtonSolver, synthetic_plane_strain_assembler(0.0),
                 NewtonOptions(load_steps=2)),
                (UpdatedLagrangianNewtonSolver, synthetic_spatial_assembler(0.0),
                 ULNewtonOptions(load_steps=2, maximum_iterations=15,
                     residual_tolerance=1.0e-10, line_search_reduction=0.5,
                     minimum_step_length=1.0e-7, armijo_coefficient=1.0e-4))):
            fixed = np.setdiff1d(np.arange(assembler.num_dofs), [2])
            for path in (np.full(fixed.size, 0.001),
                         lambda factor: np.full(fixed.size, 0.001*factor**2)):
                with self.subTest(solver=solver_type.__name__, callback=callable(path)):
                    handler = NonlinearConstraintHandler(
                        assembler.num_dofs, fixed, path)
                    result = solver_type(
                        assembler, np.zeros(assembler.num_dofs),
                        constraints=handler, options=options).solve()
                    expected = path(1.0) if callable(path) else path
                    np.testing.assert_allclose(
                        result.displacement_coefficients.ravel()[fixed], expected)

    def test_line_search_update_preserves_actual_values(self):
        for path in (np.array([2.0]), lambda factor: np.array([factor**2])):
            handler = NonlinearConstraintHandler(2, [0], path)
            base = np.zeros(2)
            trial = handler.update(base, [4.0], 0.125, 0.5)
            np.testing.assert_array_equal(base, [0.0, 0.0])
            expected = path(0.5)[0] if callable(path) else 2.0
            np.testing.assert_allclose(trial, [expected, 0.5])

    def test_linear_path_owns_amplitude(self):
        amplitude = np.array([2.0])
        path = load_scaled_displacement(amplitude)
        amplitude[:] = 9.0
        np.testing.assert_allclose(path(0.25), [0.5])


class TestRuntimeBoundaries(unittest.TestCase):
    def test_public_import_does_not_load_optional_compilers(self):
        code = '''import sys
import assemble
import solvers
assert 'numba' not in sys.modules
assert 'taichi' not in sys.modules
'''
        subprocess.run([sys.executable, '-c', code], check=True, cwd=ROOT,
                       env={**os.environ, 'PYTHONPATH': str(ROOT/'src')},
                       capture_output=True, text=True)

    def test_benchmark_exporter_writes_existing_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            case = root/'NIRKPM-uniform-mesh_1-linear_ghost_True'
            case.mkdir()
            np.savetxt(case/'nodes.txt', [[-1,-1], [-1,1], [1,-1], [1,1]])
            np.savetxt(case/'disp.txt', np.zeros((4,2)))
            np.savetxt(case/'pressure.txt', np.full(4, -2.0))
            subprocess.run([sys.executable, str(ROOT/'benchmark/tools/export_vtk.py'),
                            '--root', str(root), '--levels', '1'],
                           check=True, capture_output=True, text=True)
            output = root/'vtk'/(case.name+'.vtk')
            self.assertTrue(output.exists())
            self.assertIn('POINT_DATA 4', output.read_text())
            self.assertTrue((root/'vtk/README.md').exists())


if __name__ == '__main__':
    unittest.main()
