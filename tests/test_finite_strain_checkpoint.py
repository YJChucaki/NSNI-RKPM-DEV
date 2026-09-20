"""Checkpoint round-trip and integrity checks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from data_io import load_checkpoint, save_checkpoint  # noqa: E402
from solvers import FiniteStrainCommittedStep  # noqa: E402
from solvers import (  # noqa: E402
    FiniteStrainNewtonOptions,
    FiniteStrainPlasticityNewtonSolver,
    NonlinearConstraintHandler,
    dead_external_load,
)
from materials import FiniteStrainJ2State  # noqa: E402
from tests.test_finite_strain_assembly import fixture  # noqa: E402


class TestFiniteStrainCheckpoint(unittest.TestCase):
    def test_restarted_path_matches_continuous_solution(self):
        assembler = fixture()
        target = np.zeros((2, 3)); target[1, 0] = 0.2
        reference_force = assembler.assemble(
            target, assembler.initial_state()).internal_force
        constraints = NonlinearConstraintHandler(
            6, fixed_dofs=np.array([0, 1, 2, 4, 5]),
            prescribed_values=np.zeros(5))

        def solver():
            return FiniteStrainPlasticityNewtonSolver(
                assembler, constraints=constraints,
                external_load=dead_external_load(reference_force),
                options=FiniteStrainNewtonOptions(maximum_iterations=40))

        continuous = solver().solve(np.array([0.25, 0.5, 0.75, 1.0]))
        partial = solver().solve(np.array([0.25, 0.5]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"restart.npz"
            save_checkpoint(path, partial.committed_step,
                            metadata={"model": "restart-test"})
            restored = load_checkpoint(
                path, expected_metadata={"model": "restart-test"})
            restarted = solver().solve(
                np.array([0.75, 1.0]), initial_step=restored)
        np.testing.assert_allclose(
            restarted.committed_step.coefficients,
            continuous.committed_step.coefficients, rtol=1.0e-11, atol=1.0e-12)
        np.testing.assert_allclose(
            restarted.committed_step.state.equivalent_plastic_strain,
            continuous.committed_step.state.equivalent_plastic_strain,
            rtol=1.0e-11, atol=1.0e-12)
        np.testing.assert_allclose(
            restarted.committed_step.state.plastic_metric_inverse,
            continuous.committed_step.state.plastic_metric_inverse,
            rtol=1.0e-11, atol=1.0e-12)

    def test_round_trip_and_metadata_validation(self):
        state = FiniteStrainJ2State.virgin(1)
        step = FiniteStrainCommittedStep(
            0.5, np.zeros((2, 3)), state, np.array([0]),
            np.eye(3)[None], np.zeros((1, 3, 3)), np.zeros(1),
            np.zeros(6), np.zeros(6))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"state.npz"
            save_checkpoint(path, step, metadata={"model": "test", "version": 1})
            restored = load_checkpoint(
                path, expected_metadata={"model": "test"})
            self.assertEqual(restored.path_parameter, 0.5)
            np.testing.assert_allclose(restored.coefficients, step.coefficients)
            with self.assertRaises(ValueError):
                load_checkpoint(path, expected_metadata={"model": "other"})

    def test_npz_hash_detects_corruption(self):
        state = FiniteStrainJ2State.virgin(1)
        step = FiniteStrainCommittedStep(
            0.0, np.zeros((1, 3)), state, np.array([0]),
            np.eye(3)[None], np.zeros((1, 3, 3)), np.zeros(1),
            np.zeros(3), np.zeros(3))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"state.npz"
            save_checkpoint(path, step, metadata={})
            path.write_bytes(path.read_bytes()+b"corrupt")
            with self.assertRaises(ValueError):
                load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
