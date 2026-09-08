"""Checks for the TeX global-error relationship verifier."""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
import chen_2013_dni_poisson as benchmark
from verify_global_error_relationship import (
    METHODS, TEX_WAVE_VECTOR_ON_MAPPED_DOMAIN, analyze_grid, summarize,
    tex_manufactured_solution)


class TestGlobalErrorRelationship(unittest.TestCase):
    def test_affine_mapping_of_tex_exponential(self):
        physical_points = np.array([
            [0.0, 0.0], [0.25, 0.75], [1.0, 1.0]])
        mapped_points = 2.0*physical_points-1.0
        physical = np.exp(
            5.0*physical_points[:, 0]+3.0*physical_points[:, 1])
        mapped = np.exp(mapped_points @ TEX_WAVE_VECTOR_ON_MAPPED_DOMAIN)
        np.testing.assert_allclose(physical, np.exp(4.0)*mapped)

    def test_discrete_finite_perturbation_identity(self):
        with tex_manufactured_solution():
            rows, diagnostics = analyze_grid(
                6, benchmark.SUPPORT_FACTOR, reference_order=4,
                error_order=4)

        self.assertEqual(len(rows), 2*len(METHODS))
        self.assertLess(
            max(row["exact_identity_relative_discrepancy"] for row in rows),
            1.0e-10)
        self.assertLess(
            max(row["linear_system_relative_residual"] for row in rows),
            1.0e-10)
        for row in rows:
            if row["load_integration"] == "gauss":
                self.assertAlmostEqual(row["delta_f_relative"], 0.0)
                self.assertTrue(np.isnan(row["rho_delta_f_delta_K_u"]))

        summary = summarize(rows, [diagnostics])
        self.assertEqual(summary["finest_grid"], 6)
        self.assertLess(
            summary["max_exact_identity_relative_discrepancy"], 1.0e-10)


if __name__ == "__main__":
    unittest.main()
