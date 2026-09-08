"""Tests for the independent polynomial integration-accuracy experiment."""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_polynomial_integration_accuracy import (
    CASES, DEFAULT_H_VALUES, ROUND_OFF_THRESHOLD, analytical_reference,
    analyze, gauss_reference, integration_components)


class TestPolynomialIntegrationAccuracy(unittest.TestCase):
    def test_analytical_reference_matches_gauss(self):
        for case in CASES:
            for h in DEFAULT_H_VALUES:
                self.assertAlmostEqual(
                    analytical_reference(case, h),
                    gauss_reference(case, h), places=14)

    def test_case_a_exact_methods(self):
        case = CASES[0]
        for h in DEFAULT_H_VALUES:
            reference = analytical_reference(case, h)
            values = integration_components(case, h)
            self.assertAlmostEqual(values["NSRKPM(NIBT)"], reference, places=15)
            self.assertAlmostEqual(values["NITI-SO"], reference, places=15)

    def test_case_b_reinforcement(self):
        values = integration_components(CASES[1], 0.4)
        self.assertGreater(values["I_DD"], 0.0)
        self.assertGreater(values["I_02"], 0.0)
        self.assertAlmostEqual(values["I_DD"], values["I_02"], places=15)

    def test_case_c_cancellation(self):
        values = integration_components(CASES[2], 0.4)
        self.assertGreater(values["I_DD"], 0.0)
        self.assertLess(values["I_02"], 0.0)
        self.assertEqual(values["I_DD_plus_I_02"], 0.0)

    def test_case_d_has_only_zeroth_second_term(self):
        values = integration_components(CASES[3], 0.4)
        self.assertEqual(values["I_DD"], 0.0)
        self.assertGreater(values["I_02"], 0.0)
        self.assertEqual(values["NIRKPM"], values["NSRKPM(NIBT)"])

    def test_expected_orders_are_verified(self):
        _rows, summary = analyze(DEFAULT_H_VALUES, ROUND_OFF_THRESHOLD)
        for case in summary.values():
            for method in case["methods"].values():
                self.assertTrue(method["order_verified"])


if __name__ == "__main__":
    unittest.main()
