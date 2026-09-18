"""Unit tests for CPU strong-scaling bookkeeping (no heavy kernels)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
COMMON = (
    ROOT / "benchmark" / "punch_updated_lagrangian_full" / "performance" / "common.py")
SPEC = importlib.util.spec_from_file_location("punch_scaling_common", COMMON)
common = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(common)

SOLVER_SCRIPT = COMMON.parent / "benchmark_linear_solver.py"
sys.path.insert(0, str(COMMON.parent))
SOLVER_SPEC = importlib.util.spec_from_file_location(
    "punch_scaling_solver", SOLVER_SCRIPT)
solver_benchmark = importlib.util.module_from_spec(SOLVER_SPEC)
assert SOLVER_SPEC.loader is not None
SOLVER_SPEC.loader.exec_module(solver_benchmark)


class PerformanceScalingTests(unittest.TestCase):
    def test_parse_threads_rejects_duplicates_and_nonpositive_values(self):
        self.assertEqual(common.parse_threads("1,2,4"), (1, 2, 4))
        with self.assertRaises(ValueError):
            common.parse_threads("1,2,2")
        with self.assertRaises(ValueError):
            common.parse_threads("0,1")

    def test_repeat_schedule_matches_protocol(self):
        self.assertEqual(common.repeat_count(16, None), 10)
        self.assertEqual(common.repeat_count(32, None), 7)
        self.assertEqual(common.repeat_count(64, 5), 5)

    def test_solver_selection_parser(self):
        self.assertEqual(
            solver_benchmark.parse_solvers("pardiso,taichi"),
            ("pardiso", "taichi"))
        with self.assertRaises(ValueError):
            solver_benchmark.parse_solvers("pardiso,pardiso")
        with self.assertRaises(ValueError):
            solver_benchmark.parse_solvers("unknown")

    def test_statistics_and_scaling_use_one_thread_median(self):
        rows = [
            {"case": "x", "threads": 4, "median_s": 3.0},
            {"case": "x", "threads": 1, "median_s": 8.0},
            {"case": "x", "threads": 2, "median_s": 5.0},
        ]
        common.add_scaling(rows, ("case",))
        by_threads = {row["threads"]: row for row in rows}
        self.assertAlmostEqual(by_threads[1]["speedup"], 1.0)
        self.assertAlmostEqual(by_threads[2]["speedup"], 1.6)
        self.assertAlmostEqual(by_threads[4]["efficiency"], 2.0 / 3.0)
        self.assertAlmostEqual(by_threads[2]["marginal_gain"], 3.0 / 8.0)
        summary = common.statistics([1.0, 3.0, 2.0])
        self.assertAlmostEqual(summary["median_s"], 2.0)
        self.assertAlmostEqual(summary["min_s"], 1.0)
        self.assertAlmostEqual(summary["max_s"], 3.0)


if __name__ == "__main__":
    unittest.main()
