"""Compare PARDISO and Taichi strong scaling on one exported linear system.

No RKPM or assembly module is imported.  Each thread count runs in a fresh
process.  Full mode exercises each production solver's complete solve path.
PARDISO ``backsolve`` remains available as an optional additional measurement.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import diags, load_npz

from common import (
    DEFAULT_DATA_ROOT, DEFAULT_THREADS, SRC_ROOT, add_scaling, isolated_environment,
    machine_metadata, parse_threads, pin_current_process, repeat_count,
    statistics, write_csv,
)


RAW_FIELDS = (
    "matrix", "dofs", "nnz", "solver", "mode", "threads", "repeat",
    "wall_time_s", "relative_residual",
)
SUMMARY_FIELDS = (
    "matrix", "dofs", "nnz", "solver", "mode", "threads", "median_s",
    "mean_s", "std_s", "min_s", "max_s", "speedup", "efficiency",
    "marginal_gain", "maximum_relative_residual", "relative_solution_difference",
)


def parse_solvers(value: str) -> tuple[str, ...]:
    solvers = tuple(item.strip().lower() for item in value.split(","))
    if (not solvers or len(set(solvers)) != len(solvers)
            or any(item not in {"pardiso", "taichi"} for item in solvers)):
        raise ValueError("solvers must be a unique CSV subset of pardiso,taichi")
    return solvers


def equilibrate(matrix, rhs):
    diagonal = np.abs(matrix.diagonal())
    floor = np.finfo(float).eps * max(1.0, float(diagonal.max(initial=0.0)))
    scale = 1.0 / np.sqrt(np.maximum(diagonal, floor))
    scaling = diags(scale, format="csr")
    return (scaling @ matrix @ scaling).tocsr(), scale * rhs, scale


def worker(args: argparse.Namespace) -> None:
    affinity = pin_current_process(args.worker_threads) if args.pin else None
    matrix = load_npz(args.matrix).tocsr()
    rhs = np.asarray(np.load(args.rhs), dtype=float).reshape(-1)
    if matrix.shape != (rhs.size, rhs.size):
        raise ValueError("matrix and right-hand side dimensions do not match")
    # Load the production linear-solver module directly.  Importing the broad
    # ``solvers`` package also imports nonlinear/assembly modules, which would
    # weaken the benchmark's isolation guarantee even though no kernels run.
    spec = importlib.util.spec_from_file_location(
        "_punch_benchmark_linear", SRC_ROOT / "solvers" / "linear.py")
    if spec is None or spec.loader is None:
        raise ImportError("could not load the production linear solver module")
    linear_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = linear_module
    spec.loader.exec_module(linear_module)
    AlgebraicSystem = linear_module.AlgebraicSystem
    PardisoLinearSystemSolver = linear_module.PardisoLinearSystemSolver
    TaichiLinearSystemSolver = linear_module.TaichiLinearSystemSolver

    system = AlgebraicSystem(matrix, rhs)
    pardiso_solver = None
    pardiso_backsolve = None
    pypardiso_solver = None
    A_eq = b_eq = scale = None
    if "pardiso" in args.solvers:
        from pypardiso import PyPardisoSolver, ps
        pypardiso_solver = ps
        pardiso_backsolve = PyPardisoSolver()
        pardiso_solver = PardisoLinearSystemSolver()
        A_eq, b_eq, scale = equilibrate(matrix, rhs)

    taichi_solver = None
    if "taichi" in args.solvers:
        import taichi as ti
        os.environ.setdefault(
            "TI_OFFLINE_CACHE_FILE_PATH", "/tmp/nsni_taichi_cache")
        ti.init(
            arch=ti.cpu, default_fp=ti.f64, offline_cache=True,
            cpu_max_num_threads=args.worker_threads,
        )
        taichi_solver = TaichiLinearSystemSolver(
            equilibrate=True,
            solver_type=args.taichi_solver_type,
            ordering=args.taichi_ordering,
        )

    def solve_once(solver_name: str, mode: str):
        if solver_name == "pardiso" and mode == "full":
            # Memory release is deliberately outside the timed region.  The
            # production wrapper's following call includes equilibration,
            # PARDISO phase 13, and its residual/convergence check.
            pypardiso_solver.free_memory(everything=True)
            started = time.perf_counter()
            result = pardiso_solver.solve(system)
            elapsed = time.perf_counter() - started
            if not result.converged:
                raise RuntimeError(
                    f"PARDISO relative residual {result.relative_residual:g} "
                    "exceeds the production solver tolerance")
            return elapsed, result.solution, float(result.relative_residual)
        if solver_name == "pardiso":
            started = time.perf_counter()
            y = pardiso_backsolve.solve(A_eq, b_eq)
            elapsed = time.perf_counter() - started
            x = scale * np.asarray(y, dtype=float).reshape(-1)
            residual = np.asarray(matrix @ x - rhs).reshape(-1)
            relative = float(
                np.linalg.norm(residual) / max(np.linalg.norm(rhs), 1.0))
            return elapsed, x, relative
        started = time.perf_counter()
        result = taichi_solver.solve(system)
        elapsed = time.perf_counter() - started
        if not result.converged:
            raise RuntimeError(
                f"Taichi relative residual {result.relative_residual:g} "
                "exceeds the production solver tolerance")
        return elapsed, result.solution, float(result.relative_residual)

    output = {"runs": [], "threads": args.worker_threads, "affinity": affinity}
    solutions = {}
    cases = []
    if "pardiso" in args.solvers:
        cases.extend(("pardiso", mode) for mode in args.modes)
    if "taichi" in args.solvers and args.mode in ("full", "both"):
        cases.append(("taichi", "full"))
    for solver_name, mode in cases:
        # Warm-up compilation/runtime paths, then reset full-mode factorization.
        for _ in range(args.warmup):
            solve_once(solver_name, mode)
        if solver_name == "pardiso" and mode == "backsolve":
            pardiso_backsolve.free_memory(everything=True)
            pardiso_backsolve.factorize(A_eq)
        repeats = repeat_count(args.worker_threads, args.repeats)
        for repeat in range(repeats):
            elapsed, solution, relative = solve_once(solver_name, mode)
            output["runs"].append({
                "solver": (
                    "MKL PARDISO" if solver_name == "pardiso"
                    else "Taichi SparseSolver"),
                "mode": mode, "repeat": repeat + 1,
                "wall_time_s": elapsed, "relative_residual": relative,
            })
        solutions[f"{solver_name}_{mode}"] = solution
    if pardiso_backsolve is not None:
        pardiso_backsolve.free_memory(everything=True)
        pypardiso_solver.free_memory(everything=True)
    output.update({
        "matrix": args.matrix.name,
        "dofs": int(matrix.shape[0]), "nnz": int(matrix.nnz),
        "taichi_solver_type": args.taichi_solver_type,
        "taichi_ordering": args.taichi_ordering,
    })
    args.worker_output.parent.mkdir(parents=True, exist_ok=True)
    args.worker_output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    np.savez(args.worker_output.with_suffix(".npz"), **solutions)


def orchestrate(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.expanduser().resolve()
    worker_dir = output_dir / ".workers"
    worker_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for threads in args.threads:
        output = worker_dir / f"solver_{threads}.json"
        command = [
            sys.executable, str(Path(__file__).resolve()), "--worker", str(threads),
            "--matrix", str(args.matrix), "--rhs", str(args.rhs),
            "--worker-output", str(output), "--warmup", str(args.warmup),
            "--mode", args.mode, "--solvers", ",".join(args.solvers),
            "--taichi-solver-type", args.taichi_solver_type,
            "--taichi-ordering", args.taichi_ordering,
        ]
        if args.repeats is not None:
            command += ["--repeats", str(args.repeats)]
        if args.pin:
            command.append("--pin")
        print(
            f"[solver] threads={threads}; solvers={','.join(args.solvers)}",
            flush=True)
        subprocess.run(command, check=True, env=isolated_environment(threads, solver=True))
        results.append(json.loads(output.read_text(encoding="utf-8")))

    raw_rows, summary_rows = [], []
    reference_arrays = np.load(worker_dir / "solver_1.npz") if 1 in args.threads else None
    for payload in results:
        raw_rows.extend({**run, **{
            "matrix": payload["matrix"], "dofs": payload["dofs"],
            "nnz": payload["nnz"], "threads": payload["threads"],
        }} for run in payload["runs"])
        arrays = np.load(worker_dir / f"solver_{payload['threads']}.npz")
        cases = sorted({(item["solver"], item["mode"]) for item in payload["runs"]})
        for solver_label, mode in cases:
            runs = [
                item for item in payload["runs"]
                if item["solver"] == solver_label and item["mode"] == mode]
            solution_key = (
                "pardiso" if solver_label == "MKL PARDISO" else "taichi")
            solution_key += f"_{mode}"
            row = {
                "matrix": payload["matrix"], "dofs": payload["dofs"],
                "nnz": payload["nnz"], "solver": solver_label,
                "mode": mode, "threads": payload["threads"],
                **statistics([float(item["wall_time_s"]) for item in runs]),
                "maximum_relative_residual": max(
                    float(item["relative_residual"]) for item in runs),
                "relative_solution_difference": "",
            }
            if reference_arrays is not None:
                reference = reference_arrays[solution_key]
                row["relative_solution_difference"] = float(
                    np.linalg.norm(arrays[solution_key] - reference)
                    / max(np.linalg.norm(reference), 1.0))
            summary_rows.append(row)
    add_scaling(summary_rows, ("matrix", "solver", "mode"))
    write_csv(output_dir / "solver_raw.csv", raw_rows, RAW_FIELDS)
    write_csv(output_dir / "solver_summary.csv", summary_rows, SUMMARY_FIELDS)
    (output_dir / "solver_metadata.json").write_text(json.dumps({
        "protocol": "one fresh process per solver thread count",
        "full_scope": (
            "production PardisoLinearSystemSolver: equilibration + analysis + "
            "factorization + solve (phase 13) + residual check"),
        "backsolve_scope": "solve with reusable factorization (phase 33)",
        "taichi_full_scope": (
            "production TaichiLinearSystemSolver: CSR-to-Taichi transfer + "
            "equilibration + ordering + factorization + solve + residual check"),
        "solvers": list(args.solvers),
        "taichi_solver_type": args.taichi_solver_type,
        "taichi_ordering": args.taichi_ordering,
        "threads": list(args.threads), "warmup": args.warmup,
        "repeats": args.repeats or "10 (<32), 7 (>=32)",
        "cpu_affinity_enabled": args.pin, "machine": machine_metadata(),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[solver] results written to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--rhs", type=Path, required=True)
    parser.add_argument("--threads", type=parse_threads, default=DEFAULT_THREADS)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--mode", choices=("full", "backsolve", "both"), default="full")
    parser.add_argument(
        "--solvers", type=parse_solvers, default=("pardiso", "taichi"),
        help="comma-separated subset of pardiso,taichi (default: both)")
    parser.add_argument(
        "--taichi-solver-type", choices=("LU", "LDLT", "LLT"), default="LU")
    parser.add_argument(
        "--taichi-ordering", choices=("AMD", "COLAMD"), default="COLAMD")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--worker", dest="worker_threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.modes = ("full", "backsolve") if args.mode == "both" else (args.mode,)
    if args.mode == "backsolve" and "taichi" in args.solvers:
        parser.error("TaichiLinearSystemSolver supports full mode, not backsolve-only mode")
    if args.warmup < 1 or (args.repeats is not None and args.repeats < 1):
        parser.error("warmup and repeats must be positive")
    if args.worker_threads and args.worker_output is None:
        parser.error("--worker-output is required in worker mode")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    worker(arguments) if arguments.worker_threads else orchestrate(arguments)
