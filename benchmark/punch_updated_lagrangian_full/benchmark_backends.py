"""Benchmark assembly and sparse direct solvers for the msh33 punch case.

The timed assembly region contains one complete residual-and-tangent assembly.
JIT compilation and data upload are performed by an untimed warm-up call.  The
solver comparison uses exactly the same constrained tangent and right-hand side
for SciPy SuperLU and MKL PARDISO.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import __version__ as scipy_version
from scipy.sparse import load_npz, save_npz


CASE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(CASE_ROOT / "main"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import run_punch as punch  # noqa: E402
from import_punch import METHOD_MODES  # noqa: E402
from assemble import UpdatedLagrangianRKPMAssembler  # noqa: E402
from solvers import (  # noqa: E402
    AlgebraicSystem,
    LinearSystemSolver,
    PardisoLinearSystemSolver,
)


DEFAULT_MESH = CASE_ROOT / "msh" / "punch_tet4_uniform_33.msh"
DEFAULT_OUTPUT = CASE_ROOT / "plot" / "backend_benchmark_msh33"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")


def _positive_integer(value: str) -> int:
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return result


def _timed_calls(function, repeats: int) -> tuple[list[float], object]:
    durations = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        durations.append(time.perf_counter() - started)
    return durations, result


def _summary(values: list[float]) -> dict[str, float | list[float]]:
    array = np.asarray(values, dtype=float)
    return {
        "samples_seconds": [float(value) for value in array],
        "median_seconds": float(np.median(array)),
        "mean_seconds": float(np.mean(array)),
        "std_seconds": float(np.std(array)),
        "min_seconds": float(np.min(array)),
        "max_seconds": float(np.max(array)),
    }


def _make_assembler(
    case, model, approximation, material, method: str, backend: str, threads: int
):
    mode, method_scale = METHOD_MODES[method]
    return UpdatedLagrangianRKPMAssembler(
        model,
        approximation,
        material,
        stabilization_mode=mode,
        stabilization_scale=method_scale * case.stabilization_scale,
        higher_tangent_step=case.higher_tangent_step,
        assembly_backend=backend,
        assembly_threads=threads,
        assembly_chunk_size=case.assembly_chunk_size,
    )


def benchmark_assembly(
    config: punch.PunchInput,
    boundary: punch.PunchBoundaryConditions,
    repeats: int,
    threads: int,
    temporary_path: Path,
) -> tuple[dict[str, dict], dict[str, object]]:
    print("[benchmark] building msh33 model and RKPM approximation", flush=True)
    imported = punch.import_punch(config)
    setup = punch.apply_boundary_conditions_and_loads(imported, boundary)
    disc = setup.disc
    model = setup.model
    approximation = setup.approx_ip
    constraints = setup.constraints
    unit_force = setup.f_unit
    material = setup.material
    displacement = np.zeros((model.number_of_nodes, 3), dtype=float)
    external_force = unit_force

    results: dict[str, dict] = {}
    systems = {}
    for method in METHODS:
        results[method] = {}
        reference_residual = None
        reference_matrix_norm = None
        for backend in ("numba", "taichi_cpu"):
            print(f"[benchmark] preparing {method}/{backend} assembler", flush=True)
            assembler = _make_assembler(
                config, model, approximation, material,
                method, backend, threads)
            print(
                f"[benchmark] warming up {method}/{backend} "
                "(excluded from timing)", flush=True)
            assembler.assemble(
                displacement, external_force=external_force, need_tangent=True)
            print(
                f"[benchmark] timing {method}/{backend}: "
                f"{repeats} repetitions", flush=True)
            durations, state = _timed_calls(
                lambda: assembler.assemble(
                    displacement, external_force=external_force, need_tangent=True),
                repeats,
            )
            results[method][backend] = _summary(durations)
            results[method][backend]["backend_used"] = (
                assembler.assembly_backend_used)

            constrained_tangent = constraints.apply_tangent(state.tangent)
            system = constraints.prepare_increment_system(
                constrained_tangent, state.residual)
            matrix_norm = float(np.linalg.norm(system.matrix.data))
            if backend == "numba":
                reference_residual = state.residual.copy()
                reference_matrix_norm = matrix_norm
                systems[method] = {
                    "shape": list(system.matrix.shape),
                    "nnz": int(system.matrix.nnz),
                }
                save_npz(
                    temporary_path / f"tangent_{method}.npz",
                    system.matrix, compressed=False)
                np.save(
                    temporary_path / f"rhs_{method}.npy",
                    system.right_hand_side)
            else:
                residual_error = float(
                    np.linalg.norm(state.residual - reference_residual)
                    / max(np.linalg.norm(reference_residual), 1.0))
                matrix_norm_error = abs(
                    matrix_norm - reference_matrix_norm) / max(
                        reference_matrix_norm, 1.0)
                results[method][backend][
                    "relative_residual_difference_vs_numba"] = residual_error
                results[method][backend][
                    "relative_matrix_norm_difference_vs_numba"] = float(
                        matrix_norm_error)

            del system, constrained_tangent, state, assembler
            gc.collect()

    metadata = {
        "mesh": config.mesh_path.name,
        "nodes": int(model.number_of_nodes),
        "dofs": int(3 * model.number_of_nodes),
        "free_dofs": int(constraints.free_dofs.size),
        "linear_systems": systems,
        "grid_shape": list(disc.grid_shape),
    }
    return results, metadata


def benchmark_solvers(
    repeats: int, temporary_path: Path
) -> dict[str, dict]:
    # Import PARDISO before the timed region, but do not solve a warm-up system:
    # pypardiso caches a factorization for an identical matrix, which would turn
    # a warmed-up timing into back-substitution only rather than a direct solve.
    import pypardiso  # noqa: F401

    results = {}
    for method in METHODS:
        matrix = load_npz(temporary_path / f"tangent_{method}.npz").tocsr()
        rhs = np.load(temporary_path / f"rhs_{method}.npy")
        system = AlgebraicSystem(matrix, rhs)
        solvers = {
            "scipy": LinearSystemSolver(equilibrate=True),
            "pardiso": PardisoLinearSystemSolver(),
        }
        results[method] = {}
        for name, solver in solvers.items():
            print(
                f"[benchmark] timing {method}/{name}: "
                f"{repeats} repetitions", flush=True)
            durations, result = _timed_calls(lambda: solver.solve(system), repeats)
            if not result.converged:
                raise RuntimeError(
                    f"{method}/{name} solve failed: relative residual="
                    f"{result.relative_residual:g}")
            results[method][name] = _summary(durations)
            results[method][name]["relative_residual"] = float(
                result.relative_residual)
        del system, matrix, rhs
        gc.collect()
    return results


def _plot_comparison(
    values: dict[str, dict],
    backends: list[tuple[str, str]],
    title: str,
    output: Path,
) -> None:
    positions = np.arange(len(METHODS), dtype=float)
    width = 0.34
    colors = ["#3977b8", "#e27d33"]
    figure, axis = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
    maximum = 0.0
    for index, (backend, label) in enumerate(backends):
        medians = [values[method][backend]["median_seconds"] for method in METHODS]
        deviations = [values[method][backend]["std_seconds"] for method in METHODS]
        offset = (index - 0.5) * width
        bars = axis.bar(
            positions + offset, medians, width, yerr=deviations, capsize=4,
            label=label, color=colors[index], edgecolor="#222222", linewidth=0.7)
        maximum = max(maximum, max(medians))
        for bar, value in zip(bars, medians):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(medians) * 0.015,
                f"{value:.2f}", ha="center", va="bottom", fontsize=8,
                rotation=0)
    axis.set_xticks(positions, METHODS)
    axis.set_ylabel("Wall time (s)")
    axis.set_title(title)
    axis.legend(frameon=False)
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.set_axisbelow(True)
    axis.set_ylim(0.0, maximum * 1.20 if maximum else 1.0)
    figure.savefig(output, dpi=220)
    plt.close(figure)


def write_outputs(
    output_dir: Path,
    assembly: dict[str, dict],
    solvers: dict[str, dict],
    metadata: dict[str, object],
    repeats: int,
    threads: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "case": "punch_updated_lagrangian_full",
        "mesh": metadata["mesh"],
        "methods": list(METHODS),
        "state": "undeformed, pressure=1 MPa",
        "timing_protocol": {
            "assembly_warmup_calls_excluded": 1,
            "solver_warmup_calls_excluded": 0,
            "timed_repetitions": repeats,
            "statistic_plotted": "median",
            "error_bar": "population standard deviation",
            "assembly_scope": "residual and consistent tangent",
            "solver_scope": "equilibration, factorization, solve, residual check",
            "numba_threads": threads,
            "taichi_arch": "cpu",
        },
        "problem": metadata,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy_version,
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "assembly": assembly,
        "linear_solve": solvers,
    }
    (output_dir / "timings.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category", "method", "backend", "sample", "seconds"))
        for category, entries in (("assembly", assembly), ("linear_solve", solvers)):
            for method, method_entries in entries.items():
                for backend, stats in method_entries.items():
                    for sample, seconds in enumerate(
                            stats["samples_seconds"], start=1):
                        writer.writerow(
                            (category, method, backend, sample, f"{seconds:.9f}"))

    _plot_comparison(
        assembly,
        [("numba", "Numba"), ("taichi_cpu", "Taichi (CPU)")],
        "msh33: residual + tangent assembly",
        output_dir / "assembly_taichi_vs_numba.png",
    )
    _plot_comparison(
        solvers,
        [("scipy", "SciPy SuperLU"), ("pardiso", "MKL PARDISO")],
        "msh33: sparse direct solve",
        output_dir / "solve_pardiso_vs_scipy.png",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeats", type=_positive_integer, default=3)
    parser.add_argument(
        "--threads", type=_positive_integer,
        default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1),
        help="Numba worker threads (default: available CPUs)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    config = replace(
        punch.build_case_input(
            args.mesh.expanduser().resolve(), "NSRKPMDEV"),
        assembly_backend="python",
    )
    boundary = replace(
        punch.BOUNDARY_CONDITIONS,
        enforcement="direct",
        load_application="direct",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="punch_backend_benchmark_", dir=output_dir) as temporary:
        temporary_path = Path(temporary)
        assembly, metadata = benchmark_assembly(
            config, boundary, args.repeats, args.threads, temporary_path)
        # Preserve the expensive assembly timings if a later sparse solve is
        # interrupted.  The final timings.json remains the canonical output.
        (output_dir / "assembly_checkpoint.json").write_text(
            json.dumps(
                {
                    "assembly": assembly,
                    "problem": metadata,
                    "temporary_system_directory": str(temporary_path),
                },
                indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        solvers = benchmark_solvers(args.repeats, temporary_path)
    write_outputs(
        output_dir, assembly, solvers, metadata, args.repeats, args.threads)
    print(f"[benchmark] results written to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
