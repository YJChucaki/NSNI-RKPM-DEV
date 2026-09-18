"""Strong-scaling benchmark for Taichi CPU assembly only.

The public mode launches one fresh process per thread count because Taichi fixes
its CPU worker pool at runtime initialization.  The worker never calls Pardiso.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from common import (
    DEFAULT_DATA_ROOT, DEFAULT_THREADS, add_scaling, install_import_paths,
    isolated_environment, machine_metadata, parse_threads, pin_current_process,
    read_state, repeat_count, state_fingerprint, statistics, write_csv,
)

install_import_paths()
import run_punch as punch  # noqa: E402


RAW_FIELDS = (
    "mesh", "method", "state", "threads", "repeat", "need_tangent",
    "wall_time_s", "minimum_jacobian", "residual_norm", "tangent_norm",
)
SUMMARY_FIELDS = (
    "mesh", "method", "state", "threads", "need_tangent", "median_s",
    "mean_s", "std_s", "min_s", "max_s", "speedup", "efficiency",
    "marginal_gain", "relative_residual_difference", "relative_tangent_difference",
)


def build_setup(state_path: Path, threads: int):
    metadata, displacement, mesh = read_state(state_path)
    config = replace(
        punch.CaseConfig(), mesh_path=mesh, method="NSRKPMDEV",
        pressure=float(metadata["pressure_mpa"]), assembly_backend="taichi_cpu",
        assembly_threads=threads,
        boundary_enforcement=metadata.get("boundary_enforcement", "direct"),
        # Older saved results predate this metadata field and used direct load.
        external_load_application=metadata.get("external_load_application", "direct"),
        stabilization_scale=float(metadata.get("stabilization_scale", 1.0)),
        μ=float(metadata.get("shear_modulus_mpa", punch.MU)),
        κ=float(metadata.get("bulk_modulus_mpa", punch.KAPPA)),
    )
    setup = punch.build_setup(config)
    if displacement.shape != (setup.model.number_of_nodes, 3):
        raise ValueError(
            f"state displacement shape {displacement.shape} does not match "
            f"mesh ({setup.model.number_of_nodes}, 3)")
    force = config.pressure * setup.f_unit
    return metadata, displacement, setup, force


def worker(args: argparse.Namespace) -> None:
    affinity = pin_current_process(args.worker_threads) if args.pin else None
    metadata, displacement, setup, force = build_setup(
        args.state, args.worker_threads)
    assembler = setup.assembler
    output = {"runs": [], "threads": args.worker_threads, "affinity": affinity}
    arrays = {}
    for need_tangent in args.modes:
        for _ in range(args.warmup):
            assembler.assemble(
                displacement, external_force=force, need_tangent=need_tangent)
        repeats = repeat_count(args.worker_threads, args.repeats)
        durations = []
        result = None
        for repeat in range(repeats):
            started = time.perf_counter()
            result = assembler.assemble(
                displacement, external_force=force, need_tangent=need_tangent)
            elapsed = time.perf_counter() - started
            durations.append(elapsed)
            output["runs"].append({
                "repeat": repeat + 1,
                "need_tangent": need_tangent,
                "wall_time_s": elapsed,
                "minimum_jacobian": float(result.minimum_jacobian),
                "residual_norm": float(np.linalg.norm(result.residual)),
                "tangent_norm": (
                    float(np.linalg.norm(result.tangent.data))
                    if result.tangent is not None else ""),
            })
        suffix = "tangent" if need_tangent else "residual"
        arrays[f"residual_{suffix}"] = result.residual
        if result.tangent is not None:
            arrays[f"tangent_{suffix}"] = result.tangent.data
    output.update({
        "mesh": Path(metadata["mesh"]).name,
        "method": metadata["method"],
        "state": f"p={metadata['pressure_mpa']:g} MPa",
        "state_fingerprint": state_fingerprint(metadata, displacement),
        "backend": assembler.assembly_backend_used,
    })
    args.worker_output.parent.mkdir(parents=True, exist_ok=True)
    args.worker_output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    np.savez(args.worker_output.with_suffix(".npz"), **arrays)


def orchestrate(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.expanduser().resolve()
    worker_dir = output_dir / ".workers"
    worker_dir.mkdir(parents=True, exist_ok=True)
    modes = [False, True] if args.mode == "both" else [args.mode == "tangent"]
    results = []
    for threads in args.threads:
        output = worker_dir / f"assembly_{threads}.json"
        command = [
            sys.executable, str(Path(__file__).resolve()), "--worker",
            str(threads), "--state", str(args.state), "--worker-output", str(output),
            "--warmup", str(args.warmup), "--mode", args.mode,
        ]
        if args.repeats is not None:
            command += ["--repeats", str(args.repeats)]
        if args.pin:
            command.append("--pin")
        print(f"[assembly] threads={threads}", flush=True)
        subprocess.run(command, check=True, env=isolated_environment(threads))
        results.append(json.loads(output.read_text(encoding="utf-8")))
    fingerprints = {item["state_fingerprint"] for item in results}
    if len(fingerprints) != 1:
        raise RuntimeError("workers did not use the same nonlinear state")

    raw_rows = []
    summary_rows = []
    reference_arrays = np.load(worker_dir / "assembly_1.npz") if 1 in args.threads else None
    for payload in results:
        raw_rows.extend({**run, **{
            "mesh": payload["mesh"], "method": payload["method"],
            "state": payload["state"], "threads": payload["threads"],
        }} for run in payload["runs"])
        arrays = np.load(worker_dir / f"assembly_{payload['threads']}.npz")
        for need_tangent in modes:
            runs = [r for r in payload["runs"] if r["need_tangent"] == need_tangent]
            suffix = "tangent" if need_tangent else "residual"
            row = {
                "mesh": payload["mesh"], "method": payload["method"],
                "state": payload["state"], "threads": payload["threads"],
                "need_tangent": need_tangent,
                **statistics([float(r["wall_time_s"]) for r in runs]),
                "relative_residual_difference": "",
                "relative_tangent_difference": "",
            }
            if reference_arrays is not None:
                reference = reference_arrays[f"residual_{suffix}"]
                row["relative_residual_difference"] = float(
                    np.linalg.norm(arrays[f"residual_{suffix}"] - reference)
                    / max(np.linalg.norm(reference), 1.0))
                tangent_key = f"tangent_{suffix}"
                if tangent_key in arrays:
                    reference = reference_arrays[tangent_key]
                    row["relative_tangent_difference"] = float(
                        np.linalg.norm(arrays[tangent_key] - reference)
                        / max(np.linalg.norm(reference), 1.0))
            summary_rows.append(row)
    add_scaling(summary_rows, ("mesh", "method", "state", "need_tangent"))
    write_csv(output_dir / "assembly_raw.csv", raw_rows, RAW_FIELDS)
    write_csv(output_dir / "assembly_summary.csv", summary_rows, SUMMARY_FIELDS)
    (output_dir / "assembly_metadata.json").write_text(json.dumps({
        "protocol": "one fresh process per Taichi thread count",
        "threads": list(args.threads), "warmup": args.warmup,
        "repeats": args.repeats or "10 (<32), 7 (>=32)",
        "state_fingerprint": next(iter(fingerprints)),
        "other_thread_libraries": 1, "cpu_affinity_enabled": args.pin,
        "machine": machine_metadata(),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[assembly] results written to {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True,
                        help="result folder or fields.npz for a converged p=320 MPa state")
    parser.add_argument("--threads", type=parse_threads, default=DEFAULT_THREADS,
                        help="comma-separated thread counts")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--mode", choices=("residual", "tangent", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--pin", action="store_true", help="pin to the first N available CPUs")
    parser.add_argument("--worker", dest="worker_threads", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.modes = [False, True] if args.mode == "both" else [args.mode == "tangent"]
    if args.warmup < 1 or (args.repeats is not None and args.repeats < 1):
        parser.error("warmup and repeats must be positive")
    if args.worker_threads and args.worker_output is None:
        parser.error("--worker-output is required in worker mode")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    worker(arguments) if arguments.worker_threads else orchestrate(arguments)
