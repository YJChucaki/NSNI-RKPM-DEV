"""Shared utilities for the punch CPU strong-scaling benchmarks."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np


PERFORMANCE_ROOT = Path(__file__).resolve().parent
CASE_ROOT = PERFORMANCE_ROOT.parent
PROJECT_ROOT = CASE_ROOT.parents[1]
MAIN_ROOT = CASE_ROOT / "main"
SRC_ROOT = PROJECT_ROOT / "src"
DEFAULT_DATA_ROOT = PERFORMANCE_ROOT / "data"
DEFAULT_THREADS = (1, 2, 4, 8, 16, 32, 64)


def install_import_paths() -> None:
    """Make the case entry point and reusable source packages importable."""
    for path in (MAIN_ROOT, SRC_ROOT):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def positive_integer(value: str) -> int:
    result = int(value)
    if result < 1:
        raise ValueError("value must be positive")
    return result


def parse_threads(value: str) -> tuple[int, ...]:
    values = tuple(positive_integer(item.strip()) for item in value.split(","))
    if not values or len(set(values)) != len(values):
        raise ValueError("thread counts must be a non-empty unique CSV list")
    return values


def repeat_count(threads: int, repeats: int | None) -> int:
    return repeats if repeats is not None else (7 if threads >= 32 else 10)


def statistics(values: list[float]) -> dict[str, float]:
    samples = np.asarray(values, dtype=float)
    if samples.size == 0:
        raise ValueError("at least one timing sample is required")
    return {
        "median_s": float(np.median(samples)),
        "mean_s": float(np.mean(samples)),
        "std_s": float(np.std(samples)),
        "min_s": float(np.min(samples)),
        "max_s": float(np.max(samples)),
    }


def add_scaling(rows: list[dict], group_fields: tuple[str, ...]) -> list[dict]:
    """Add speedup, efficiency, and adjacent marginal gain in-place."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[field] for field in group_fields), []).append(row)
    for group in groups.values():
        group.sort(key=lambda item: int(item["threads"]))
        baseline = next(
            (float(item["median_s"]) for item in group if int(item["threads"]) == 1),
            None,
        )
        previous = None
        for row in group:
            median = float(row["median_s"])
            threads = int(row["threads"])
            row["speedup"] = baseline / median if baseline is not None else ""
            row["efficiency"] = (
                baseline / (threads * median) if baseline is not None else "")
            row["marginal_gain"] = (
                (previous - median) / previous if previous is not None else "")
            previous = median
    return rows


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_state(state_path: Path) -> tuple[dict, np.ndarray, Path]:
    """Load and validate a saved converged punch state."""
    path = state_path.expanduser().resolve()
    folder = path if path.is_dir() else path.parent
    fields_path = folder / "fields.npz" if path.is_dir() else path
    summary_path = folder / "summary.json"
    if not fields_path.is_file():
        raise FileNotFoundError(fields_path)
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    metadata = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(fields_path) as fields:
        if "displacement_coefficients" not in fields:
            raise ValueError(f"{fields_path} has no displacement_coefficients")
        displacement = np.asarray(
            fields["displacement_coefficients"], dtype=float).copy()
    mesh = Path(metadata["mesh"]).expanduser().resolve()
    required = {
        "method": "NSRKPMDEV",
        "pressure_mpa": 320.0,
        "stabilization_mode": "isochoric",
    }
    mismatches = [
        f"{key}={metadata.get(key)!r} (expected {expected!r})"
        for key, expected in required.items()
        if metadata.get(key) != expected
    ]
    if mismatches:
        raise ValueError("state is not the prescribed benchmark state: " + "; ".join(mismatches))
    if not mesh.is_file():
        fallback = CASE_ROOT / "msh" / mesh.name
        if not fallback.is_file():
            raise FileNotFoundError(mesh)
        mesh = fallback
    return metadata, displacement, mesh


def state_fingerprint(metadata: dict, displacement: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(displacement).view(np.uint8))
    for key in ("mesh", "method", "pressure_mpa", "stabilization_mode"):
        digest.update(str(metadata.get(key)).encode("utf-8"))
    return digest.hexdigest()


def isolated_environment(threads: int, solver: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = str(threads if solver else 1)
    env["MKL_NUM_THREADS"] = str(threads if solver else 1)
    return env


def pin_current_process(threads: int) -> list[int]:
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("CPU affinity is unavailable on this platform")
    available = sorted(os.sched_getaffinity(0))
    if threads > len(available):
        raise ValueError(
            f"requested {threads} CPUs but affinity exposes only {len(available)}")
    selected = available[:threads]
    os.sched_setaffinity(0, selected)
    return selected


def machine_metadata() -> dict:
    payload = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
    }
    try:
        completed = subprocess.run(
            ["lscpu", "--json"], check=True, capture_output=True, text=True)
        payload["lscpu"] = json.loads(completed.stdout)
    except (FileNotFoundError, subprocess.CalledProcessError, json.JSONDecodeError):
        payload["lscpu"] = None
    return payload
