"""Safe NPZ/JSON checkpointing for finite-strain committed steps."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from solvers.finite_strain_plasticity import FiniteStrainCommittedStep
from materials.finite_strain_contracts import FiniteStrainJ2State


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"metadata value is not JSON serializable: {type(value)!r}")


def _metadata_path(path: Path) -> Path:
    return path.with_suffix(".json")


def _metadata_contains(actual: Any, expected: Any) -> bool:
    """Return whether ``actual`` contains the requested metadata subset."""
    if isinstance(expected, dict):
        return (isinstance(actual, dict)
                and all(key in actual and _metadata_contains(actual[key], value)
                        for key, value in expected.items()))
    return actual == expected


def save_checkpoint(
        path: Path, step: FiniteStrainCommittedStep, *, metadata: dict) -> None:
    """Atomically save a committed step and its user-supplied metadata."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("checkpoint path must use the .npz suffix")
    if not isinstance(step, FiniteStrainCommittedStep):
        raise TypeError("step must be a FiniteStrainCommittedStep")
    payload = {
        "path_parameter": np.asarray(step.path_parameter),
        "coefficients": step.coefficients,
        "plastic_metric_inverse": step.state.plastic_metric_inverse,
        "equivalent_plastic_strain": step.state.equivalent_plastic_strain,
        "active_point_ids": step.active_point_ids,
        "deformation_gradients": step.deformation_gradients,
        "cauchy": step.cauchy,
        "plastic_increment": step.plastic_increment,
        "physical_residual": step.physical_residual,
        "constraint_residual": step.constraint_residual,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_npz = path.with_suffix(".tmp.npz")
    temporary_json = _metadata_path(path).with_suffix(".tmp.json")
    np.savez_compressed(temporary_npz, **payload)
    digest = hashlib.sha256(temporary_npz.read_bytes()).hexdigest()
    document = {
        "schema_version": 1,
        "npz_sha256": digest,
        "metadata": _jsonable(metadata),
    }
    temporary_json.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")
    temporary_npz.replace(path)
    temporary_json.replace(_metadata_path(path))


def load_checkpoint(
        path: Path, *, expected_metadata: dict | None = None
        ) -> FiniteStrainCommittedStep:
    """Load and validate a checkpoint pair."""
    path = Path(path)
    metadata_path = _metadata_path(path)
    if not path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("checkpoint requires both .npz and .json files")
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    if document.get("schema_version") != 1:
        raise ValueError("unsupported checkpoint schema version")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != document.get("npz_sha256"):
        raise ValueError("checkpoint NPZ hash does not match metadata")
    if expected_metadata is not None:
        expected = _jsonable(expected_metadata)
        if not _metadata_contains(document.get("metadata"), expected):
            raise ValueError("checkpoint metadata does not match the requested model")
    with np.load(path, allow_pickle=False) as data:
        required = {
            "path_parameter", "coefficients", "plastic_metric_inverse",
            "equivalent_plastic_strain", "active_point_ids",
            "deformation_gradients", "cauchy", "plastic_increment",
            "physical_residual", "constraint_residual",
        }
        if set(data.files) != required:
            raise ValueError("checkpoint arrays do not match schema version 1")
        state = FiniteStrainJ2State(
            data["plastic_metric_inverse"],
            data["equivalent_plastic_strain"])
        return FiniteStrainCommittedStep(
            float(data["path_parameter"]), data["coefficients"], state,
            data["active_point_ids"], data["deformation_gradients"],
            data["cauchy"], data["plastic_increment"],
            data["physical_residual"], data["constraint_residual"])


__all__ = ["load_checkpoint", "save_checkpoint"]
