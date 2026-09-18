"""Export one fixed constrained ``K_ff x = rhs_f`` from a saved punch state."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import save_npz

from common import DEFAULT_DATA_ROOT, install_import_paths, read_state, state_fingerprint

install_import_paths()
import run_punch as punch  # noqa: E402


def export(state_path: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    metadata, displacement, mesh = read_state(state_path)
    config = replace(
        punch.CaseConfig(), mesh_path=mesh, method="NSRKPMDEV",
        pressure=float(metadata["pressure_mpa"]), assembly_backend="taichi_cpu",
        assembly_threads=1,
        boundary_enforcement=metadata.get("boundary_enforcement", "direct"),
        # Older saved results predate this metadata field and used direct load.
        external_load_application=metadata.get("external_load_application", "direct"),
        stabilization_scale=float(metadata.get("stabilization_scale", 1.0)),
        μ=float(metadata.get("shear_modulus_mpa", punch.MU)),
        κ=float(metadata.get("bulk_modulus_mpa", punch.KAPPA)),
    )
    setup = punch.build_setup(config)
    if displacement.shape != (setup.model.number_of_nodes, 3):
        raise ValueError("saved state and mesh have incompatible node counts")
    force = config.pressure * setup.f_unit
    state = setup.assembler.assemble(
        displacement, external_force=force, need_tangent=True)
    constrained = setup.constraints.apply_tangent(state.tangent)
    system = setup.constraints.prepare_increment_system(constrained, state.residual)

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = mesh.stem.removeprefix("punch_tet4_uniform_")
    matrix_path = output_dir / f"K_{tag}.npz"
    rhs_path = output_dir / f"rhs_{tag}.npy"
    metadata_path = output_dir / f"metadata_{tag}.json"
    save_npz(matrix_path, system.matrix.tocsr(), compressed=False)
    np.save(rhs_path, system.right_hand_side)
    payload = {
        "mesh": mesh.name,
        "method": metadata["method"],
        "state": f"p={metadata['pressure_mpa']:g} MPa",
        "state_fingerprint": state_fingerprint(metadata, displacement),
        "matrix_file": matrix_path.name,
        "rhs_file": rhs_path.name,
        "matrix_shape": list(system.matrix.shape),
        "dofs": int(system.matrix.shape[0]),
        "nnz": int(system.matrix.nnz),
        "matrix_format": "csr",
        "matrix_dtype": str(system.matrix.dtype),
        "rhs_norm": float(np.linalg.norm(system.right_hand_side)),
        "residual_norm_before_constraints": float(np.linalg.norm(state.residual)),
        "minimum_jacobian": float(state.minimum_jacobian),
        "boundary_enforcement": config.boundary_enforcement,
        "external_load_application": config.external_load_application,
        "material": {"mu_mpa": config.μ, "kappa_mpa": config.κ},
        "horizon_factor": config.horizon_factor,
        "stabilization_mode": "isochoric",
        "stabilization_scale": config.stabilization_scale,
    }
    metadata_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return matrix_path, rhs_path, metadata_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, required=True,
                        help="result folder or fields.npz for a converged p=320 MPa state")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_DATA_ROOT / "linear_system")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    outputs = export(args.state, args.output_dir)
    print("[export] wrote " + ", ".join(str(path) for path in outputs))
