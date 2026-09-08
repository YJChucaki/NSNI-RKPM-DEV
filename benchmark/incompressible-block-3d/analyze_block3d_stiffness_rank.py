"""Rank analysis of the volumetric and deviatoric stiffness blocks.

For each of the three methods and refinement levels 0-2 of the 3-D
incompressible-block benchmark, assemble the volumetric (Kvol, built from
``C_vol``) and deviatoric (Kdev, built from ``C_dev``) parts of the stiffness
matrix and report their exact numerical ranks (dense SVD).

Results are printed and saved to ``results3d/incompressible-block/
stiffness_rank.csv``.
"""

import csv
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parents[1] / "src"))

from assemble.elasticity import assemble_rkpm_elasticity
from nirkpm3d_incompressible_block import NIRKPMIncompressibleBlock3D
from nsrkpm3d_incompressible_block import NSRKPMIncompressibleBlock3D
from nsrkpmdev3d_incompressible_block import NSRKPMDEVIncompressibleBlock3D


METHODS = (
    ("NIRKPM", NIRKPMIncompressibleBlock3D),
    ("NSRKPM", NSRKPMIncompressibleBlock3D),
    ("NSRKPMDEV", NSRKPMDEVIncompressibleBlock3D),
)
LEVELS = (0, 1, 2)
SOLVER_KWARGS = dict(
    length=1.0,
    pressure_load=80.0,
    base_spacing=0.5,
    young_modulus=240.56839,
    poisson_ratio=0.4999,
    basis_order=1,
    stabilization_scale=1.0,
)
OUTPUT = ROOT / "results3d" / "incompressible-block" / "stiffness_rank.csv"


def assemble_part(solver, dni_material, stab_material):
    """Assemble DNI + Taylor stabilization with chosen material matrices."""
    return assemble_rkpm_elasticity(
        num_nodes=solver.num_nodes,
        dimension=3,
        supports=solver.supports,
        shapes=solver.shapes,
        gradients=solver.gradients,
        hessians=solver.hessians,
        integration_indices=solver.physical_indices,
        integration_volume=solver.integration_volume,
        material_matrix=dni_material,
        first_moment=solver.integration_first_moment,
        second_moment=solver.integration_second_moment,
        stabilization_material=stab_material,
        stabilization_scale=solver.stabilization_scale,
    ).stiffness


def physical_submatrix(matrix, solver):
    """Restrict a global matrix to the physical (non-ghost) degrees of freedom."""
    indices = np.empty(3*solver.physical_indices.size, dtype=int)
    for component in range(3):
        indices[component::3] = 3*solver.physical_indices+component
    return matrix[indices][:, indices].tocsr()


def dense_rank(matrix):
    """Exact numerical rank of a dense matrix via SVD."""
    return int(np.linalg.matrix_rank(matrix.toarray()))


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table = []
    print(f"{'method':<10}{'level':<6}{'dofs':>6}"
          f"{'rank_Kvol':>10}{'null_Kvol':>10}"
          f"{'rank_Kdev':>10}{'null_Kdev':>10}")
    for method, solver_class in METHODS:
        for level in LEVELS:
            solver = solver_class(refinement=level, **SOLVER_KWARGS)
            solver.setup_problem()
            mode = solver.stabilization_mode
            C_vol = solver.volumetric_matrix
            C_dev = solver.deviatoric_matrix
            Kvol = assemble_part(
                solver, C_vol, C_vol if mode == "full" else None)
            Kdev = assemble_part(
                solver, C_dev, C_dev if mode in ("full", "deviatoric") else None)

            # consistency check: Kvol + Kdev must equal the assembled K
            difference = (Kvol+Kdev)-solver.stiffness
            consistency = 0.0 if difference.nnz == 0 else float(
                np.max(np.abs(difference.data)))
            if consistency > 1.0e-9*max(
                    Kvol.data.max(), Kdev.data.max(), 1.0):
                raise RuntimeError(
                    f"{method} level {level}: Kvol+Kdev != K ({consistency:.3e})")

            Kvol_phys = physical_submatrix(Kvol, solver)
            Kdev_phys = physical_submatrix(Kdev, solver)
            dofs = Kvol_phys.shape[0]
            rank_vol = dense_rank(Kvol_phys)
            rank_dev = dense_rank(Kdev_phys)

            row = {
                "method": method, "level": level, "dofs": dofs,
                "rank_Kvol": rank_vol, "nullity_Kvol": dofs-rank_vol,
                "rank_Kdev": rank_dev, "nullity_Kdev": dofs-rank_dev,
            }
            table.append(row)
            print(f"{method:<10}{level:<6}{dofs:>6}"
                  f"{rank_vol:>10}{dofs-rank_vol:>10}"
                  f"{rank_dev:>10}{dofs-rank_dev:>10}")

    with OUTPUT.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("Wrote", OUTPUT)


if __name__ == "__main__":
    main()
