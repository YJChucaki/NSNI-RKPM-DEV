"""Small finite-strain plasticity interface benchmark.

The GAUSS and direct-nodal RKPM choices integrate the same affine field.
This is a material/assembly/solver smoke benchmark, not a spatial convergence
study.  Restart files are verified against the complete model signature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"src"))

from approximation.meshfree.geometry import RkpmApproximationData  # noqa: E402
from assemble import (  # noqa: E402
    FiniteStrainNSRKPMAssembler,
    FiniteStrainNSRKPMDEVAssembler,
    FiniteStrainNIRKPMAssembler,
    FiniteStrainPlasticityRKPMAssembler,
    NumbaFiniteStrainNIRKPMAssembler,
    NumbaFiniteStrainNSRKPMAssembler,
    NumbaFiniteStrainNSRKPMDEVAssembler,
    TaichiFiniteStrainNIRKPMAssembler,
    TaichiFiniteStrainNSRKPMAssembler,
    TaichiFiniteStrainNSRKPMDEVAssembler,
)
from core import ComputationalModel  # noqa: E402
from data_io import load_checkpoint, save_checkpoint  # noqa: E402
from formulations.finite_strain import deformation_gradients  # noqa: E402
from integration import (  # noqa: E402
    BackgroundCell,
    GaussIntegrationData,
    NodalIntegrationData,
)
from materials import (  # noqa: E402
    FiniteStrainJ2Hencky,
    NumbaFiniteStrainJ2Hencky,
)
from solvers import (  # noqa: E402
    FiniteStrainExternalLoad,
    FiniteStrainNewtonOptions,
    FiniteStrainPlasticityNewtonSolver,
    NonlinearConstraintHandler,
    dead_external_load,
)


def build_case(case: str, method: str = "GAUSS", backend: str = "NUMPY"):
    method = str(method).upper()
    backend = str(backend).upper()
    if backend not in ("NUMPY", "NUMBA", "TAICHI"):
        raise ValueError("backend must be NUMPY, NUMBA, or TAICHI")
    nodes = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    point = np.array([[0.0, 0.0, 0.0]])
    support = np.array([0, 1])
    gradient = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    if method == "GAUSS":
        evaluation_points = point
        supports = [support]
        gradients = [gradient]
        integration_data = GaussIntegrationData(
            2, (BackgroundCell(support, point, np.array([1.0])),))
    elif method in ("NIRKPM", "NSRKPM", "NSRKPMDEV"):
        evaluation_points = nodes
        supports = [support.copy(), support.copy()]
        gradients = [gradient.copy(), gradient.copy()]
        integration_data = NodalIntegrationData(
            indices=np.array([0, 1]), volumes=np.array([0.5, 0.5]),
            first_moments=np.zeros((2, 3)),
            second_moments=np.zeros((2, 3, 3)))
    else:
        raise ValueError("method must be GAUSS, NIRKPM, NSRKPM, or NSRKPMDEV")
    approximation = RkpmApproximationData.from_arrays(
        evaluation_points=evaluation_points,
        supports=supports,
        gradients=gradients,
        hessians=[np.zeros((2, 3, 3)) for _ in supports])
    model = ComputationalModel(
        nodes=nodes, integration_data=integration_data)
    material_type = {
        "NUMPY": FiniteStrainJ2Hencky,
        "NUMBA": NumbaFiniteStrainJ2Hencky,
    }.get(backend)
    if backend == "TAICHI":
        from materials.finite_strain_j2_taichi import (  # noqa: E402
            TaichiFiniteStrainJ2Hencky,
        )
        material_type = TaichiFiniteStrainJ2Hencky
    material = material_type(
        young_modulus=210_000.0, poisson_ratio=0.3,
        initial_yield_stress=100.0, linear_hardening=1_000.0,
        saturation_increment=150.0, saturation_rate=10.0)
    assembler_type = {
        "GAUSS": FiniteStrainPlasticityRKPMAssembler,
        "NIRKPM": FiniteStrainNIRKPMAssembler,
        "NSRKPM": FiniteStrainNSRKPMAssembler,
        "NSRKPMDEV": FiniteStrainNSRKPMDEVAssembler,
    }[method]
    if backend == "NUMBA":
        assembler_type = {
            "NIRKPM": NumbaFiniteStrainNIRKPMAssembler,
            "NSRKPM": NumbaFiniteStrainNSRKPMAssembler,
            "NSRKPMDEV": NumbaFiniteStrainNSRKPMDEVAssembler,
        }.get(method, assembler_type)
    if backend == "TAICHI":
        assembler_type = {
            "NIRKPM": TaichiFiniteStrainNIRKPMAssembler,
            "NSRKPM": TaichiFiniteStrainNSRKPMAssembler,
            "NSRKPMDEV": TaichiFiniteStrainNSRKPMDEVAssembler,
        }.get(method, assembler_type)
    assembler = assembler_type(model, approximation, material)
    target = np.zeros((2, 3))
    free_components = [0]
    if case == "uniaxial":
        target[1, 0] = 0.20
    elif case == "shear":
        target[1, 1] = 0.50
        free_components = [1]
    elif case == "nonproportional":
        target[1, 0] = 0.20
        target[1, 1] = 0.50
        free_components = [0, 1]
    else:
        raise ValueError("case must be uniaxial, shear, or nonproportional")
    target_force = assembler.assemble(
        target, assembler.initial_state()).internal_force
    all_dofs = set(range(assembler.num_dofs))
    free_dofs = {assembler.dimension*1+component for component in free_components}
    fixed_dofs = np.asarray(sorted(all_dofs-free_dofs), dtype=int)
    constraints = NonlinearConstraintHandler(
        assembler.num_dofs, fixed_dofs=fixed_dofs,
        prescribed_values=np.zeros(fixed_dofs.size))
    if case != "nonproportional":
        external_load = dead_external_load(target_force)
    else:
        first_target = np.zeros_like(target)
        first_target[1, 0] = target[1, 0]
        first_force = assembler.assemble(
            first_target, assembler.initial_state()).internal_force
        zero_tangent = csr_matrix((assembler.num_dofs, assembler.num_dofs))

        def external_load(coefficients, path_parameter, need_tangent):
            del coefficients
            s = float(path_parameter)
            force = (2.0*s*first_force if s <= 0.5 else
                     first_force+(2.0*s-1.0)*(target_force-first_force))
            return FiniteStrainExternalLoad(
                force, zero_tangent if need_tangent else None)

    return assembler, material, constraints, external_load


def model_metadata(case, method, assembler, material, backend):
    """Return immutable identity data used to reject incompatible restarts."""
    digest = hashlib.sha256()
    arrays = [
        assembler.model.nodes, assembler.quadrature.points,
        assembler.quadrature.weights, assembler.integration_indices,
    ]
    arrays.extend(assembler.supports)
    arrays.extend(assembler.gradients)
    arrays.extend(assembler.hessians)
    if hasattr(assembler, "subcell_offsets"):
        arrays.append(assembler.subcell_offsets)
        arrays.append(assembler.subcell_weights)
    arrays.append(np.asarray(assembler.quadrature.first_moments))
    arrays.append(np.asarray(assembler.quadrature.second_moments))
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    parameters = {
        "young_modulus": material.young_modulus,
        "poisson_ratio": material.poisson_ratio,
        "initial_yield_stress": material.initial_yield_stress,
        "linear_hardening": material.linear_hardening,
        "saturation_increment": material.saturation_increment,
        "saturation_rate": material.saturation_rate,
    }
    digest.update(json.dumps(parameters, sort_keys=True).encode("utf-8"))
    return {
        "case": case,
        "method": method,
        "backend": backend,
        "load_path": ("sequential-tension-then-shear-v1"
                      if case == "nonproportional" else "proportional-dead-load-v1"),
        "kinematics": "three-dimensional",
        "material": "finite-strain-j2-hencky",
        "material_parameters": parameters,
        "units": "mm-N-MPa",
        "discretization_sha256": digest.hexdigest(),
        "state_layout": getattr(assembler, "state_layout_version", "nodal-v1"),
        "subcell_count": int(getattr(assembler, "subcell_count", 1)),
    }


def validate_restart(step, assembler, material):
    """Reconstruct kinematics and stress before accepting a committed step."""
    expected_shape = (assembler.num_nodes, assembler.dimension)
    if step.coefficients.shape != expected_shape:
        raise ValueError("restart coefficients have the wrong shape")
    active = np.asarray(getattr(
        assembler, "_subcell_point_ids", assembler.integration_indices), dtype=int)
    if not np.array_equal(step.active_point_ids, active):
        raise ValueError("restart integration-point order does not match")
    if step.state.point_count != assembler.num_points:
        raise ValueError("restart material state has the wrong point count")
    if hasattr(assembler, "_kinematics"):
        gradients = assembler._kinematics(step.coefficients)
    else:
        gradients = deformation_gradients(
            step.coefficients,
            [assembler.supports[index] for index in active],
            [assembler.gradients[index] for index in active],
            dimension=assembler.dimension)
    if not np.allclose(
            gradients, step.deformation_gradients, rtol=1.0e-11, atol=1.0e-12):
        raise ValueError("restart deformation gradients do not match coefficients")
    observed = material.observe(gradients, step.state.take(active))
    if not np.allclose(
            observed.cauchy, step.cauchy, rtol=1.0e-10, atol=1.0e-8):
        raise ValueError("restart stress does not match the committed state")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        help="optional JSON file with benchmark parameters")
    parser.add_argument("--case", choices=("uniaxial", "shear", "nonproportional"))
    parser.add_argument("--method", choices=(
        "GAUSS", "NIRKPM", "NSRKPM", "NSRKPMDEV"))
    parser.add_argument("--backend", choices=("NUMPY", "NUMBA", "TAICHI"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--final-path", type=float,
                        help="final continuation parameter (default: 1)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--restart", type=Path,
                        help="committed .npz checkpoint to continue from")
    args = parser.parse_args()

    config = {}
    if args.config is not None:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("benchmark config must contain a JSON object")
        unknown = set(config)-{
            "case", "method", "backend", "steps", "final_path",
            "output_dir", "restart"}
        if unknown:
            raise ValueError(f"unknown benchmark config keys: {sorted(unknown)}")

    def setting(name, default):
        value = getattr(args, name)
        return default if value is None and name not in config else (
            config.get(name) if value is None else value)

    case = setting("case", "uniaxial")
    method = str(setting("method", "GAUSS")).upper()
    backend = str(setting("backend", "NUMPY")).upper()
    steps = int(setting("steps", 20))
    final_path = float(setting("final_path", 1.0))
    output_dir = Path(setting(
        "output_dir", Path(__file__).parents[1]/"result"))
    restart_path = setting("restart", None)
    restart_path = None if restart_path is None else Path(restart_path)
    if steps < 1 or not 0.0 < final_path <= 1.0:
        raise ValueError("steps must be positive and final_path must lie in (0,1]")
    assembler, material, constraints, external_load = build_case(
        case, method, backend)
    identity = model_metadata(case, method, assembler, material, backend)
    solver = FiniteStrainPlasticityNewtonSolver(
        assembler, constraints=constraints,
        external_load=external_load,
        options=FiniteStrainNewtonOptions(maximum_iterations=40))
    initial_step = None
    if restart_path is not None:
        initial_step = load_checkpoint(
            restart_path, expected_metadata={"model": identity})
        validate_restart(initial_step, assembler, material)
    start = 0.0 if initial_step is None else initial_step.path_parameter
    if start > final_path:
        raise ValueError("restart path is beyond final_path")
    if start < final_path:
        path_points = np.linspace(
            start+(final_path-start)/steps, final_path, steps)
        committed_step = solver.solve(
            path_points, initial_step=initial_step).committed_step
    elif initial_step is not None:
        # A completed checkpoint is still useful as a validation/readback run.
        committed_step = initial_step
    else:
        raise ValueError("final_path must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    name = case if method == "GAUSS" else f"{method.lower()}-{case}"
    checkpoint = output_dir/f"{name}.npz"
    save_checkpoint(checkpoint, committed_step, metadata={
        "model": identity,
        "run": {"steps": steps, "final_path": final_path},
    })
    print(f"method={method} backend={backend} case={case} "
          f"path={committed_step.path_parameter:g} "
          f"plastic_points={np.count_nonzero(committed_step.plastic_increment)} "
          f"eqp_max={np.max(committed_step.state.equivalent_plastic_strain):.6e} "
          f"checkpoint={checkpoint}")


if __name__ == "__main__":
    main()
