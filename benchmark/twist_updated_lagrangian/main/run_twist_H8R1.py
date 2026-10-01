"""Finite torsion of the square bar with a HEX8 H8R1 discretization.

The case uses the same geometry, material, prescribed rotation, adaptive
continuation, Newton controls, boundary-enforcement choices, and output
conventions as ``run_twist.py``.  Only the approximation and integration
configuration changes: HEX8 shape functions use a 2x2x2 isochoric rule and
one center-point volumetric rule.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from scipy.sparse import csr_matrix


CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(CASE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_twist as common  # noqa: E402
from approximation.fem import Hex8, FiniteElementApproximationData  # noqa: E402
from assemble import FiniteStrainGaussAssembler  # noqa: E402
from core import ComputationalModel, DirichletCondition  # noqa: E402
from integration import (  # noqa: E402
    GaussIntegrationData, Hex8SelectiveIntegrationData,
    tensor_product_gauss_rule,
)
from postprocessing import recover_field
from materials import UpdatedLagrangianNeoHookean  # noqa: E402
from preprocessing import (  # noqa: E402
    MeshData,
    build_model,
    gauss_integration_from_mesh,
    mesh_characteristic_spacing,
)
from twist_geometry import read_twist_mesh, cartesian_metadata  # noqa: E402
from solvers import (  # noqa: E402
    NonlinearConstraintHandler,
    ULPenaltyConstraints,
    build_direct_dof_constraints,
)


DEFAULT_MESH = CASE_ROOT / "msh" / "twist_hex8_uniform_5x5x30.msh"
METHOD = "H8R1"


@dataclass(frozen=True)
class CaseConfig(common.TwistCaseConfig):
    """H8R1 specialization of the shared twist controls."""

    allowed_methods: ClassVar[tuple[str, ...]] = (METHOD,)
    allowed_assembly_backends: ClassVar[tuple[str, ...]] = (
        "python", "taichi_cpu")
    assembly_backend_error: ClassVar[str] = (
        "FEM Gauss assembly supports python and taichi_cpu")
    mesh_path: Path = DEFAULT_MESH
    method: str = METHOD
    assembly_backend: str = "python"
    assembly_threads: int = common.ASSEMBLY_THREADS

    def __post_init__(self):
        super().__post_init__()
        if self.assembly_threads < 0:
            raise ValueError("assembly_threads must be non-negative")


@dataclass(frozen=True)
class TwistDiscretization:
    """HEX8 mesh and plotting metadata for one twist case."""

    geometry: MeshData
    full_integration: GaussIntegrationData
    center_integration: GaussIntegrationData
    axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    grid_indices: np.ndarray | None

    @property
    def grid_shape(self) -> tuple[int, int, int] | None:
        return (None if self.axes is None else
                tuple(len(axis) for axis in self.axes))

    @property
    def is_structured(self) -> bool:
        return self.grid_shape is not None

    @property
    def resolution_label(self) -> str:
        if self.grid_shape is None:
            return f"unstructured-{len(self.geometry.points)}nodes"
        return "x".join(map(str, self.grid_shape))


@dataclass(frozen=True)
class TwistSetup:
    """Load-independent H8R1 objects used by the shared continuation loop."""

    config: CaseConfig
    discretization: TwistDiscretization
    model: ComputationalModel
    approximation: FiniteElementApproximationData
    material: UpdatedLagrangianNeoHookean
    assembler: FiniteStrainGaussAssembler
    constraints: NonlinearConstraintHandler
    alpha_pen: float


@dataclass(frozen=True)
class RecoveredFields:
    """Native integration fields and their nodal visualization projection."""

    displacement: np.ndarray
    integration_displacement: np.ndarray
    jacobian: np.ndarray
    stress: np.ndarray
    pressure: np.ndarray
    energy_density: np.ndarray


@dataclass(frozen=True)
class CaseResult:
    config: CaseConfig
    setup: TwistSetup
    coefficients: np.ndarray
    fields: RecoveredFields
    history: tuple[common.ULNewtonIteration, ...]
    load_states: tuple[common.LoadState, ...]
    accepted_steps: int
    rejected_steps: int


def import_mesh(mesh_path: Path) -> TwistDiscretization:
    """Read an all-HEX8 Gmsh mesh and construct its paired 8+1 rules."""
    geometry = read_twist_mesh(mesh_path)
    volume_blocks = tuple(
        block for block in geometry.cells
        if block.cell_type in ("tetra", "hexahedron", "wedge", "pyramid"))
    if not volume_blocks or any(
            block.cell_type != "hexahedron" for block in volume_blocks):
        raise ValueError("H8R1 requires an all-HEX8 volume mesh")

    axes, grid_indices = cartesian_metadata(geometry.points)

    return TwistDiscretization(
        geometry=geometry,
        full_integration=gauss_integration_from_mesh(geometry, order=2),
        center_integration=gauss_integration_from_mesh(geometry, order=1),
        axes=axes,
        grid_indices=grid_indices,
    )


def build_setup(config: CaseConfig) -> TwistSetup:
    """Build the HEX8 approximation and plug it into the shared solver API."""
    discretization = import_mesh(config.mesh_path)
    model = build_model(
        discretization.geometry,
        integration_data=discretization.full_integration,
        boundary_conditions=(
            DirichletCondition("z_min", (0, 1, 2), 0.0),
            DirichletCondition("z_max", (0, 1, 2), 0.0),
        ),
        metadata={"case": "twist_updated_lagrangian", "method": METHOD},
    )
    reference_points, _ = tensor_product_gauss_rule(2, 3)
    approximation = Hex8().evaluate_reference(model, reference_points)
    material = UpdatedLagrangianNeoHookean(
        config.shear_modulus, config.bulk_modulus)
    assembler = FiniteStrainGaussAssembler(
        model,
        approximation,
        material,
        integration_config=Hex8SelectiveIntegrationData(
            discretization.full_integration,
            discretization.center_integration),
        assembly_backend=config.assembly_backend,
        assembly_threads=config.assembly_threads,
    )

    fixed = build_direct_dof_constraints(model, field_dimension=3)
    prescribed = lambda factor: common.direct_prescribed_values(
        model, fixed.dofs, factor, config.twist_radians)
    if config.boundary_enforcement == "direct":
        constraints = NonlinearConstraintHandler(
            assembler.num_dofs,
            fixed_dofs=fixed.dofs,
            prescribed_values=prescribed,
        )
        alpha_pen = 0.0
    else:
        rows = np.arange(fixed.dofs.size)
        matrix = csr_matrix(
            (np.ones(fixed.dofs.size), (rows, fixed.dofs)),
            shape=(fixed.dofs.size, assembler.num_dofs),
        )
        spacings = [
            np.max(np.diff(axis)) for axis in discretization.axes
        ] if discretization.axes is not None else [
            mesh_characteristic_spacing(discretization.geometry)]
        alpha_pen = (
            config.penalty_factor*config.bulk_modulus*float(max(spacings)))
        constraints = NonlinearConstraintHandler(
            assembler.num_dofs,
            penalty_constraints=ULPenaltyConstraints(
                matrix, prescribed, alpha_pen),
        )
    return TwistSetup(
        config, discretization, model, approximation, material,
        assembler, constraints, alpha_pen)


def project_ip_field(setup: TwistSetup, values: np.ndarray) -> np.ndarray:
    """Volume-average integration values to connected element nodes."""
    values = np.asarray(values)
    result = np.zeros((setup.model.number_of_nodes,)+values.shape[1:])
    weights_node = np.zeros(setup.model.number_of_nodes)
    for element, support in enumerate(setup.assembler.connectivity):
        sl = setup.discretization.full_integration.cell_point_slice(element)
        weights = setup.discretization.full_integration.cells[element].weights
        np.add.at(result, support, np.tensordot(weights, values[sl], axes=(0, 0)))
        np.add.at(weights_node, support, weights.sum())
    if np.any(weights_node == 0):
        raise ValueError("mesh contains nodes outside the finite-element topology")
    return result/weights_node.reshape((-1,)+(1,)*(values.ndim-1))


def recover_state(setup: TwistSetup, coefficients: np.ndarray) -> RecoveredFields:
    """Recover H8R1 full-rule fields and nodal plotting fields."""
    coefficients = np.asarray(coefficients, dtype=float)
    native = setup.assembler.evaluate_fields(coefficients)
    integration_displacement = recover_field(
        setup.approximation.supports, setup.approximation.values, coefficients)
    return RecoveredFields(
        displacement=coefficients.copy(),
        integration_displacement=integration_displacement,
        jacobian=native.deformation_jacobian,
        stress=native.cauchy_stress,
        pressure=native.pressure,
        energy_density=native.energy_density,
    )


def reaction_torque(
        setup: TwistSetup,
        coefficients: np.ndarray,
        load_factor: float,
        assembly=None,
        ) -> float:
    """Return the top-clamp reaction torque about the current z axis."""
    reaction = np.zeros(setup.assembler.num_dofs)
    if setup.constraints.penalty is None:
        state = (setup.assembler.assemble(coefficients, need_tangent=False)
                 if assembly is None else assembly)
        fixed = setup.constraints.fixed_dofs
        reaction[fixed] = -state.residual[fixed]
    else:
        reaction[:] = setup.constraints.penalty.residual(
            coefficients, load_factor)
    top = setup.model.node_sets["z_max"]
    current = setup.model.nodes[top]+coefficients[top]
    top_reaction = reaction.reshape(-1, 3)[top]
    return float(np.sum(
        current[:, 0]*top_reaction[:, 1]
        - current[:, 1]*top_reaction[:, 0]))


def run_case(config: CaseConfig, setup: TwistSetup | None = None) -> CaseResult:
    """Build, solve, recover, and package one H8R1 torsion calculation."""
    setup = build_setup(config) if setup is None else setup
    coefficients, history, states, accepted, rejected = (
        common.continue_rotation(setup))
    return CaseResult(
        config, setup, coefficients, recover_state(setup, coefficients),
        history, states, accepted, rejected)


def save_case_result(result: CaseResult) -> Path:
    """Use the shared twist writer with FEM recovery and projection."""
    fields = result.fields
    shared = common.CaseResult(
        result.config, result.setup, result.coefficients, fields.displacement,
        fields.integration_displacement, fields.jacobian, fields.stress,
        fields.pressure, fields.energy_density, result.history, result.load_states,
        result.accepted_steps, result.rejected_steps)

    def recover(setup, coefficients):
        f = recover_state(setup, coefficients)
        return (f.displacement, f.integration_displacement, f.jacobian,
                f.stress, f.pressure, f.energy_density)

    def measure(setup, coefficients, factor):
        assembly = setup.assembler.assemble(coefficients, need_tangent=False)
        return reaction_torque(setup, coefficients, factor, assembly), assembly.strain_energy

    points, weights = result.setup.discretization.full_integration.flatten()
    return common.write_twist_result(
        shared, recover=recover, project=project_ip_field, measure=measure,
        integration_points=points, integration_weights=weights,
        metadata={"formulation": "finite_strain_reference_3d",
                  "integration": "isochoric_2x2x2_volumetric_1x1x1",
                  "elements": result.setup.assembler.element_count})


def argument_parser() -> argparse.ArgumentParser:
    parser = common.argument_parser(fem=True)
    parser.description = __doc__
    parser.set_defaults(mesh=DEFAULT_MESH)
    return parser


def config_from_arguments(arguments: argparse.Namespace) -> CaseConfig:
    return common.config_from_namespace(
        CaseConfig, arguments, mesh_path=arguments.mesh, method=METHOD)


def main() -> None:
    arguments = argument_parser().parse_args()
    config = config_from_arguments(arguments)
    started = time.perf_counter()
    common.terminal_log(
        f"[{METHOD}] reading HEX8 mesh and building 8+1 integration: "
        f"msh={config.mesh_path.name} ({config.mesh_path})")
    try:
        setup = build_setup(config)
        common.terminal_log(
            f"[{METHOD}] setup ready: nodes={setup.model.number_of_nodes}, "
            f"elements={setup.assembler.element_count}, "
            f"mesh={setup.discretization.resolution_label}, "
            f"dofs={setup.assembler.num_dofs}, "
            f"backend={setup.assembler.assembly_backend_used}")
        result = run_case(config, setup)
        folder = save_case_result(result)
    except Exception as error:
        folder = common.save_case_failure(config, error)
        common.terminal_log(
            f"[{METHOD}] failed after {time.perf_counter()-started:.2f} s: "
            f"{type(error).__name__}: {error}; diagnostics={folder}")
        raise
    common.terminal_log(
        f"[{METHOD}] completed in {time.perf_counter()-started:.2f} s; "
        f"results={folder}")


if __name__ == "__main__":
    main()
