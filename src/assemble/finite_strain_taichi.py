"""Finite-strain RKPM assembler entry points using the Taichi material map.

Global sparse scatter remains the common Python assembler; constitutive point
evaluation is executed on the selected Taichi CPU or CUDA arch.
"""

from .finite_strain_plasticity import FiniteStrainNIRKPMAssembler
from .finite_strain_stabilized_plasticity import (
    FiniteStrainNSRKPMAssembler,
    FiniteStrainNSRKPMDEVAssembler,
)


class TaichiFiniteStrainNIRKPMAssembler(FiniteStrainNIRKPMAssembler):
    backend_name = "taichi"


class TaichiFiniteStrainNSRKPMAssembler(FiniteStrainNSRKPMAssembler):
    backend_name = "taichi"


class TaichiFiniteStrainNSRKPMDEVAssembler(FiniteStrainNSRKPMDEVAssembler):
    backend_name = "taichi"


__all__ = [
    "TaichiFiniteStrainNIRKPMAssembler",
    "TaichiFiniteStrainNSRKPMAssembler",
    "TaichiFiniteStrainNSRKPMDEVAssembler",
]
