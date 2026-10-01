"""Compatibility names for the HEX8 definition and shared FEM evaluator."""
from .elements import HEX8, hex8_shape_functions
from .evaluation import FiniteElement, FiniteElementTopology, FiniteElementApproximationData

Hex8Topology = FiniteElementTopology
Hex8ApproximationData = FiniteElementApproximationData

class Hex8(FiniteElement):
    def __init__(self, maximum_jacobian_condition=1.e12):
        super().__init__(maximum_jacobian_condition=maximum_jacobian_condition, element=HEX8)
