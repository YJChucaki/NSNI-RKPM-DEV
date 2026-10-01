"""Compatibility alias for the shared solid FEM result writer."""
from .fem import write_fem_linear_result_vtu

write_hex8_linear_result_vtu = write_fem_linear_result_vtu
__all__ = ["write_hex8_linear_result_vtu"]
