"""Runtime selection and configuration for updated-Lagrangian backends.

Optional compiler packages are imported only when their backend is selected
(or when auto selection probes a supported Numba configuration).
"""

import os
import numpy as np

from materials.updated_lagrangian import (
    UpdatedLagrangianNeoHookean, UpdatedLagrangianPunchNeoHookean,
)

ASSEMBLY_BACKENDS = ("python", "numba", "taichi_cpu")

AUTO_ASSEMBLY_THREADS = 0
"""Sentinel for ``assembly_threads``: use every CPU available to the process."""


def available_cpu_count() -> int:
    """Return the CPUs this process may actually use.

    ``os.cpu_count()`` ignores the scheduler and cgroup restrictions that
    apply to the current process, so an affinity query is preferred whenever
    the platform provides one.
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            available = len(os.sched_getaffinity(0))
        except OSError:  # pragma: no cover - platform-specific failure
            available = 0
        if available > 0:
            return available
    return max(1, int(os.cpu_count() or 1))


def resolve_assembly_threads(assembly_threads: int) -> int:
    """Turn an ``assembly_threads`` request into a concrete worker count.

    ``0`` selects every CPU available to the process; a positive value is
    honoured as-is.  Resolution happens once, at assembler construction, so
    the value handed to Taichi/Numba is always explicit.
    """
    requested = int(assembly_threads)
    if requested == AUTO_ASSEMBLY_THREADS:
        return available_cpu_count()
    if requested < 0:
        raise ValueError(
            "assembly_threads must be non-negative "
            "(0 selects all available CPUs)")
    return requested


def configure_compiled_backend(assembler) -> None:
    if assembler.fbar_domains is not None:
        if assembler.assembly_backend not in ("auto", "python"):
            raise ValueError(
                "nonlocal volumetric projection currently requires the "
                "python assembly backend")
        assembler.use_compiled_assembly = False
        assembler.assembly_backend_used = "python"
        return
    common_compiled_geometry = (
        assembler.quadrature.is_nodal
        and assembler.dimension == 3
        and np.array_equal(
            assembler.integration_indices, np.arange(assembler.num_nodes)))
    numba_supported = (
        common_compiled_geometry
        and isinstance(assembler.material, UpdatedLagrangianPunchNeoHookean))
    taichi_supported = (
        common_compiled_geometry
        and isinstance(assembler.material, UpdatedLagrangianNeoHookean))
    numba_punch = None
    if (assembler.assembly_backend == "numba"
            or (assembler.assembly_backend == "auto" and numba_supported)):
        from . import numba_punch
    if assembler.assembly_backend == "numba" and not numba_punch.AVAILABLE:
        raise ImportError(
            "the numba assembly backend requires the optional 'numba' package")
    if assembler.assembly_backend == "numba" and not numba_supported:
        raise ValueError(
            "the numba backend currently supports only the 3-D punch material")
    if assembler.assembly_backend in ("taichi_cpu", "taichi_cuda"):
        from . import taichi_updated_lagrangian
        if not taichi_supported:
            raise ValueError(
                "the Taichi backend requires a 3-D updated-Lagrangian "
                "Neo-Hookean model with one integration point per node")
        if not taichi_updated_lagrangian.AVAILABLE:
            raise ImportError(
                "the selected Taichi assembly backend requires the optional "
                "'taichi' package")
        assembler._taichi_backend = (
            taichi_updated_lagrangian.TaichiUpdatedLagrangianBackend(
                "cpu" if assembler.assembly_backend == "taichi_cpu" else "cuda",
                assembler,
            )
        )
        assembler.use_compiled_assembly = False
        assembler.assembly_backend_used = assembler.assembly_backend
        return
    assembler.use_compiled_assembly = (
        numba_supported and numba_punch is not None and numba_punch.AVAILABLE
        and assembler.assembly_backend != "python")
    assembler.assembly_backend_used = (
        "numba" if assembler.use_compiled_assembly else "python")
    if not assembler.use_compiled_assembly:
        return

    assembler.assembly_threads = numba_punch.set_num_threads(
        assembler.assembly_threads)
