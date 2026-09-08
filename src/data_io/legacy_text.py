"""Historical text result export for the legacy two-dimensional examples.

The file names and scalar formatting in this module are part of the legacy
benchmark contract.  New code should call :func:`write_legacy_2d_results`
directly; :func:`save_legacy_2d_results` is retained as a descriptive alias.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from postprocessing.metrics import displacement_error_metrics


def write_legacy_2d_results(problem, output_dir) -> None:
    """Write the historical displacement, exact field and error files.

    ``problem`` follows either the legacy PD protocol or the RKPM result
    protocol.  Both formats retain their historical file names.
    """
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    displacement = getattr(problem, "disp_eval", None)
    if displacement is None:
        displacement = getattr(problem, "disp")
    np.savetxt(folder / "disp.txt", displacement)
    np.savetxt(folder / "nodes.txt", problem.ref_pos)
    np.savetxt(folder / "exact.txt", problem.disp_ex)

    # Minimal historical test doubles may only implement the old callbacks.
    if not hasattr(problem, "integration_node_ind"):
        errors = {
            "l2": float(problem.eval_L2_error_disp()),
            "rms": float(problem.eval_RMS_error_disp()),
        }
    else:
        errors = displacement_error_metrics(problem)
    l2_error, rms_error = errors["l2"], errors["rms"]
    (folder / "L2_error_disp.txt").write_text(str(l2_error))
    (folder / "RMS_error_disp.txt").write_text(str(rms_error))
    if hasattr(problem, "disp_coeff"):
        np.savetxt(folder / "disp_coeff.txt", problem.disp_coeff)
    if hasattr(problem, "stress"):
        stress = np.asarray(problem.stress)
        if stress.ndim == 3:
            np.savetxt(folder / "stress.txt", np.column_stack(
                [stress[:, 0, 0], stress[:, 1, 1], stress[:, 0, 1]]))
            poisson = float(getattr(problem, "poisson_ratio", 0.0))
            np.savetxt(folder / "pressure.txt", -(1.0 + poisson) *
                       (stress[:, 0, 0] + stress[:, 1, 1]) / 3.0)
    if "h1" in errors:
        (folder / "H1_error_disp.txt").write_text(str(errors["h1"]))
        if hasattr(problem, "disp_gradient_eval"):
            np.savetxt(folder / "disp_gradient.txt",
                       np.asarray(problem.disp_gradient_eval).reshape(
                           np.asarray(problem.disp_gradient_eval).shape[0], -1))
        if hasattr(problem, "disp_gradient_ex"):
            np.savetxt(folder / "exact_gradient.txt",
                       np.asarray(problem.disp_gradient_ex).reshape(
                           np.asarray(problem.disp_gradient_ex).shape[0], -1))
        if hasattr(problem, "H1_err_disp_absolute"):
            (folder / "H1_error_disp_absolute.txt").write_text(
                str(problem.H1_err_disp_absolute))
        if hasattr(problem, "H1_exact_disp"):
            (folder / "H1_exact_disp.txt").write_text(str(problem.H1_exact_disp))
        for name in (
                "H1_full_err_disp", "H1_full_err_disp_absolute",
                "H1_full_exact_disp", "H1_seminorm_err_disp",
                "H1_seminorm_err_disp_absolute", "H1_exact_seminorm_disp"):
            if hasattr(problem, name):
                filename = name.replace("_err_", "_error_") + ".txt"
                (folder / filename).write_text(str(getattr(problem, name)))
    if hasattr(problem, "L2_err_disp_absolute"):
        (folder / "L2_error_disp_absolute.txt").write_text(
            str(problem.L2_err_disp_absolute))
    if hasattr(problem, "L2_exact_disp"):
        (folder / "L2_exact_disp.txt").write_text(str(problem.L2_exact_disp))
    diagnostics = getattr(problem, "shape_function_diagnostics", None)
    if diagnostics is not None:
        values = diagnostics()
        residual = getattr(problem, "relative_residual_norm", None)
        with (folder / "RKPM_diagnostics.txt").open("w") as stream:
            for key, value in values.items():
                stream.write("%s = %.16e\n" % (key, value))
            if residual is not None:
                stream.write("relative_solver_residual = %.16e\n" % residual)


def save_legacy_2d_results(problem, output_dir) -> None:
    """Compatibility alias for :func:`write_legacy_2d_results`."""
    write_legacy_2d_results(problem, output_dir)


__all__ = ["write_legacy_2d_results", "save_legacy_2d_results"]
