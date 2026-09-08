"""Small-deformation checks for the NSRKPMstab constitutive split."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
sys.path.insert(0, str(
    Path(__file__).resolve().parents[1]/"benchmark"/"cantilever"))
from approximation import meshfree as ns
import nsni_pd_run_cantilever as cantilever


def test_stabilization_material_uses_shear_for_volume():
    problem = cantilever.build_problem(ns.NSRKPMstab, 0, 0.3, 0.0)
    problem.setup_problem()
    m = np.array([1.0, 1.0, 0.0])
    np.testing.assert_allclose(
        problem.C_STAB_VOL_VOIGT,
        problem.shear_modulus*np.outer(m, m))
    np.testing.assert_allclose(
        problem.C_STAB_VOIGT,
        problem.C_DEV_VOIGT+problem.shear_modulus*np.outer(m, m))
    assert not np.allclose(problem.C_STAB_VOIGT, problem.C_MAT_VOIGT)


def test_cantilever_small_deformation_solve():
    problem = cantilever.build_problem(ns.NSRKPMstab, 0, 0.4999, 0.0)
    problem.setup_problem()
    problem.solve()
    assert np.isfinite(problem.disp_eval).all()
    # This cantilever prescribes the exact field on every edge, so its free
    # force RHS is zero and the legacy relative residual is normalized by 1.
    assert problem.residual_norm < 1e-2
    assert np.isfinite(problem.eval_L2_error_disp())
