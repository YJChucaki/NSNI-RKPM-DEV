"""Verification helpers for historical two-dimensional approximations."""

from __future__ import annotations

import numpy as np


def _set_linear_elastic_response(problem, gradient, hessian) -> None:
    """Store plane-strain manufactured stress and body force from derivatives."""
    strain = 0.5*(gradient+gradient.transpose(0, 2, 1))
    shear = problem.shear_modulus
    lame_first = problem.bulk_modulus-2.0*shear/3.0
    trace = np.trace(strain, axis1=1, axis2=2)
    problem.stress_ex = (
        2.0*shear*strain+lame_first*trace[:, None, None]*np.eye(problem.nDim))
    laplacian = hessian[:, :, 0, 0]+hessian[:, :, 1, 1]
    gradient_divergence = np.empty_like(laplacian)
    gradient_divergence[:, 0] = hessian[:, 0, 0, 0]+hessian[:, 1, 0, 1]
    gradient_divergence[:, 1] = hessian[:, 0, 1, 0]+hessian[:, 1, 1, 1]
    problem.body_force = -(shear*laplacian+(lame_first+shear)*gradient_divergence)


def _complete_polynomial(problem, exponents, coefficients):
    x, y = problem.ref_pos[:, 0], problem.ref_pos[:, 1]

    def derivative(x_order, y_order):
        values = np.zeros((problem.num_nodes, exponents.shape[0]))
        for term, (x_power, y_power) in enumerate(exponents):
            if x_power < x_order or y_power < y_order:
                continue
            factor = 1
            for offset in range(x_order):
                factor *= x_power-offset
            for offset in range(y_order):
                factor *= y_power-offset
            values[:, term] = factor*x**(x_power-x_order)*y**(y_power-y_order)
        return values @ coefficients.T

    problem.disp_ex = derivative(0, 0)
    gradient = np.empty((problem.num_nodes, problem.nDim, problem.nDim))
    gradient[:, :, 0], gradient[:, :, 1] = derivative(1, 0), derivative(0, 1)
    hessian = np.empty((problem.num_nodes, problem.nDim, problem.nDim, problem.nDim))
    hessian[:, :, 0, 0] = derivative(2, 0)
    hessian[:, :, 0, 1] = derivative(1, 1)
    hessian[:, :, 1, 0] = hessian[:, :, 0, 1]
    hessian[:, :, 1, 1] = derivative(0, 2)
    problem.disp_gradient_ex = gradient
    _set_linear_elastic_response(problem, gradient, hessian)


def _set_legacy_response(problem, deformation_gradient, deformation_gradient_gradient):
    """Preserve the original legacy stress-divergence convention exactly."""
    identity = np.eye(problem.nDim)
    strain = 0.5*(deformation_gradient+deformation_gradient.transpose(0, 2, 1))-identity
    volumetric = np.einsum(
        "i,jk->ijk", strain.trace(axis1=1, axis2=2)/3.0, identity)
    problem.stress_ex = (
        3.0*problem.bulk_modulus*volumetric
        + 2.0*problem.shear_modulus*(strain-volumetric))
    strain_divergence = 0.5*(
        np.einsum("pijj->pi", deformation_gradient_gradient)
        + np.einsum("pjij->pi", deformation_gradient_gradient))
    volumetric_divergence = np.einsum(
        "pijk,ij->pk", deformation_gradient_gradient, identity)/3.0
    problem.body_force = -(
        3.0*problem.bulk_modulus*volumetric_divergence
        + 2.0*problem.shear_modulus*(strain_divergence-volumetric_divergence))


def _sinusoidal(problem, constant):
    x, y, pi = problem.ref_pos[:, 0], problem.ref_pos[:, 1], np.pi
    sine_x, cosine_x = np.sin(pi*x/2), np.cos(pi*x/2)
    sine_y, cosine_y = np.sin(pi*y/2), np.cos(pi*y/2)
    problem.disp_ex = constant*np.column_stack((sine_x*cosine_y, cosine_x*sine_y))
    deformation_gradient = np.empty((problem.num_nodes, 2, 2))
    deformation_gradient[:, 0, 0] = 1+constant*pi/2*cosine_x*cosine_y
    deformation_gradient[:, 0, 1] = -constant*pi/2*sine_x*sine_y
    deformation_gradient[:, 1, 0] = deformation_gradient[:, 0, 1]
    deformation_gradient[:, 1, 1] = deformation_gradient[:, 0, 0]
    problem.disp_gradient_ex = deformation_gradient-np.eye(problem.nDim)
    gradient = -constant*pi**2/4
    dgg = np.empty((problem.num_nodes, 2, 2, 2))
    dgg[:, 0, 0, 0] = gradient*sine_x*cosine_y
    dgg[:, 0, 0, 1] = gradient*cosine_x*sine_y
    dgg[:, 0, 1, 0] = dgg[:, 0, 0, 1]
    dgg[:, 0, 1, 1] = dgg[:, 0, 0, 0]
    dgg[:, 1, 0, 0] = dgg[:, 0, 0, 1]
    dgg[:, 1, 0, 1] = dgg[:, 0, 0, 0]
    dgg[:, 1, 1, 0] = dgg[:, 0, 0, 0]
    dgg[:, 1, 1, 1] = dgg[:, 0, 0, 1]
    _set_legacy_response(problem, deformation_gradient, dgg)


def _exponential(problem, coefficients):
    x, y = problem.ref_pos[:, 0], problem.ref_pos[:, 1]
    exponential = np.exp(x+y)
    c1, c2 = coefficients
    problem.disp_ex = np.column_stack((c1*exponential, c2*exponential))
    deformation_gradient = np.empty((problem.num_nodes, 2, 2))
    deformation_gradient[:, 0, :] = c1*exponential[:, None]
    deformation_gradient[:, 1, :] = c2*exponential[:, None]
    deformation_gradient += np.eye(problem.nDim)
    dgg = np.empty((problem.num_nodes, 2, 2, 2))
    dgg[:, 0, :, :] = c1*exponential[:, None, None]
    dgg[:, 1, :, :] = c2*exponential[:, None, None]
    _set_legacy_response(problem, deformation_gradient, dgg)


def _quadratic(problem, coefficients):
    linear, quadratic = coefficients
    x = problem.ref_pos
    problem.disp_ex = np.einsum("ij,pj->pi", linear, x)+np.einsum("ijk,pj,pk->pi", quadratic, x, x)
    deformation_gradient = np.einsum("ij,p->pij", np.eye(problem.nDim)+linear, np.ones(problem.num_nodes))
    deformation_gradient += np.einsum("ijl,pj->pil", quadratic, x)+np.einsum("ilk,pk->pil", quadratic, x)
    dgg = np.einsum("iml,p->pilm", quadratic, np.ones(problem.num_nodes))
    dgg += np.einsum("ilm,p->pilm", quadratic, np.ones(problem.num_nodes))
    _set_legacy_response(problem, deformation_gradient, dgg)


def _sin_exp(problem, coefficients):
    a, b, c, d = coefficients
    x, y, pi = problem.ref_pos[:, 0], problem.ref_pos[:, 1], np.pi
    sx, cx, sy, cy, exponential = np.sin(pi*x/2), np.cos(pi*x/2), np.sin(pi*y/2), np.cos(pi*y/2), np.exp(x+y)
    problem.disp_ex = np.column_stack((a*sx*cy+b*exponential, c*cx*sy+d*exponential))
    deformation_gradient = np.empty((problem.num_nodes, 2, 2))
    deformation_gradient[:, 0, 0] = 1+a*pi/2*cx*cy+b*exponential
    deformation_gradient[:, 0, 1] = -(a+c)*pi/4*sx*sy+b*exponential
    deformation_gradient[:, 1, 0] = -(a+c)*pi/4*sx*sy+d*exponential
    deformation_gradient[:, 1, 1] = 1+c*pi/2*cx*cy+d*exponential
    dgg = np.empty((problem.num_nodes, 2, 2, 2))
    dgg[:, 0, 0, 0] = -a*pi**2/4*sx*cy+b*exponential
    dgg[:, 0, 0, 1] = -a*pi**2/4*cx*sy+b*exponential
    dgg[:, 0, 1, 0] = -(a+c)*pi**2/8*cx*sy+b*exponential
    dgg[:, 0, 1, 1] = -(a+c)*pi**2/8*sx*cy+b*exponential
    dgg[:, 1, 0, 0] = -(a+c)*pi**2/8*cx*sy+d*exponential
    dgg[:, 1, 0, 1] = -(a+c)*pi**2/8*sx*cy+d*exponential
    dgg[:, 1, 1, 0] = -c*pi**2/4*sx*cy+d*exponential
    dgg[:, 1, 1, 1] = -c*pi**2/4*cx*sy+d*exponential
    _set_legacy_response(problem, deformation_gradient, dgg)


def apply_manufactured_solution(problem) -> None:
    """Populate exact fields for the actively supported legacy verification cases."""
    name, coefficients = problem.exact_problem_info
    if name in {"complete-quadratic", "complete-cubic"}:
        exponents = np.array(
            [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]
            + ([] if name == "complete-quadratic" else [[3, 0], [2, 1], [1, 2], [0, 3]]), dtype=int)
        coefficients = np.asarray(coefficients, dtype=float)
        expected = (problem.nDim, exponents.shape[0])
        if coefficients.shape != expected:
            raise ValueError("%s coefficients must have shape %s" % (name, expected))
        _complete_polynomial(problem, exponents, coefficients)
        return
    if name == "linear":
        gradient = np.broadcast_to(np.asarray(coefficients, dtype=float),
                                   (problem.num_nodes, problem.nDim, problem.nDim)).copy()
        problem.disp_ex = np.einsum("ij,pj->pi", coefficients, problem.ref_pos)
        problem.disp_gradient_ex = gradient
        _set_linear_elastic_response(problem, gradient,
                                     np.zeros((problem.num_nodes, problem.nDim, problem.nDim, problem.nDim)))
        return
    if name == "sinusoidal":
        _sinusoidal(problem, float(np.asarray(coefficients).reshape(-1)[0]))
        return
    if name == "exponential":
        _exponential(problem, np.asarray(coefficients, dtype=float))
        return
    if name == "quadratic":
        _quadratic(problem, coefficients)
        return
    if name == "sin-exp":
        _sin_exp(problem, np.asarray(coefficients, dtype=float))
        return
    if name == "driven-cavity":
        tolerance = 1.0e-10*(problem.dx+problem.dy)
        problem.disp_ex = np.zeros((problem.num_nodes, problem.nDim))
        problem.disp_ex[problem.ref_pos[:, 1] >= problem.LyP-tolerance, 0] = float(coefficients[0])
        problem.stress_ex = np.zeros((problem.num_nodes, problem.nDim, problem.nDim))
        problem.body_force = np.zeros((problem.num_nodes, problem.nDim))
        return
    if name == "cantilever":
        force, young, poisson, length, half_height = (
            coefficients[0], problem.young_modulus, problem.poisson_ratio, problem.LxP, problem.LyP)
        inertia = 2.0*half_height**3/3.0
        young_plane_strain = young/(1.0-poisson**2)
        poisson_plane_strain = poisson/(1.0-poisson)
        x, y = problem.ref_pos[:, 0], problem.ref_pos[:, 1]
        ux = -(force*y/(6.0*young_plane_strain*inertia))*((6.0*length-3.0*x)*x+(2.0+poisson_plane_strain)*(y**2-half_height**2))
        uy = (force/(6.0*young_plane_strain*inertia))*(3.0*poisson_plane_strain*y**2*(length-x)+(4.0+5.0*poisson_plane_strain)*half_height**2*x+(3.0*length-x)*x**2)
        problem.disp_ex = np.column_stack((ux, uy))
        problem.stress_ex = np.zeros((problem.num_nodes, problem.nDim, problem.nDim))
        problem.stress_ex[:, 0, 0] = -(force/inertia)*(length-x)*y
        shear = (force/(2.0*inertia))*(half_height**2-y**2)
        problem.stress_ex[:, 0, 1] = shear
        problem.stress_ex[:, 1, 0] = shear
        problem.body_force = np.zeros((problem.num_nodes, problem.nDim))
        return
    raise ValueError("unsupported legacy manufactured solution: %s" % name)


def l2_displacement_error(problem):
    error = problem.disp_ex-problem.disp
    value = np.sqrt(np.sum(error.transpose(1, 0)*error.transpose(1, 0)*problem.vol))
    problem.L2_err_disp = value
    problem.write("L2-error in disp = %e\n" % value)
    return value


def rms_displacement_error(problem):
    error = problem.disp_ex[~problem.essential_bc_flag]-problem.disp[~problem.essential_bc_flag]
    value = np.sqrt(np.sum(error*error)/error.size)
    problem.RMS_err_disp = value
    problem.write("RMS-error in disp = %e\n" % value)
    return value


def l2_stress_error(problem):
    error = problem.stress_ex-problem.stress
    value = np.sqrt(np.sum(error.transpose(1, 2, 0)*error.transpose(1, 2, 0)*problem.vol))
    problem.L2_err_stress = value
    problem.write("L2-error in stress = %e\n" % value)
    return value


def rms_stress_error(problem):
    error = problem.stress_ex-problem.stress
    value = np.sqrt(np.sum(error*error)/error.size)
    problem.RMS_err_stress = value
    problem.write("RMS-error in stress = %e\n" % value)
    return value
