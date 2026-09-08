"""Shared plotting implementation for historical 2-D benchmarks.

This module is intentionally outside ``src``: plotting is an example-level
concern, while the reusable package exposes only field and statistics APIs.
The legacy wrapper in ``src/postprocessing/legacy_2d.py`` forwards here until
old benchmark scripts are updated to call their own plotters directly.
"""

from __future__ import annotations

import numpy as np


def _pyplot():
    import matplotlib.pyplot as plt
    return plt


def plot_grid(nodes, essential_bc_flag, nodes_bc, *, figsize=(9, 9), markersize=3):
    """Plot free, essential-boundary and auxiliary boundary nodes."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=figsize)
    nodes = np.asarray(nodes, dtype=float)
    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError("nodes must have shape (number_of_nodes, 2)")

    flags = np.asarray(essential_bc_flag, dtype=bool)
    if flags.ndim == 2:
        if flags.shape != nodes.shape:
            raise ValueError("essential_bc_flag must match nodes shape")
        node_flags = np.any(flags, axis=1)
    elif flags.ndim == 1 and flags.shape[0] == nodes.shape[0]:
        node_flags = flags
    else:
        raise ValueError("essential_bc_flag must be per-node or per-DOF")

    ax.plot(nodes[~node_flags, 0], nodes[~node_flags, 1],
            "ok", markersize=markersize)
    ax.plot(nodes[node_flags, 0], nodes[node_flags, 1],
            "ob", markersize=markersize)

    boundary_nodes = np.asarray(nodes_bc, dtype=float)
    if boundary_nodes.size:
        boundary_nodes = boundary_nodes.reshape(-1, 2)
        ax.plot(boundary_nodes[:, 0], boundary_nodes[:, 1],
                "or", markersize=markersize)
    ax.set_aspect("equal", "box")
    ax.tick_params(labelsize=16)
    ax.set_xlabel("x", fontsize=20)
    ax.set_ylabel("y", fontsize=20)
    return fig


def plot_displacement(nodes, displacement, *, figsize_base=(7, 7), cmap="jet"):
    """Plot every displacement component on the particle cloud."""
    plt = _pyplot()
    values = np.asarray(displacement)
    fig, axes = plt.subplots(
        figsize=(figsize_base[0]*values.shape[1], figsize_base[1]),
        ncols=values.shape[1], squeeze=False)
    for index, axis in enumerate(axes[0]):
        data = values[:, index]
        levels = np.linspace(min(0.0, data.min()), max(0.0, data.max()), 50)
        contour = axis.tricontourf(nodes[:, 0], nodes[:, 1], data,
                                    levels=levels, cmap=cmap)
        axis.set_title("displacement "+str(index+1))
        axis.set_aspect("equal", "box")
        fig.colorbar(contour, ax=axis)
    return fig


def plot_stress(nodes, stress, *, figsize_base=(7, 7), cmap="jet"):
    """Plot all in-plane stress components on the particle cloud."""
    plt = _pyplot()
    values = np.asarray(stress)
    dimension = values.shape[1]
    fig, axes = plt.subplots(
        figsize=(figsize_base[0]*dimension, figsize_base[1]*dimension),
        nrows=dimension, ncols=dimension, squeeze=False)
    for first, row in enumerate(axes):
        for second, axis in enumerate(row):
            data = values[:, first, second]
            levels = np.linspace(min(0.0, data.min()), max(0.0, data.max()), 50)
            contour = axis.tricontourf(nodes[:, 0], nodes[:, 1], data,
                                        levels=levels, cmap=cmap)
            axis.set_title(r"$\sigma_{%d %d}$" % (first, second))
            axis.set_aspect("equal", "box")
            fig.colorbar(contour, ax=axis)
    return fig


def plot_disp_from_data(base_name, nn=None, k=None, figname=None, scale=1,
                        figsize=(9, 9), markersize=3):
    """Render historical PD displacement files into PNG figures.

    ``nn``, ``k``, ``figname`` and ``scale`` are retained for compatibility
    with the original PD helper; the legacy file format determines the data.
    """
    del nn, k, figname, scale, markersize
    from pathlib import Path

    folder = Path(base_name)
    displacement = np.loadtxt(folder / "disp.txt")
    nodes = np.loadtxt(folder / "nodes.txt")
    for component in range(displacement.shape[1]):
        plt = _pyplot()
        fig, axis = plt.subplots(figsize=figsize)
        values = displacement[:, component]
        levels = np.linspace(min(0.0, values.min()), max(0.0, values.max()), 10)
        contour = axis.tricontourf(nodes[:, 0], nodes[:, 1], values,
                                   levels=levels, cmap="jet")
        axis.set_title(("$u_x$", "$u_y$")[component], fontsize=30)
        axis.set_aspect("equal", "box")
        axis.set_axis_off()
        fig.colorbar(contour, ax=axis)
        fig.savefig(folder / f"plotu_{component + 1}.png", dpi=200,
                    bbox_inches="tight")
        plt.close(fig)


__all__ = ["plot_grid", "plot_displacement", "plot_stress", "plot_disp_from_data"]
