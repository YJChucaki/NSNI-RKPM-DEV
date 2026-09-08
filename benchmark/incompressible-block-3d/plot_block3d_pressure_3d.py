"""3-D perspective field plots on the (deformed) quarter or full block.

The quarter model occupies ``[0, 1]^3`` and the full model
``[-1, 1]^2 x [0, 1]``.  This script renders the block with a scalar field
(pressure, displacement component or magnitude) colored on its surfaces, using
the solved displacement field to deform the geometry (``--undeformed`` keeps
the original shape) and a 3-D camera.

Usage::

    python plot_block3d_pressure_3d.py --case quarter --field pressure \
        --elev 25 --azim -60
    python plot_block3d_pressure_3d.py --case full --field uz \
        --methods NSRKPMDEV --levels 3 \
        --out png/custom_view.png --elev 15 --azim 120
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "png"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV", "NSRKPMstab")
LEVELS = (0, 1, 2, 3)
CMAP = "RdBu_r"
FIELD_CMAPS = {
    "pressure": "RdBu_r",
    "ux": "viridis",
    "uy": "viridis",
    "uz": "viridis",
    "mag": "viridis",
}
FIELD_LABELS = {
    "pressure": "pressure",
    "ux": r"$u_x$",
    "uy": r"$u_y$",
    "uz": r"$u_z$",
    "mag": r"$|u|$",
}

STYLES = {
    "NIRKPM": "black",
    "NSRKPM": "tab:blue",
    "NSRKPMDEV": "tab:red",
    "NSRKPMstab": "#7c3aed",
}


def load_case(method, level, field="pressure", case="quarter",
              mesh_type="uniform", nsrkpmstab_alpha=1.0):
    """Load nodes and one scalar field for a (method, level) case."""
    if method == "NSRKPMstab" and nsrkpmstab_alpha != 1.0:
        if case != "quarter" or mesh_type != "uniform":
            raise ValueError("custom NSRKPMstab alpha currently supports "
                             "the uniform quarter-block case only")
        from nsrkpmstab3d_incompressible_block import (
            NSRKPMstabIncompressibleBlock3D)
        solver = NSRKPMstabIncompressibleBlock3D(
            refinement=level,
            volumetric_stabilization_alpha=nsrkpmstab_alpha)
        solver.setup_problem()
        solver.solve()
        nodes = solver.nodes
        disp = solver.displacement
        if field == "pressure":
            values = solver.pressure
        elif field in ("ux", "uy", "uz"):
            values = disp[:, {"ux": 0, "uy": 1, "uz": 2}[field]]
        elif field == "mag":
            values = np.linalg.norm(disp, axis=1)
        else:
            raise ValueError(field)
        return nodes, disp, values
    if case == "quarter":
        result_root = ROOT / "results3d" / "incompressible-block"
        name = f"{method}3D-incompressible-block-level_{level}-nu0.4999"
    else:
        result_root = ROOT / "results3d" / "full-block"
        name = f"{method}3D-full-block-level_{level}-nu0.4999"
    if mesh_type == "nonuniform":
        result_root = ROOT / "results3d" / "incompressible-block-nonuniform"
        name = f"{method}3D-incompressible-block-level_{level}-nu0.4999-nonuniform"
    case_dir = result_root / name
    nodes = np.loadtxt(case_dir / "nodes.txt")
    disp = np.loadtxt(case_dir / "disp.txt")
    if field == "pressure":
        values = np.loadtxt(case_dir / "pressure.txt")
    elif field in ("ux", "uy", "uz"):
        values = disp[:, {"ux": 0, "uy": 1, "uz": 2}[field]]
    elif field == "mag":
        values = np.linalg.norm(disp, axis=1)
    else:
        raise ValueError(field)
    return nodes, disp, values


def build_grid(nodes, disp, pressure, level, deform, case="quarter"):
    """Structured-grid coordinates (optionally displaced) and scalar field."""
    cells = 2 ** (level + 1)
    if case == "quarter":
        shape = (cells+1, cells+1, cells+1)
    else:
        shape = (2*cells+1, 2*cells+1, cells+1)
    if nodes.shape[0] != np.prod(shape):
        raise ValueError(f"expected {np.prod(shape)} nodes, got {nodes.shape[0]}")
    grid = nodes.reshape(shape + (3,))          # x slowest, then y, then z
    field = pressure.reshape(shape)
    if deform:
        grid = grid + disp.reshape(shape + (3,))
    return grid, field


def face_arrays(grid, field, face):
    """Return (X, Y, Z, V) 2-D grids for one of the six quarter-block faces.

    Coordinates and values are transposed together so that the value grid has
    the same (row, col) indexing as the surface coordinates.
    """
    if face == "top":
        coords, values = grid[:, :, -1], field[:, :, -1]
    elif face == "bottom":
        coords, values = grid[:, :, 0], field[:, :, 0]
    elif face == "front":
        coords, values = grid[:, 0, :], field[:, 0, :]
    elif face == "back":
        coords, values = grid[:, -1, :], field[:, -1, :]
    elif face == "left":
        coords, values = grid[0, :, :], field[0, :, :]
    elif face == "right":
        coords, values = grid[-1, :, :], field[-1, :, :]
    else:
        raise ValueError(face)
    return coords[..., 0].T, coords[..., 1].T, coords[..., 2].T, values.T


def plot_block(axis, grid, field, norm, cmap, stride=1):
    """Render the six surfaces of the quarter block colored by pressure."""
    for face in ("top", "bottom", "front", "back", "left", "right"):
        xx, yy, zz, values = face_arrays(grid, field, face)
        colors = cmap(norm(values))
        axis.plot_surface(
            xx, yy, zz, facecolors=colors,
            rstride=stride, cstride=stride,
            linewidth=0.1, edgecolor="#333333", antialiased=True, shade=False)


def loaded_area_outline(axis, grid, level, case="quarter"):
    """Trace the loaded region on the deformed top face."""
    cells = 2 ** (level + 1)
    if case == "quarter":
        half = cells // 2
        x_indices = np.arange(half + 1)
        y_indices = x_indices
        polygon = np.concatenate([
            np.stack([np.full_like(y_indices, half), y_indices], axis=1),
            np.stack([x_indices[::-1], np.full_like(x_indices, half)], axis=1),
            np.stack([np.zeros_like(y_indices), y_indices[::-1]], axis=1),
            np.stack([x_indices, np.zeros_like(x_indices)], axis=1),
        ])
    else:
        lo, hi = cells // 2, 3*cells // 2
        indices = np.arange(lo, hi + 1)
        polygon = np.concatenate([
            np.stack([np.full_like(indices, hi), indices], axis=1),
            np.stack([indices[::-1], np.full_like(indices, hi)], axis=1),
            np.stack([np.full_like(indices, lo), indices[::-1]], axis=1),
            np.stack([indices, np.full_like(indices, lo)], axis=1),
        ])
    px = grid[polygon[:, 0], polygon[:, 1], -1, 0]
    py = grid[polygon[:, 0], polygon[:, 1], -1, 1]
    pz = grid[polygon[:, 0], polygon[:, 1], -1, 2]
    axis.plot(px, py, pz, color="#222222", linestyle="--",
              linewidth=1.2, label="loaded area")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--levels", nargs="+", type=int, choices=LEVELS, default=[3])
    parser.add_argument("--elev", type=float, default=25.0, help="camera elevation (deg)")
    parser.add_argument("--azim", type=float, default=-60.0, help="camera azimuth (deg)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output PNG (default: auto-generated name)")
    parser.add_argument("--symmetric", action="store_true",
                        help="center the pressure color scale at zero")
    parser.add_argument("--field", choices=tuple(FIELD_CMAPS), default="pressure",
                        help="scalar field to plot")
    parser.add_argument("--undeformed", action="store_true",
                        help="plot the original geometry instead of the deformed one")
    parser.add_argument("--case", choices=("quarter", "full"), default="quarter",
                        help="quarter-symmetry or full block results")
    parser.add_argument("--mesh-type", choices=("uniform", "nonuniform"),
                        default="uniform",
                        help="uniform or nonuniform result folders "
                             "(default: uniform).")
    parser.add_argument("--nsrkpmstab-alpha", type=float, default=1.0,
                        help="volumetric Taylor coefficient used when "
                             "plotting NSRKPMstab (default: 1)")
    args = parser.parse_args()

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    methods = tuple(args.methods)
    levels = tuple(args.levels)
    if args.out is None:
        tag = "_".join(methods)
        if len(levels) == 1:
            tag += f"_level{levels[0]}"
        geometry = "undeformed" if args.undeformed else "deformed"
        prefix = "block3d" if args.case == "quarter" else "fullblock3d"
        args.out = IMAGE_DIR / (
            f"{prefix}_{args.field}_3d_{geometry}_"
            f"{args.mesh_type}_{tag}.png")

    panels = []
    for col, method in enumerate(methods):
        level = levels[0] if len(levels) == 1 else levels[col % len(levels)]
        nodes, disp, values = load_case(
            method, level, args.field, args.case, args.mesh_type,
            args.nsrkpmstab_alpha)
        grid, field = build_grid(nodes, disp, values, level,
                                 deform=not args.undeformed, case=args.case)
        panels.append((method, level, grid, field))

    if args.symmetric:
        limit = max(float(np.max(np.abs(field)))
                    for _, _, _, field in panels)
        vmin, vmax = -limit, limit
    else:
        vmin = min(float(field.min()) for _, _, _, field in panels)
        vmax = max(float(field.max()) for _, _, _, field in panels)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(FIELD_CMAPS[args.field])

    figure = plt.figure(figsize=(6.0 * len(methods), 5.6))
    for col, (method, level, grid, field) in enumerate(panels):
        # Pressure oscillation amplitudes can differ by orders of magnitude
        # between formulations. Use each pressure panel's own color range so
        # its spatial pattern remains visible; displacement fields retain the
        # shared range computed above for direct magnitude comparison.
        if args.field == "pressure":
            if args.symmetric:
                panel_limit = float(np.max(np.abs(field)))
                panel_norm = Normalize(vmin=-panel_limit, vmax=panel_limit)
            else:
                panel_norm = Normalize(
                    vmin=float(field.min()), vmax=float(field.max()))
        else:
            panel_norm = norm

        axis = figure.add_subplot(1, len(methods), col + 1, projection="3d")
        plot_block(axis, grid, field, panel_norm, cmap)
        loaded_area_outline(axis, grid, level, args.case)
        point_a = grid[(grid.shape[0] - 1) // 2,
                       (grid.shape[1] - 1) // 2, -1]
        axis.plot([point_a[0]], [point_a[1]], [point_a[2]],
                  marker="o", markersize=5, color=STYLES[method],
                  label="point A")
        axis.view_init(elev=args.elev, azim=args.azim)
        aspect = (1.0, 1.0, 1.0) if args.case == "quarter" else (2.0, 2.0, 1.0)
        axis.set_box_aspect(aspect)
        for axis_name, values in zip("xyz", (grid[..., 0], grid[..., 1], grid[..., 2])):
            lo, hi = float(values.min()), float(values.max())
            pad = 0.05 * max(hi - lo, 1.0e-12)
            getattr(axis, f"set_{axis_name}lim")(lo - pad, hi + pad)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        method_title = method
        if method == "NSRKPMstab" and args.nsrkpmstab_alpha != 1.0:
            method_title += rf" ($\alpha={args.nsrkpmstab_alpha:g}$)"
        axis.set_title(f"{method_title}  level {level}",
                       color=STYLES[method], fontsize=12)
        axis.legend(frameon=False, fontsize=8, loc="upper left")

        mappable = plt.cm.ScalarMappable(norm=panel_norm, cmap=cmap)
        mappable.set_array(field)
        colorbar = figure.colorbar(mappable, ax=axis, fraction=0.046, pad=0.06)
        colorbar.set_label(FIELD_LABELS[args.field], fontsize=10)
        colorbar.ax.tick_params(labelsize=8)

    geometry = "deformed" if not args.undeformed else "undeformed"
    model = "quarter" if args.case == "quarter" else "full"
    figure.suptitle(
        f"3-D incompressible block ({model}), {FIELD_LABELS[args.field]} "
        f"on {geometry} surfaces "
        f"(elev={args.elev:g}, azim={args.azim:g})",
        fontsize=14)
    figure.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
