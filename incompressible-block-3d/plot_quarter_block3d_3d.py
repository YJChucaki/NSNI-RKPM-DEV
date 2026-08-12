"""3-D perspective views of the nonuniform quarter 3-D block results.

Reads the nonuniform result folders under
``results3d/incompressible-block-nonuniform`` and writes:

* ``quarter_block3d_3d_mesh_levels.png``: 3-D wireframe of the perturbed grid
  at refinement levels 1-3;
* ``quarter_block3d_3d_uz_slices_level3.png``: u_z and |u| on the three
  mid-planes x=0.5, y=0.5, z=0.5 shown as colored 3-D surfaces for the three
  methods;
* ``quarter_block3d_3d_pressure_slices_level3.png``: hydrostatic pressure on
  the same three mid-planes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np


ROOT = Path(__file__).resolve().parent
NONUNIFORM_ROOT = ROOT/"results3d"/"incompressible-block-nonuniform"
IMAGE_DIR = ROOT/"png"
METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV")
STYLES = {"NIRKPM": "black", "NSRKPM": "tab:blue",
          "NSRKPMDEV": "tab:red"}


def case_folder(method: str, level: int) -> Path:
    return NONUNIFORM_ROOT/(
        f"{method}3D-incompressible-block-level_{level}-nu0.4999-nonuniform")


def load_case(method: str, level: int):
    folder = case_folder(method, level)
    nodes = np.loadtxt(folder/"nodes.txt")
    disp = np.loadtxt(folder/"disp.txt")
    pressure = np.loadtxt(folder/"pressure.txt")
    return nodes, disp, pressure


def grid_indices(nodes: np.ndarray):
    """Structured (i, j, k) indices from the meshgrid node ordering.

    The node array keeps the original Cartesian ordering (x slowest, y,
    then z fastest) even after the interior nodes are perturbed, so the
    topology is recovered from the array order rather than coordinates.
    """
    n = int(round(nodes.shape[0] ** (1.0/3.0)))
    if n**3 != nodes.shape[0]:
        raise ValueError("nodes do not form a cubic structured grid")
    arange = np.arange(nodes.shape[0])
    indices = np.column_stack([
        arange // (n*n),
        (arange // n) % n,
        arange % n,
    ])
    return indices, (n, n, n)


def wireframe_segments(nodes: np.ndarray):
    indices, (nx, ny, nz) = grid_indices(nodes)
    segments = []
    i, j, k = indices[:, 0], indices[:, 1], indices[:, 2]
    arange = np.arange(nodes.shape[0])
    steps = (nx*ny, ny, 1)
    for axis in range(3):
        mask = indices[:, axis] < (nx, ny, nz)[axis]-1
        first = arange[mask]
        second = first+steps[axis]
        segments.extend(zip(nodes[first], nodes[second]))
    return segments


def plot_mesh(levels: tuple[int, ...]) -> Path:
    figure = plt.figure(figsize=(16.5, 5.2), constrained_layout=True)
    for panel, level in enumerate(levels):
        nodes, _, _ = load_case("NIRKPM", level)
        axis = figure.add_subplot(1, len(levels), panel+1, projection="3d")
        segments = wireframe_segments(nodes)
        axis.add_collection3d(Line3DCollection(
            segments, colors="#b0b8c0", linewidths=0.35, alpha=0.65))
        axis.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2],
                     s=1.2, color="black", depthshade=False)
        axis.set_box_aspect((1.0, 1.0, 1.0))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_zlim(0, 1)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.set_title(f"level {level}: h={0.5/2.0**level:g}, "
                       f"{nodes.shape[0]} nodes", fontsize=11)
        axis.view_init(elev=22, azim=-55)
    figure.suptitle("Quarter 3-D block (nonuniform mesh): 3-D grid",
                    fontsize=14)
    output = IMAGE_DIR/"quarter_block3d_3d_mesh_levels.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def slice_surface(nodes, values, axis, target, tolerance):
    mask = np.abs(nodes[:, axis]-target) <= tolerance
    coords = [nodes[mask, 0], nodes[mask, 1], nodes[mask, 2]]
    return axis, coords, values[mask]


def plot_slices(level: int, field: str) -> Path:
    tolerance = 0.5*(0.5/2.0**level)
    figure = plt.figure(figsize=(16.5, 5.2), constrained_layout=True)
    all_values = []
    panels = {}
    for method in METHODS:
        nodes, disp, pressure = load_case(method, level)
        values = (disp[:, 2] if field == "uz"
                  else np.linalg.norm(disp, axis=1) if field == "mag"
                  else pressure)
        slices = [slice_surface(nodes, values, ax, 0.5, tolerance)
                  for ax in range(3)]
        panels[method] = slices
        all_values.extend([s[2] for s in slices])
    vmin = min(float(v.min()) for v in all_values)
    vmax = max(float(v.max()) for v in all_values)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.tri import Triangulation
    for panel, method in enumerate(METHODS):
        axis = figure.add_subplot(1, len(METHODS), panel+1, projection="3d")
        for plane, coords, values in panels[method]:
            u = coords[(plane+1) % 3]
            v = coords[(plane+2) % 3]
            triangle = Triangulation(u, v)
            field_tri = values[triangle.triangles].mean(axis=1)
            vertices = np.empty((triangle.triangles.shape[0], 3, 3))
            for direction in range(3):
                if direction == plane:
                    vertices[:, :, direction] = 0.5
                else:
                    coordinate = u if direction == (plane+1) % 3 else v
                    vertices[:, :, direction] = coordinate[
                        triangle.triangles]
            poly = Poly3DCollection(
                vertices, cmap="viridis", linewidth=0.05,
                edgecolor="none")
            poly.set_array(field_tri)
            poly.set_clim(vmin, vmax)
            axis.add_collection3d(poly)
        axis.set_box_aspect((1.0, 1.0, 1.0))
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_zlim(0, 1)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.set_title(method, fontsize=12, color=STYLES[method])
        axis.view_init(elev=22, azim=-55)
    scalar_map = matplotlib.cm.ScalarMappable(cmap="viridis")
    scalar_map.set_array(np.array([vmin, vmax]))
    figure.colorbar(scalar_map, ax=figure.axes, fraction=0.02, pad=0.01,
                    label=field)
    figure.suptitle(
        f"Quarter 3-D block (nonuniform), level {level}: "
        f"{field} on mid-planes x=y=z=0.5", fontsize=14)
    output = IMAGE_DIR/f"quarter_block3d_3d_{field}_slices_level{level}.png"
    figure.savefig(output, dpi=220)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, default=3,
                        help="Finest level for the 3-D slice views "
                             "(default: 3).")
    arguments = parser.parse_args()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    print("Wrote", plot_mesh((1, 2, 3)))
    for field in ("uz", "mag", "pressure"):
        print("Wrote", plot_slices(arguments.level, field))


if __name__ == "__main__":
    main()
