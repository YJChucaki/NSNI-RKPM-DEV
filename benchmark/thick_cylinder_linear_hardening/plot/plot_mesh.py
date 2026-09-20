"""Plot the geometry outline and nodes of the finest cylinder mesh."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

CASE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = CASE_ROOT.parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from preprocessing.readers import read_msh

MESH_FILE = CASE_ROOT / "mesh" / "cylinder_fine.msh"
OUTPUT_FILE = CASE_ROOT / "png" / "results0918" / "cylinder_fine_mesh.png"


def plot_mesh() -> Path:
    """Save the finest mesh nodes and its physical boundary outline."""
    mesh = read_msh(MESH_FILE, dimension=2)

    fig, ax = plt.subplots(figsize=(6, 6))
    for block in mesh.cells:
        if block.cell_type != "line":
            continue
        segments = mesh.points[block.connectivity]
        for segment in segments:
            ax.plot(segment[:, 0], segment[:, 1], color="black", linewidth=1.2)

    ax.scatter(
        mesh.points[:, 0],
        mesh.points[:, 1],
        s=7,
        color="black",
        edgecolors="none",
        zorder=3,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.03)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved: {OUTPUT_FILE}")
    return OUTPUT_FILE


if __name__ == "__main__":
    plot_mesh()
