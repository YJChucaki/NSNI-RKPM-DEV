"""Plot normalized point-A compression for the four 3-D RKPM methods."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("NIRKPM", "NSRKPM", "NSRKPMDEV", "NSRKPMstab")
STYLES = {
    "NIRKPM": {"color": "black", "marker": "o"},
    "NSRKPM": {"color": "blue", "marker": "o"},
    "NSRKPMDEV": {"color": "red", "marker": "o"},
    "NSRKPMstab": {"color": "#7c3aed", "marker": "D"},
}
LABELS = {
    "NIRKPM": "NIRKPM (no stabilization)",
    "NSRKPM": "NSRKPM (full stabilization)",
    "NSRKPMDEV": "NSRKPMDEV (deviatoric-only)",
    "NSRKPMstab": r"NSRKPMstab ($C^{dev}+\mu mm^T$)",
}


def main():
    root = Path(__file__).resolve().parent/"results3d"/"incompressible-block"
    source = root/"compression_convergence.csv"
    data = np.genfromtxt(source, delimiter=",", names=True, dtype=None,
                         encoding="utf-8-sig")

    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for method in METHODS:
        selected = data[data["method"] == method]
        order = np.argsort(selected["cells_per_direction"])
        selected = selected[order]
        axis.plot(
            selected["cells_per_direction"], selected["normalized_compression"],
            linewidth=2.0, markersize=7, markerfacecolor="white",
            markeredgewidth=2.0, label=LABELS[method], **STYLES[method])

    axis.axhline(1.0, color="#555555", linewidth=1.4, linestyle="--",
                 label=r"Reference $-u_z(A)/u_z^{ref}=1$")
    axis.set_xscale("log", base=2)
    axis.set_xticks([2, 4, 8, 16], labels=[r"$2^3$", r"$4^3$", r"$8^3$", r"$16^3$"])
    axis.set_xlabel("Uniform mesh (cells per direction)")
    axis.set_ylabel(r"Normalized compression $-u_z(A)/0.2165$")
    axis.set_title("3-D incompressible block: compression at point A")
    axis.grid(True, which="major", linewidth=0.7, alpha=0.28)
    axis.set_ylim(0.50, 1.08)
    axis.legend(frameon=False, ncol=1, loc="lower right")

    image_dir = Path(__file__).resolve().parent/"png"
    image_dir.mkdir(parents=True, exist_ok=True)
    png = image_dir/"point_A_compression_comparison.png"
    pdf = image_dir/"point_A_compression_comparison.pdf"
    figure.savefig(png, dpi=300)
    figure.savefig(pdf)
    plt.close(figure)
    print("Wrote", png)
    print("Wrote", pdf)


if __name__ == "__main__":
    main()
