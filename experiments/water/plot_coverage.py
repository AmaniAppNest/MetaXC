"""Plot descriptor-space coverage of the water PBE dataset."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np


DATA_PATH = Path("data/processed/water_pbe_descriptors.npz")
OUTPUT_PATH = Path("data/processed/water_descriptor_coverage.png")

DENSITY_CUTOFF = 1e-6
S_MAX = 10.0
ALPHA_MAX = 10.0
BINS = 100


def main():
    with np.load(DATA_PATH) as data:
        density = data["density"]
        s = data["reduced_gradient"]
        alpha = data["alpha"]

    valid = (
        np.isfinite(density)
        & np.isfinite(s)
        & np.isfinite(alpha)
        & (density > DENSITY_CUTOFF)
        & (s >= 0)
        & (alpha >= 0)
    )

    s_valid = s[valid]
    alpha_valid = alpha[valid]

    in_range = (s_valid <= S_MAX) & (alpha_valid <= ALPHA_MAX)

    histogram, s_edges, alpha_edges = np.histogram2d(
        s_valid[in_range],
        alpha_valid[in_range],
        bins=BINS,
        range=[[0, S_MAX], [0, ALPHA_MAX]],
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    positive = histogram[histogram > 0]
    if positive.size:
        image = ax.pcolormesh(
            s_edges,
            alpha_edges,
            np.ma.masked_equal(histogram.T, 0),
            shading="auto",
            norm=LogNorm(vmin=1, vmax=max(1, histogram.max())),
        )
        colorbar = fig.colorbar(image, ax=ax)
        colorbar.set_label("Number of grid points (log scale)")

    ax.set_xlabel(r"Reduced gradient $s$")
    ax.set_ylabel(r"Meta-GGA inhomogeneity parameter $\alpha$")
    ax.set_title("Descriptor-space coverage: water")

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Valid descriptor points: {len(s_valid)}")
    print(f"Points inside plotted range: {np.count_nonzero(in_range)}")
    print(f"Points outside plotted range: {np.count_nonzero(~in_range)}")
    print(f"Occupied bins: {np.count_nonzero(histogram)}/{BINS**2}")
    print(f"Figure saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
