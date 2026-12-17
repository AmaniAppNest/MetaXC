"""Plot electron-weighted descriptor coverage for H2 and H2O."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FILES = {
    "H2": "data/processed/h2_pbe_descriptors.npz",
    "H2O": "data/processed/water_pbe_descriptors.npz",
}

OUTPUT = Path("data/processed/h2_water_coverage_heatmap.png")
BINS = 100
S_RANGE = (0.0, 10.0)
ALPHA_RANGE = (-0.01, 10.0)
DENSITY_CUTOFF = 1.0e-6


def load_distribution(path):
    with np.load(path) as data:
        density = data["density"]
        s = data["reduced_gradient"]
        alpha = data["alpha"]
        weights = data["weights"]

    finite = (
        np.isfinite(density)
        & np.isfinite(s)
        & np.isfinite(alpha)
        & np.isfinite(weights)
        & (density > 0.0)
    )

    if np.any(weights[finite] < -1.0e-12):
        raise ValueError(f"Negative grid weights found in {path}")

    mask = finite & (density > DENSITY_CUTOFF)

    electron_weights = density[mask] * weights[mask]

    histogram, s_edges, alpha_edges = np.histogram2d(
        s[mask],
        alpha[mask],
        bins=BINS,
        range=[S_RANGE, ALPHA_RANGE],
        weights=electron_weights,
    )

    total = histogram.sum()
    if total > 0:
        histogram /= total

    return histogram, s_edges, alpha_edges


def main():
    h2, s_edges, alpha_edges = load_distribution(FILES["H2"])
    water, _, _ = load_distribution(FILES["H2O"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    datasets = [
        (h2, "H2 electron-weighted coverage"),
        (water, "H2O electron-weighted coverage"),
        (np.minimum(h2, water), "Shared probability mass"),
    ]

    for ax, (values, title) in zip(axes, datasets):
        image = ax.pcolormesh(
            s_edges,
            alpha_edges,
            values.T,
            shading="auto",
        )
        ax.set_title(title)
        ax.set_xlabel(r"Reduced gradient $s$")
        ax.set_ylabel(r"Iso-orbital indicator $\alpha$")
        fig.colorbar(image, ax=ax, label="Normalized electron weight")

    fig.suptitle("Meta-GGA Descriptor Coverage: H2 vs H2O")
    fig.tight_layout()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Figure saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
