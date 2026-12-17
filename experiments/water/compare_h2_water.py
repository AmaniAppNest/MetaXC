"""Compare meta-GGA descriptor coverage for H2 and H2O."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DATA_DIR = Path("data/processed")
OUTPUT_PATH = DATA_DIR / "h2_water_descriptor_comparison.png"

DENSITY_CUTOFF = 1e-6
S_MAX = 10.0
ALPHA_MAX = 10.0
BINS = 100


def load_descriptors(filename):
    path = DATA_DIR / filename

    with np.load(path) as data:
        density = data["density"]
        s = data["reduced_gradient"]
        alpha = data["alpha"]
        weights = data["weights"]

    mask = (
        np.isfinite(density)
        & np.isfinite(s)
        & np.isfinite(alpha)
        & np.isfinite(weights)
        & (density > DENSITY_CUTOFF)
        & (weights > 0)
    )

    return {
        "s": s[mask],
        "alpha": alpha[mask],
        "weights": weights[mask],
        "total_points": len(density),
        "valid_points": int(np.sum(mask)),
    }


def summarize(name, data):
    s = data["s"]
    alpha = data["alpha"]

    inside = (
        (s >= 0)
        & (s <= S_MAX)
        & (alpha >= 0)
        & (alpha <= ALPHA_MAX)
    )

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Total grid points: {data['total_points']}")
    print(f"Valid grid points: {data['valid_points']}")
    print(f"Points inside plotting range: {np.sum(inside)}")
    print(f"Points outside plotting range: {np.sum(~inside)}")
    print(f"s median: {np.median(s):.6g}")
    print(f"alpha median: {np.median(alpha):.6g}")
    print(
        "alpha percentiles:",
        np.percentile(alpha, [5, 50, 95, 99]),
    )

    return inside


def main():
    h2 = load_descriptors("h2_pbe_descriptors.npz")
    water = load_descriptors("water_pbe_descriptors.npz")

    h2_inside = summarize("H2", h2)
    water_inside = summarize("H2O", water)

    bins = [
        np.linspace(0, S_MAX, BINS + 1),
        np.linspace(0, ALPHA_MAX, BINS + 1),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    datasets = [
        ("H2", h2, h2_inside),
        ("H2O", water, water_inside),
    ]

    for ax, (name, data, inside) in zip(axes, datasets):
        hist, _, _ = np.histogram2d(
            data["s"][inside],
            data["alpha"][inside],
            bins=bins,
            weights=data["weights"][inside],
        )

        occupied = np.sum(hist > 0)

        image = ax.imshow(
            hist.T,
            origin="lower",
            extent=[0, S_MAX, 0, ALPHA_MAX],
            aspect="auto",
            norm="log",
            cmap="viridis",
        )

        ax.set_title(
            f"{name}: {occupied}/{BINS * BINS} occupied bins"
        )
        ax.set_xlabel("Reduced gradient s")
        ax.set_ylabel("Iso-orbital indicator alpha")

    fig.colorbar(
        image,
        ax=axes,
        label="Grid-weighted histogram (log scale)",
    )

    fig.suptitle("Meta-GGA descriptor-space comparison")
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nComparison figure saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
