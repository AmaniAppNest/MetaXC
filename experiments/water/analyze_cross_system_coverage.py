"""Compare electron-weighted meta-GGA descriptor coverage in H2 and H2O."""

from pathlib import Path

import numpy as np


H2_PATH = Path("data/processed/h2_pbe_descriptors.npz")
WATER_PATH = Path("data/processed/water_pbe_descriptors.npz")

DENSITY_CUTOFF = 1.0e-6
S_MAX = 10.0
ALPHA_MIN = -0.01
ALPHA_MAX = 10.0
BINS = 100


def load_descriptors(path):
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

    electron_population = density[finite] * weights[finite]

    mask = finite & (density > DENSITY_CUTOFF)

    return (
        s[mask],
        alpha[mask],
        density[mask] * weights[mask],
        np.sum(electron_population),
    )


def summarize(name, s, alpha, electron_weights, total_electrons,
              s_edges, alpha_edges):
    inside = (
        (s >= s_edges[0])
        & (s < s_edges[-1])
        & (alpha >= alpha_edges[0])
        & (alpha < alpha_edges[-1])
    )

    inside_electrons = np.sum(electron_weights[inside])

    histogram, _, _ = np.histogram2d(
        s[inside],
        alpha[inside],
        bins=(s_edges, alpha_edges),
        weights=electron_weights[inside],
    )

    occupied_bins = np.count_nonzero(histogram)
    distribution = histogram / max(histogram.sum(), 1.0e-300)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Valid grid points: {len(s)}")
    print(f"Integrated electron population: {total_electrons:.8f}")
    print(
        "Electron fraction inside comparison domain: "
        f"{inside_electrons / total_electrons:.6f}"
    )
    print(f"Occupied bins: {occupied_bins}/{BINS * BINS}")
    print(f"s percentiles (5, 50, 95): {np.percentile(s, [5, 50, 95])}")
    print(
        "alpha percentiles (5, 50, 95): "
        f"{np.percentile(alpha, [5, 50, 95])}"
    )

    return distribution


def main():
    s_edges = np.linspace(0.0, S_MAX, BINS + 1)
    alpha_edges = np.linspace(ALPHA_MIN, ALPHA_MAX, BINS + 1)

    h2 = load_descriptors(H2_PATH)
    water = load_descriptors(WATER_PATH)

    h2_distribution = summarize(
        "H2", *h2[:3], h2[3], s_edges, alpha_edges
    )
    water_distribution = summarize(
        "H2O", *water[:3], water[3], s_edges, alpha_edges
    )

    overlap = np.minimum(h2_distribution, water_distribution).sum()

    h2_only = np.count_nonzero(
        (h2_distribution > 0.0) & (water_distribution == 0.0)
    )
    water_only = np.count_nonzero(
        (water_distribution > 0.0) & (h2_distribution == 0.0)
    )
    shared = np.count_nonzero(
        (h2_distribution > 0.0) & (water_distribution > 0.0)
    )

    print("\nShared descriptor-space analysis")
    print("--------------------------------")
    print(f"Shared occupied bins: {shared}")
    print(f"H2-only occupied bins: {h2_only}")
    print(f"H2O-only occupied bins: {water_only}")
    print(f"Electron-weighted distribution overlap: {overlap:.6f}")


if __name__ == "__main__":
    main()
