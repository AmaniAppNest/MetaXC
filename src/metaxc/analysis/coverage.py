"""Coverage analysis for meta-GGA electronic descriptors."""

from pathlib import Path
from typing import NamedTuple

import numpy as np


class CoverageSummary(NamedTuple):
    """Statistical summary of descriptor-space coverage."""

    n_points: int
    n_density_valid: int
    density_fraction: float
    s_range: tuple[float, float]
    alpha_range: tuple[float, float]
    occupied_bins: int
    total_bins: int
    bin_occupancy: float


def analyze_coverage(
    data_path: str | Path,
    density_cutoff: float = 1e-6,
    s_max: float = 10.0,
    alpha_max: float = 10.0,
    bins: int = 50,
) -> CoverageSummary:
    """Quantify coverage in the reduced-gradient and alpha descriptor space.

    The histogram is restricted to finite, positive-density points and to
    the specified descriptor ranges. Points outside the histogram range
    are excluded from bin occupancy, but remain part of the valid-point
    count.
    """
    if density_cutoff <= 0:
        raise ValueError("density_cutoff must be positive.")
    if s_max <= 0 or alpha_max <= 0:
        raise ValueError("s_max and alpha_max must be positive.")
    if bins < 1:
        raise ValueError("bins must be at least 1.")

    with np.load(data_path) as data:
        required = {"density", "reduced_gradient", "alpha"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"Missing descriptor arrays: {sorted(missing)}")

        density = np.asarray(data["density"])
        s = np.asarray(data["reduced_gradient"])
        alpha = np.asarray(data["alpha"])

    if not (density.shape == s.shape == alpha.shape):
        raise ValueError("Descriptor arrays must have matching shapes.")

    valid = (
        np.isfinite(density)
        & np.isfinite(s)
        & np.isfinite(alpha)
        & (density > density_cutoff)
    )

    n_valid = int(np.count_nonzero(valid))
    if n_valid == 0:
        raise ValueError("No valid descriptor points above density cutoff.")

    s_valid = s[valid]
    alpha_valid = alpha[valid]

    in_range = (
        (s_valid >= 0)
        & (s_valid <= s_max)
        & (alpha_valid >= 0)
        & (alpha_valid <= alpha_max)
    )

    histogram, _, _ = np.histogram2d(
        s_valid[in_range],
        alpha_valid[in_range],
        bins=bins,
        range=[[0, s_max], [0, alpha_max]],
    )

    occupied_bins = int(np.count_nonzero(histogram))
    total_bins = bins * bins

    return CoverageSummary(
        n_points=int(density.size),
        n_density_valid=n_valid,
        density_fraction=n_valid / density.size,
        s_range=(float(s_valid.min()), float(s_valid.max())),
        alpha_range=(float(alpha_valid.min()), float(alpha_valid.max())),
        occupied_bins=occupied_bins,
        total_bins=total_bins,
        bin_occupancy=occupied_bins / total_bins,
    )