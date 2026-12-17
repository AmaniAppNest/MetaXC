"""Validate the iso-orbital limit using H2 PBE descriptors."""

import numpy as np


def test_h2_alpha_is_close_to_zero():
    path = "data/processed/h2_pbe_descriptors.npz"

    with np.load(path) as data:
        density = data["density"]
        alpha = data["alpha"]

    mask = np.isfinite(density) & (density > 1e-6)

    assert np.all(np.isfinite(alpha[mask]))
    assert np.max(np.abs(alpha[mask])) < 1e-3
