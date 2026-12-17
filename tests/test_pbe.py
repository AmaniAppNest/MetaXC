"""Tests for the analytical PBE exchange enhancement factor."""

import jax.numpy as jnp
import numpy as np

from metaxc.functionals.pbe import (
    PBE_KAPPA,
    pbe_exchange_enhancement,
)


def test_pbe_enhancement_at_zero_gradient():
    result = pbe_exchange_enhancement(0.0)
    np.testing.assert_allclose(result, 1.0, atol=1e-12)


def test_pbe_enhancement_is_positive():
    s = jnp.linspace(0.0, 20.0, 200)
    result = pbe_exchange_enhancement(s)

    assert np.all(np.asarray(result) > 0.0)


def test_pbe_enhancement_respects_upper_bound():
    s = jnp.linspace(0.0, 100.0, 500)
    result = pbe_exchange_enhancement(s)

    assert np.all(np.asarray(result) <= 1.0 + PBE_KAPPA)
