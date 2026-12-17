"""Tests for the neural exchange enhancement model."""

import jax
import jax.numpy as jnp
import numpy as np

from metaxc.models.enhancement import (
    initialize_parameters,
    predict_enhancement,
)


def test_model_output_shape():
    key = jax.random.PRNGKey(0)
    params = initialize_parameters(key)
    s = jnp.linspace(0.0, 5.0, 100)

    prediction = predict_enhancement(params, s)

    assert prediction.shape == (100,)


def test_model_predictions_are_finite():
    key = jax.random.PRNGKey(1)
    params = initialize_parameters(key)
    s = jnp.linspace(0.0, 5.0, 100)

    prediction = predict_enhancement(params, s)

    assert np.all(np.isfinite(np.asarray(prediction)))


def test_enhancement_is_one_at_zero_gradient():
    key = jax.random.PRNGKey(2)
    params = initialize_parameters(key)

    prediction = predict_enhancement(params, jnp.array([0.0]))

    np.testing.assert_allclose(np.asarray(prediction), [1.0], atol=1e-7)


def test_enhancement_is_not_below_one():
    key = jax.random.PRNGKey(3)
    params = initialize_parameters(key)
    s = jnp.linspace(0.0, 20.0, 500)

    prediction = predict_enhancement(params, s)

    assert np.all(np.asarray(prediction) >= 1.0)


def test_enhancement_respects_upper_bound():
    key = jax.random.PRNGKey(4)
    params = initialize_parameters(key)
    s = jnp.linspace(0.0, 100.0, 1000)

    prediction = predict_enhancement(params, s)

    assert np.all(np.asarray(prediction) < 1.804)
