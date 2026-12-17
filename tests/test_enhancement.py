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
