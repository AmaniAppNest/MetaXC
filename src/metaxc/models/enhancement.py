"""Neural network model for exchange enhancement factors."""

import jax
import jax.numpy as jnp


def initialize_parameters(key, hidden_dim=32):
    """Initialize a two-layer MLP."""
    key1, key2 = jax.random.split(key)

    return {
        "w1": jax.random.normal(key1, (1, hidden_dim)) * 0.1,
        "b1": jnp.zeros((hidden_dim,)),
        "w2": jax.random.normal(key2, (hidden_dim, 1)) * 0.1,
        "b2": jnp.zeros((1,)),
    }


def predict_enhancement(params, reduced_gradient):
    """Predict the exchange enhancement factor from reduced gradient."""
    s = jnp.asarray(reduced_gradient).reshape(-1, 1)

    hidden = jnp.tanh(s @ params["w1"] + params["b1"])
    output = hidden @ params["w2"] + params["b2"]

    return output.squeeze(-1)
