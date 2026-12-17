"""Physics-constrained neural exchange enhancement model."""

import jax
import jax.numpy as jnp
import jax.nn as jnn


def initialize_parameters(key, hidden_dim=32):
    """Initialize a neural model for t
    he positive PBE-like correction."""
    key1, key2 = jax.random.split(key)

    return {
        "w1": jax.random.normal(key1, (1, hidden_dim)) * 0.05,
        "b1": jnp.zeros((hidden_dim,)),
        "w2": jax.random.normal(key2, (hidden_dim, 1)) * 0.01,
        "b2": jnp.array([-2.0]),
    }


def predict_enhancement(params, reduced_gradient, kappa=0.804):
    """Predict enhancement while enforcing physical bounds."""
    s = jnp.maximum(jnp.asarray(reduced_gradient), 0.0).reshape(-1, 1)
    x = s / (1.0 + s)

    hidden = jnp.tanh(x @ params["w1"] + params["b1"])
    raw_coefficient = hidden @ params["w2"] + params["b2"]

    coefficient = jnn.softplus(raw_coefficient)
    correction = coefficient * s**2
    enhancement = 1.0 + kappa * correction / (kappa + correction)

    return enhancement.squeeze(-1)
