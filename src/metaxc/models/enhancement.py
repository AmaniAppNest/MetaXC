"""Physics-constrained neural exchange enhancement models."""

import jax
import jax.numpy as jnp
import jax.nn as jnn


def initialize_parameters(key, hidden_dim=32):
    """Initialize a neural PBE-like exchange enhancement model."""
    key1, key2 = jax.random.split(key)

    return {
        "w1": jax.random.normal(key1, (1, hidden_dim)) * 0.05,
        "b1": jnp.zeros((hidden_dim,)),
        "w2": jax.random.normal(key2, (hidden_dim, 1)) * 0.01,
        "b2": jnp.array([-2.0]),
    }


def predict_enhancement(params, reduced_gradient, kappa=0.804):
    """Predict PBE-like enhancement while enforcing physical bounds."""
    s = jnp.maximum(jnp.asarray(reduced_gradient), 0.0).reshape(-1, 1)
    x = s / (1.0 + s)

    hidden = jnp.tanh(x @ params["w1"] + params["b1"])
    raw_coefficient = hidden @ params["w2"] + params["b2"]

    coefficient = jnn.softplus(raw_coefficient)
    correction = coefficient * s**2
    enhancement = 1.0 + kappa * correction / (kappa + correction)

    return enhancement.squeeze(-1)


def initialize_meta_gga_parameters(key, hidden_dim=32):
    """Initialize an enhancement model using s and the iso-orbital indicator."""
    key1, key2 = jax.random.split(key)

    return {
        "w1": jax.random.normal(key1, (2, hidden_dim)) * 0.05,
        "b1": jnp.zeros((hidden_dim,)),
        "w2": jax.random.normal(key2, (hidden_dim, 1)) * 0.01,
        "b2": jnp.array([-2.0]),
    }


def predict_meta_gga_enhancement(params, reduced_gradient, alpha, kappa=0.804):
    """Predict bounded meta-GGA exchange enhancement F_x(s, alpha).

    Enforces F_x(0, alpha) = 1 and F_x(s, 0) = 1.
    The second condition is an explicit one-orbital design constraint.
    """
    s, alpha = jnp.broadcast_arrays(
        jnp.asarray(reduced_gradient),
        jnp.asarray(alpha),
    )
    s = jnp.maximum(s, 0.0).reshape(-1, 1)
    alpha = jnp.maximum(alpha, 0.0).reshape(-1, 1)

    features = jnp.concatenate(
        [s / (1.0 + s), alpha / (1.0 + alpha)], axis=-1
    )
    hidden = jnp.tanh(features @ params["w1"] + params["b1"])
    raw_coefficient = hidden @ params["w2"] + params["b2"]

    coefficient = jnn.softplus(raw_coefficient)
    alpha_gate = alpha / (1.0 + alpha)
    correction = coefficient * s**2 * alpha_gate
    enhancement = 1.0 + kappa * correction / (kappa + correction)

    return enhancement.squeeze(-1)
