"""Tests for the neural exchange enhancement model."""

import jax
import jax.numpy as jnp
import numpy as np

from metaxc.models.enhancement import (
    initialize_parameters,
    predict_enhancement,
    initialize_meta_gga_parameters,
    predict_meta_gga_enhancement,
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


def test_meta_gga_output_shape():
    key = jax.random.PRNGKey(10)
    params = initialize_meta_gga_parameters(key)
    s = jnp.linspace(0.0, 5.0, 100)
    alpha = jnp.linspace(0.0, 3.0, 100)

    prediction = predict_meta_gga_enhancement(params, s, alpha)

    assert prediction.shape == (100,)
    assert np.all(np.isfinite(np.asarray(prediction)))


def test_meta_gga_uniform_gas_limit():
    key = jax.random.PRNGKey(11)
    params = initialize_meta_gga_parameters(key)

    prediction = predict_meta_gga_enhancement(
        params, jnp.zeros(10), jnp.linspace(0.0, 5.0, 10)
    )

    np.testing.assert_allclose(np.asarray(prediction), 1.0, atol=1e-7)


def test_meta_gga_physical_bounds():
    key = jax.random.PRNGKey(12)
    params = initialize_meta_gga_parameters(key)
    s = jnp.linspace(0.0, 20.0, 500)
    alpha = jnp.linspace(0.0, 10.0, 500)

    prediction = predict_meta_gga_enhancement(params, s, alpha)

    assert np.all(np.asarray(prediction) >= 1.0)
    assert np.all(np.asarray(prediction) < 1.804)


def test_meta_gga_depends_on_alpha():
    key = jax.random.PRNGKey(13)
    params = initialize_meta_gga_parameters(key)
    s = jnp.full((20,), 2.0)

    low_alpha = predict_meta_gga_enhancement(params, s, 0.0)
    high_alpha = predict_meta_gga_enhancement(params, s, 5.0)

    assert not np.allclose(
        np.asarray(low_alpha), np.asarray(high_alpha), atol=1e-10
    )


def test_meta_gga_one_orbital_limit():
    key = jax.random.PRNGKey(14)
    params = initialize_meta_gga_parameters(key)
    s = jnp.linspace(0.0, 10.0, 100)

    prediction = predict_meta_gga_enhancement(
        params, s, jnp.zeros_like(s)
    )

    np.testing.assert_allclose(
        np.asarray(prediction), np.ones(100), atol=1e-7
    )


def test_meta_gga_exchange_uniform_gas():
    from metaxc.functionals.meta_gga import (
        uniform_gas_exchange_energy_per_particle,
        meta_gga_exchange_energy_per_particle,
    )

    key = jax.random.PRNGKey(15)
    params = initialize_meta_gga_parameters(key)
    density = jnp.array([0.1, 0.5, 1.0])
    zeros = jnp.zeros_like(density)

    expected = uniform_gas_exchange_energy_per_particle(density)
    actual = meta_gga_exchange_energy_per_particle(
        params, density, zeros, jnp.array([0.0, 0.5, 2.0])
    )

    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-7)


def test_meta_gga_exchange_energy_density():
    from metaxc.functionals.meta_gga import (
        meta_gga_exchange_energy_per_particle,
        meta_gga_exchange_energy_density,
    )

    key = jax.random.PRNGKey(16)
    params = initialize_meta_gga_parameters(key)
    density = jnp.array([0.2, 0.5, 1.0])
    s = jnp.array([0.5, 1.0, 2.0])
    alpha = jnp.array([0.2, 0.5, 1.0])

    per_particle = meta_gga_exchange_energy_per_particle(
        params, density, s, alpha
    )
    per_volume = meta_gga_exchange_energy_density(
        params, density, s, alpha
    )

    np.testing.assert_allclose(
        np.asarray(per_volume),
        np.asarray(density * per_particle),
        rtol=1e-6,
    )
