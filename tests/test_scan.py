import jax
import jax.numpy as jnp

from metaxc.functionals.scan import (
    scan_correlation_energy_per_particle,
    scan_correlation_energy_density,
)
from metaxc.functionals.meta_gga import (
    meta_gga_xc_energy_per_particle,
    meta_gga_xc_energy_density,
)
from metaxc.models.enhancement import initialize_meta_gga_parameters


def test_scan_correlation_is_finite_at_alpha_one():
    n = jnp.array([0.01, 0.1, 0.5, 1.0])
    s = jnp.array([0.1, 0.5, 1.0, 2.0])
    alpha = jnp.array([0.0, 0.5, 1.0, 2.0])

    result = scan_correlation_energy_per_particle(n, s, alpha)

    assert result.shape == n.shape
    assert bool(jnp.all(jnp.isfinite(result)))
    assert bool(jnp.all(result < 0.0))


def test_scan_matches_reference_values():
    n = jnp.array([0.01, 0.1, 0.5, 1.0])
    s = jnp.array([0.1, 0.5, 1.0, 2.0])
    alpha = jnp.array([0.0, 0.5, 0.9, 2.0])

    expected = jnp.array([
        -0.01886136,
        -0.03125200,
        -0.03338758,
        -0.02272572,
    ])
    actual = scan_correlation_energy_per_particle(n, s, alpha)

    assert bool(jnp.allclose(actual, expected, rtol=1e-6, atol=1e-8))


def test_scan_correlation_energy_density():
    n = jnp.array([0.1, 0.5])
    s = jnp.array([0.5, 1.0])
    alpha = jnp.array([0.5, 0.9])

    per_particle = scan_correlation_energy_per_particle(n, s, alpha)
    per_volume = scan_correlation_energy_density(n, s, alpha)

    assert bool(jnp.allclose(per_volume, n * per_particle))


def test_scan_correlation_is_differentiable():
    n = jnp.array([0.1, 0.5])
    s = jnp.array([0.5, 1.0])

    gradient = jax.grad(
        lambda a: jnp.sum(scan_correlation_energy_per_particle(n, s, a))
    )(jnp.array([0.4, 1.4]))

    assert bool(jnp.all(jnp.isfinite(gradient)))


def test_combined_meta_gga_xc_energy_density():
    params = initialize_meta_gga_parameters(jax.random.PRNGKey(7))
    n = jnp.array([0.1, 0.5])
    s = jnp.array([0.5, 1.0])
    alpha = jnp.array([0.4, 1.2])

    per_particle = meta_gga_xc_energy_per_particle(params, n, s, alpha)
    per_volume = meta_gga_xc_energy_density(params, n, s, alpha)

    assert per_particle.shape == n.shape
    assert bool(jnp.all(jnp.isfinite(per_particle)))
    assert bool(jnp.allclose(per_volume, n * per_particle))
