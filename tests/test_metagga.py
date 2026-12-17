
import jax
import jax.numpy as jnp

from metaxc.descriptors.metagga import compute_descriptors


def test_uniform_electron_gas():
    """For uniform density, s=0 and alpha=0.5 for tau=tau_unif."""

    density = jnp.array([0.1])
    grad_density = jnp.zeros((1, 3))

    tau_unif = (
        (3.0 / 10.0)
        * (3.0 * jnp.pi**2) ** (2.0 / 3.0)
        * density ** (5.0 / 3.0)
    )

    result = compute_descriptors(
        density,
        grad_density,
        tau_unif,
    )

    assert jnp.allclose(result.reduced_gradient, 0.0)
    assert jnp.allclose(result.alpha, 1.0)


def test_one_orbital_limit():
    """For a single real orbital, tau=tau_W and alpha=0."""

    density = jnp.array([0.2])
    grad_density = jnp.array([[0.01, 0.0, 0.0]])

    grad_norm_sq = jnp.sum(grad_density**2, axis=-1)
    tau_w = grad_norm_sq / (8.0 * density)

    result = compute_descriptors(
        density,
        grad_density,
        tau_w,
    )

    assert jnp.allclose(result.alpha, 0.0, atol=1e-6)


def test_jax_differentiability():
    """The descriptor calculation must support automatic differentiation."""

    def objective(n):
        grad_n = jnp.array([[0.01, 0.02, 0.0]])
        tau = jnp.array([0.05])
        return jnp.sum(
            compute_descriptors(n, grad_n, tau).alpha
        )

    derivative = jax.grad(objective)(jnp.array([0.2]))

    assert jnp.all(jnp.isfinite(derivative))
