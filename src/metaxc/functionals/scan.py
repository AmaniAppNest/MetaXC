"""Spin-unpolarized SCAN correlation in atomic units.

Implements the SCAN correlation interpolation of Sun et al. (2015),
using the PW92 uniform-electron-gas correlation parametrization.
"""

import jax.numpy as jnp


def _pw92_correlation_unpolarized(density):
    """PW92 correlation energy per particle for an unpolarized gas."""
    n = jnp.maximum(jnp.asarray(density), 1.0e-12)
    rs = (3.0 / (4.0 * jnp.pi * n)) ** (1.0 / 3.0)

    p = 1.0
    a = 0.031091
    a1 = 0.21370
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294

    beta = (
        b1 * jnp.sqrt(rs)
        + b2 * rs
        + b3 * rs**1.5
        + b4 * rs**(p + 1.0)
    )
    return -2.0 * a * (1.0 + a1 * rs) * jnp.log1p(
        1.0 / (2.0 * a * beta)
    )


def _alpha_interpolation(alpha):
    """SCAN interpolation function, with a stable value at alpha = 1."""
    c1, c2, d = 0.64, 1.5, 0.7
    a = jnp.maximum(jnp.asarray(alpha), 0.0)

    below_one = a < 1.0
    distance = jnp.maximum(jnp.abs(1.0 - a), 1.0e-12)

    below = jnp.exp(-c1 * a / distance)
    above = -d * jnp.exp(-c2 / distance)

    result = jnp.where(below_one, below, above)
    return jnp.where(jnp.isclose(a, 1.0), 0.0, result)


def scan_correlation_energy_per_particle(
    density,
    reduced_gradient,
    alpha,
):
    """Return unpolarized SCAN correlation energy per particle (Hartree).

    Parameters are electron density n (bohr^-3), reduced gradient s,
    and iso-orbital indicator alpha.
    """
    n, s, alpha = jnp.broadcast_arrays(
        jnp.maximum(jnp.asarray(density), 1.0e-12),
        jnp.maximum(jnp.asarray(reduced_gradient), 0.0),
        jnp.maximum(jnp.asarray(alpha), 0.0),
    )

    rs = (3.0 / (4.0 * jnp.pi * n)) ** (1.0 / 3.0)
    ec_pw92 = _pw92_correlation_unpolarized(n)

    # Slowly varying density limit: ec1 = PW92 + gradient correction.
    gamma = (1.0 - jnp.log(2.0)) / jnp.pi**2
    beta = 0.066725 * (1.0 + 0.1 * rs) / (1.0 + 0.1778 * rs)
    w1 = jnp.expm1(-ec_pw92 / gamma)
    a = beta / (gamma * jnp.maximum(w1, 1.0e-30))
    t = (3.0 * jnp.pi**2 / 16.0) ** (1.0 / 3.0) * s / jnp.sqrt(rs)
    g = (1.0 + 4.0 * a * t**2) ** (-0.25)
    ec1 = ec_pw92 + gamma * jnp.log1p(w1 * (1.0 - g))

    # Single-orbital limit.
    b1, b2, b3 = 0.0285764, 0.0889, 0.125541
    ec_lda0 = -b1 / (1.0 + b2 * jnp.sqrt(rs) + b3 * rs)
    chi = 0.12802585262625815
    w0 = jnp.expm1(-ec_lda0 / b1)
    g0 = (1.0 + 4.0 * chi * s**2) ** (-0.25)
    h0 = b1 * jnp.log1p(w0 * (1.0 - g0))
    ec0 = ec_lda0 + h0

    f_alpha = _alpha_interpolation(alpha)
    return ec1 + f_alpha * (ec0 - ec1)


def scan_correlation_energy_density(density, reduced_gradient, alpha):
    """Return SCAN correlation energy per unit volume (Hartree/bohr^3)."""
    n = jnp.maximum(jnp.asarray(density), 1.0e-12)
    ec = scan_correlation_energy_per_particle(
        n, reduced_gradient, alpha
    )
    return n * ec
