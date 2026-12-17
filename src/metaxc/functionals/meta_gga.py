"""Neural meta-GGA exchange combined with SCAN correlation."""

import jax.numpy as jnp

from metaxc.functionals.scan import scan_correlation_energy_per_particle
from metaxc.models.enhancement import predict_meta_gga_enhancement


def uniform_gas_exchange_energy_per_particle(density):
    """Spin-unpolarized uniform-gas exchange energy per particle."""
    n = jnp.maximum(jnp.asarray(density), 1.0e-12)
    return -(3.0 / 4.0) * (3.0 / jnp.pi) ** (1.0 / 3.0) * n ** (1.0 / 3.0)


def meta_gga_exchange_energy_per_particle(
    params, density, reduced_gradient, alpha, kappa=0.804
):
    """Neural meta-GGA exchange energy per particle."""
    e_x_ueg = uniform_gas_exchange_energy_per_particle(density)
    enhancement = predict_meta_gga_enhancement(
        params, reduced_gradient, alpha, kappa
    )
    return e_x_ueg * enhancement


def meta_gga_exchange_energy_density(
    params, density, reduced_gradient, alpha, kappa=0.804
):
    """Neural meta-GGA exchange energy per volume."""
    n = jnp.maximum(jnp.asarray(density), 1.0e-12)
    e_x = meta_gga_exchange_energy_per_particle(
        params, n, reduced_gradient, alpha, kappa
    )
    return n * e_x


def meta_gga_xc_energy_per_particle(
    params, density, reduced_gradient, alpha, kappa=0.804
):
    """Neural meta-GGA exchange plus SCAN correlation per particle."""
    e_x = meta_gga_exchange_energy_per_particle(
        params, density, reduced_gradient, alpha, kappa
    )
    e_c = scan_correlation_energy_per_particle(
        density, reduced_gradient, alpha
    )
    return e_x + e_c


def meta_gga_xc_energy_density(
    params, density, reduced_gradient, alpha, kappa=0.804
):
    """Combined neural-exchange + SCAN-correlation energy per volume."""
    n = jnp.maximum(jnp.asarray(density), 1.0e-12)
    e_xc = meta_gga_xc_energy_per_particle(
        params, n, reduced_gradient, alpha, kappa
    )
    return n * e_xc
