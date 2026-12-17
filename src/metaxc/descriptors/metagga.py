
"""Electronic descriptors for meta-GGA exchange-correlation models.

All quantities are evaluated in atomic units.
"""

from typing import NamedTuple

import jax.numpy as jnp


class MetaGGADescriptors(NamedTuple):
    """Dimensionless and dimensional meta-GGA descriptors."""

    density: jnp.ndarray
    reduced_gradient: jnp.ndarray
    alpha: jnp.ndarray
    tau: jnp.ndarray
    tau_unif: jnp.ndarray


def compute_descriptors(
    density: jnp.ndarray,
    grad_density: jnp.ndarray,
    tau: jnp.ndarray,
    density_cutoff: float = 1.0e-12,
) -> MetaGGADescriptors:
    """Compute standard spin-unpolarized meta-GGA descriptors.

    Parameters
    ----------
    density
        Electron density n(r), in bohr^-3.
    grad_density
        Cartesian gradient of the density, in bohr^-4.
        The final axis contains the three spatial components.
    tau
        Positive kinetic-energy density, defined as
        1/2 sum_i |grad(psi_i)|^2, in atomic units.
    density_cutoff
        Lower bound used to avoid numerical singularities.

    Returns
    -------
    MetaGGADescriptors
        Reduced gradient s and iso-orbital indicator alpha,
        together with the input density and kinetic quantities.

    Notes
    -----
    The definitions are for a spin-unpolarized density:

        k_F = (3 pi^2 n)^(1/3)
        s = |grad n| / (2 k_F n)
        tau_unif = (3/10) (3 pi^2)^(2/3) n^(5/3)
        tau_W = |grad n|^2 / (8 n)
        alpha = (tau - tau_W) / tau_unif

    The caller is responsible for supplying a physically consistent
    positive kinetic-energy density.
    """

    n = jnp.maximum(jnp.asarray(density), density_cutoff)
    grad_n = jnp.asarray(grad_density)
    tau = jnp.asarray(tau)

    grad_norm = jnp.sqrt(jnp.sum(grad_n**2, axis=-1))

    k_f = (3.0 * jnp.pi**2 * n) ** (1.0 / 3.0)

    reduced_gradient = grad_norm / (2.0 * k_f * n)

    tau_unif = (
        (3.0 / 10.0)
        * (3.0 * jnp.pi**2) ** (2.0 / 3.0)
        * n ** (5.0 / 3.0)
    )

    tau_w = grad_norm**2 / (8.0 * n)

    alpha = (tau - tau_w) / jnp.maximum(tau_unif, density_cutoff)

    return MetaGGADescriptors(
        density=n,
        reduced_gradient=reduced_gradient,
        alpha=alpha,
        tau=tau,
        tau_unif=tau_unif,
    )
