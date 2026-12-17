"""Analytical PBE exchange enhancement factor."""

import jax.numpy as jnp


PBE_KAPPA = 0.804
PBE_MU = 0.2195149727645171


def pbe_exchange_enhancement(reduced_gradient):
    """Evaluate the spin-unpolarized PBE exchange enhancement factor.

    Parameters
    ----------
    reduced_gradient
        Dimensionless reduced density gradient s.

    Returns
    -------
    jax.numpy.ndarray
        PBE exchange enhancement factor F_x(s).
    """
    s = jnp.asarray(reduced_gradient)

    return 1.0 + PBE_KAPPA - (
        PBE_KAPPA / (1.0 + PBE_MU * s**2 / PBE_KAPPA)
    )
