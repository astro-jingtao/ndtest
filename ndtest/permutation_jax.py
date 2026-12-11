"""The infrastructure that the permutation tests of the package share on a jax device.

The relabellings of the tests that run on a device are the rows of :func:`_permutation_rows`: the
ranks of random keys that `jax.random` draws from the seed. The tests that use this module are
:func:`ndtest.ks_jax.ksnd2s_jax` and :func:`ndtest.energy_jax.energynd2s_jax`; the tests on the CPU
draw theirs in :mod:`ndtest.permutation`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _permutation_rows(key: jax.Array, draws: int, size: int, first: int = 0) -> jax.Array:
    """Rows ``first`` to ``first + draws - 1`` of the relabellings of `key`, an array of shape
    `(draws, size)`: row ``p`` is a random permutation of `size` elements, the ranks of `size`
    random keys of 32 bits that `jax.random` draws from ``fold_in(key, p)``, the same on every
    device. On a CPU device numpy takes the ranks: its sort of the two 16-bit halves of a key
    is more than ten times faster than the sort of XLA. Not for a jitted function, which
    cannot leave the device."""
    numbers = jnp.arange(first, first + draws)
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, numbers)
    halves = jax.vmap(jax.random.bits, in_axes=(0, None, None), out_axes=1)(
        keys, (2, size), jnp.uint16
    )
    order = halves[::-1]
    if next(iter(order.devices())).platform == "cpu":
        return jnp.asarray(np.lexsort(np.asarray(order), axis=-1))
    return jnp.lexsort(order.astype(jnp.int32), axis=-1)
