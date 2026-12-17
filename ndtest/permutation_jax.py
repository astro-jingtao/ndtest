"""The infrastructure that the permutation tests of the package share on a jax device.

The relabellings of the tests that run on a device are the rows of :func:`_permutation_rows`: the
ranks of random keys that `jax.random` draws from the seed. The tests that use this module are
:func:`ndtest.ks_jax.ksnd2s_jax` and :func:`ndtest.energy_jax.energynd2s_jax`; the tests on the CPU
draw theirs in :mod:`ndtest.permutation`.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _is_cpu(key: jax.Array) -> bool:
    """True when `key` lies on a CPU device."""
    return next(iter(key.devices())).platform == "cpu"


def _permutation_rows(key: jax.Array, draws: int, size: int, first: int = 0) -> jax.Array:
    """Rows ``first`` to ``first + draws - 1`` of the relabellings of `key`, an array of shape
    `(draws, size)`: row ``p`` is a random permutation of `size` elements, the ranks of `size`
    random keys of 32 bits that `jax.random` draws from ``fold_in(key, p)``, the same on every
    device.

    On a CPU device the keys are drawn eagerly and numpy takes the ranks: its sort of the two
    16-bit halves of a key is more than ten times faster than the sort of XLA, and an eager
    step costs little there. On every other device the whole draw is the one jitted call of
    :func:`_xla_permutation_rows`: each eager operation on a GPU costs a fixed host dispatch of
    a fraction of a millisecond whatever the size, and the steps of the draw then cost more
    than the kernel that consumes its rows. The kernels of the tests on those devices draw
    their rows inside themselves through :func:`_xla_relabel_rows`, so the draw costs no
    dispatch of its own.
    """
    if _is_cpu(key):
        keys = _row_keys(key, draws, first)
        halves = jax.vmap(jax.random.bits, in_axes=(0, None, None), out_axes=1)(
            keys, (2, size), jnp.uint16
        )
        return jnp.asarray(np.lexsort(np.asarray(halves[::-1]), axis=-1))
    return _xla_permutation_rows(key, draws=draws, size=size, first=first)


def _row_keys(key: jax.Array, draws: int, first: int) -> jax.Array:
    """The key of every row ``first`` to ``first + draws - 1``: `key` folded in with the number
    of the row, an array of shape `(draws,)`."""
    numbers = jnp.arange(draws) + first
    return jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key, numbers)


def _xla_relabel_rows(key: jax.Array, draws: int, size: int, first: int = 0) -> jax.Array:
    """The rows of :func:`_permutation_rows` through XLA operations alone, for a jitted
    function that draws its relabellings inside itself: the same rows as the CPU device
    draws, from the same key, the first half of every key sorted first. ``first`` may be a
    traced value; ``draws`` fixes the shape of the result."""
    keys = _row_keys(key, draws, first)
    halves = jax.vmap(jax.random.bits, in_axes=(0, None, None), out_axes=1)(
        keys, (2, size), jnp.uint16
    )
    return jnp.lexsort(halves[::-1].astype(jnp.int32), axis=-1)


@partial(jax.jit, static_argnames=("draws", "size"))
def _xla_permutation_rows(key: jax.Array, draws: int, size: int, first: int = 0) -> jax.Array:
    """The rows of :func:`_permutation_rows` drawn and sorted on the device, in one jitted
    call; `draws` and `size` fix the shape of the result and are static."""
    return _xla_relabel_rows(key, draws, size, first)
