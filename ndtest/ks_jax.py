"""Kolmogorov-Smirnov test of two samples of any number of dimensions on a jax device."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ndtest.ksnd import _analytic_p_value, _as_samples, _ranks, _split_labels

__all__ = ["kstest_jax"]

# The indicator matrices of a block of origins together hold at most this many entries,
# so the memory of a block does not grow with the sample. A block of few rows makes the
# matrix products narrow, which costs time on a CPU: at 10,000 points per sample in two
# dimensions, 52 rows take five times the time of 838.
_BLOCK_ENTRIES = 2**26


def kstest_jax(
    x1: ArrayLike, x2: ArrayLike, *, permutations: int | None = None, rng: int | None = None
) -> tuple[np.floating, np.floating]:
    """Kolmogorov-Smirnov test on two samples of any number of dimensions, on a jax device.

    The statistic is the one of :func:`ndtest.ksnd.ks2d2s` in any number of dimensions: at
    every point of each sample the space is cut into the 2^d orthants and the fractions of
    both samples in each orthant are compared. The points are compared through their ranks
    along every dimension, which are computed on the host in double precision, so in two
    dimensions the statistic equals the one of the Fortran kernel.

    Parameters
    ----------
    x1, x2 : array_like, shape (n1, d) and (n2, d)
        Data of the two samples: points of d dimensions. The two samples may have
        different sizes.
    permutations : None or int
        Number of random relabellings of the pooled sample that estimate the p-value, as in
        :func:`ndtest.ksnd.ks2d2s`. If None, the analytic approximation is used, which
        exists for two dimensions only.
    rng : `numpy.random.Generator`, optional
        Pseudorandom number generator for the relabellings, as `numpy.random.default_rng`
        takes one: a seed or a generator.

    Returns
    -------
    D : float
        KS statistic.
    p : float
        Two-tailed p-value.

    Notes
    -----
    The counts are whole numbers below 2^24 in float32 and the numerators are int32, so the
    comparison of the relabellings with the observed statistic is exact while the product
    n1 * n2 stays below 2^31. The comparisons of the pooled points do not depend on the
    relabellings: the device builds the indicator matrices of a block of origins once and
    obtains the counts of every relabelling as one matrix product with the labels.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of dimensions differ, a sample is
        empty or holds a value that is not finite, or `permutations` is None for a number
        of dimensions other than two.
    """
    x1, x2 = _as_samples(x1, x2)
    n1, n2 = len(x1), len(x2)
    labels = _split_labels(n1, n2, permutations, rng)
    ranks = jnp.asarray(_ranks(x1, x2), dtype=jnp.float32)
    numerators = _numerators(ranks, jnp.asarray(labels.T, dtype=jnp.float32), n1)
    total = np.asarray(numerators[0], dtype=np.int64) + np.asarray(numerators[1], dtype=np.int64)
    D = np.float64(total[0] / (2 * n1 * n2))
    if permutations is None:
        if x1.shape[1] != 2:
            raise ValueError(
                "the analytic approximation of the p-value exists for two dimensions only; "
                "give a number of permutations"
            )
        return D, _analytic_p_value(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1], D)
    count = np.sum(total[1:] >= total[0])
    return D, np.float64((1 + count) / (1 + permutations))


def _exact_dot(a: jax.Array, b: jax.Array) -> jax.Array:
    """`a @ b` of 0/1 matrices as exact whole numbers: the precision is pinned, so a device
    with a reduced-precision default (TF32) does not round the sums."""
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), precision="highest")


@partial(jax.jit, static_argnames=("n1",))
def _numerators(ranks: jax.Array, labels: jax.Array, n1: int) -> jax.Array:
    """For every column of `labels`, the statistic of that split as a whole number over
    n1 * n2, in the two maxima that `avgmaxdist` averages: an array of shape (2, columns).

    `ranks` holds the dense rank of every pooled point along every dimension, (n, d), and
    column c of `labels` is 1 where the pooled point lies in the first sample of split c,
    (n, columns). Row 0 maximizes over the origins of the first sample and row 1 over the
    origins of the second sample.
    """
    n, dims = ranks.shape
    columns = labels.shape[1]
    n2 = n - n1
    block = min(1024, max(1, _BLOCK_ENTRIES // (n * (2**dims - 1))), n)
    # the last column of the product counts the points of both samples in a region
    both = jnp.concatenate([labels, jnp.ones((n, 1), labels.dtype)], axis=1)
    constant = jnp.concatenate(
        [jnp.full((columns,), n1, labels.dtype), jnp.full((1,), n, labels.dtype)]
    )

    def one_block(i: jax.Array) -> jax.Array:
        start = jnp.minimum(i * block, n - block)
        rows = jax.lax.dynamic_slice(ranks, (start, 0), (block, dims))
        own = jax.lax.dynamic_slice(labels, (start, 0), (block, columns)).astype(jnp.int32)
        below = ranks[None, :, :] <= rows[:, None, :]
        # corner[mask]: the points of each sample with a rank at most the origin's along
        # every dimension of the mask; the empty mask holds every point
        indicators: dict[int, jax.Array] = {}
        corner = [jnp.broadcast_to(constant, (block, columns + 1))]
        for mask in range(1, 2**dims):
            lowest = mask & -mask
            member = below[:, :, lowest.bit_length() - 1].astype(labels.dtype)
            indicator = member if mask == lowest else indicators[mask ^ lowest] * member
            indicators[mask] = indicator
            corner.append(_exact_dot(indicator, both))
        counts = jnp.stack(corner, axis=1).astype(jnp.int32)

        # orthant[:, mask]: the points with a rank at most the origin's along the dimensions
        # of the mask and above it along the others; the full mask is the orthant that holds
        # the origin itself
        orthant = counts
        for bit_position in range(dims):
            folded = orthant.reshape(block, -1, 2, 2**bit_position, columns + 1)
            low = folded[:, :, 0] - folded[:, :, 1]
            orthant = jnp.concatenate([low[:, :, None], folded[:, :, 1:]], axis=2)
            orthant = orthant.reshape(counts.shape)

        first = orthant[:, :, :columns]
        second = orthant[:, :, columns:] - first
        count_own = own[:, None] * first + (1 - own[:, None]) * second
        count_other = first + second - count_own
        n_own = (n2 + own * (n1 - n2))[:, None, :]
        n_other = n - n_own
        difference = count_own * n_other - count_other * n_own
        # the orthant of the origin carries the 1 / n term of its own sample on both sides;
        # the other orthants carry it on the side of the sample of the origin only
        at_origin = (jnp.arange(2**dims) == 2**dims - 1)[None, :, None]
        above = difference + jnp.where(at_origin, 0, n_other)
        under = -difference + jnp.where(at_origin, n_other, 0)
        best = jnp.maximum(jnp.max(above, axis=1), jnp.max(under, axis=1))
        return jnp.stack([jnp.max(own * best, axis=0), jnp.max((1 - own) * best, axis=0)])

    blocks = -(-n // block)
    return jnp.max(jax.lax.map(one_block, jnp.arange(blocks)), axis=0)
