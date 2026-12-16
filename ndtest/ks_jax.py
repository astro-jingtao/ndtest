"""Kolmogorov-Smirnov test of two samples of any number of dimensions on a jax device."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ndtest.ks import (
    _analytic_p_value,
    _as_samples,
    _ranks,
)
from ndtest.permutation import (
    _assemble_pvalue,
    _check_optional_nonnegative_int,
    _check_optional_positive_int,
    _check_positive_int,
    _fresh_seed,
    _warn_if_flag_cannot_fire,
)
from ndtest.permutation_jax import _permutation_rows

__all__ = ["ksnd2s_jax"]

# The indicator matrices of a block of origins together hold at most this many bytes of
# float32 entries, so the memory of a block does not grow with the sample. A block of few
# rows makes the matrix products narrow, which costs time on a CPU: at 10,000 points per
# sample in two dimensions, 52 rows take five times the time of 838.
_INDICATOR_BYTES = 2**29
_MAX_BLOCK_ROWS = 1024


def _jax_block_rows(
    n: int,
    dims: int,
    columns: int,
    *,
    indicator_bytes: int = _INDICATOR_BYTES,
    count_entries: int | None = None,
    max_block_rows: int | None = _MAX_BLOCK_ROWS,
) -> int:
    """The number of origins of one device block in :func:`ksnd2s_jax`."""
    orthants = 2**dims
    limit = max(1, indicator_bytes // 4) // (n * (orthants - 1))
    if count_entries is not None:
        limit = min(limit, count_entries // (orthants * (columns + 1)))
    rows = min(max(1, limit), n)
    if max_block_rows is not None:
        rows = min(rows, max_block_rows)
    return rows


def ksnd2s_jax(  # noqa: PLR0913 - the options are those of the test; a grouping would change the call
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    permutations: int | None = 200,
    seed: int | None = None,
    indicator_bytes: int = _INDICATOR_BYTES,
    count_entries: int | None = None,
    max_block_rows: int | None = _MAX_BLOCK_ROWS,
    two_tailed: bool = False,
    alpha: float = 0.05,
) -> tuple[np.floating, np.floating] | tuple[np.floating, np.floating, bool]:
    """Kolmogorov-Smirnov test on two samples of any number of dimensions, on a jax device.

    The statistic is the one of :func:`ndtest.ks.ksnd2s` in any number of dimensions: at
    every point of each sample the space is cut into the 2^d orthants and the fractions of
    both samples in each orthant are compared. The points are compared through their ranks
    along every dimension, which are computed on the host in double precision, so in two
    dimensions the statistic equals the one of the Fortran kernel.

    Parameters
    ----------
    x1, x2 : array_like, shape (n1, d) and (n2, d)
        Data of the two samples: points of d dimensions. The two samples may have
        different sizes.
    permutations : int or None, default=200
        Number of random relabellings of the pooled sample that estimate the p-value, as in
        :func:`ndtest.ks.ksnd2s`. None takes the analytic approximation instead, which
        exists for two dimensions only and has no lower tail, so it takes no `two_tailed`.
    seed : int or None, optional
        Seed of the relabellings, a non-negative integer below `2^32 - 1`. The relabellings
        are the ranks of random keys that `jax.random` draws for it, so the same seed does
        not give the relabellings of the CPU tests. None draws a fresh seed.
    indicator_bytes : int, optional
        Byte budget for the float32 indicator matrices of one device block. The default is
        `512 MiB` (`2^29` bytes, `2^27` float32 entries).
    count_entries : int or None, optional
        Maximum number of entries in the int32 orthant-count tensor of one device block.
        None, the default, applies no count-entry cap beyond `indicator_bytes` and
        `max_block_rows`.
    max_block_rows : int or None, optional
        Hard upper bound on the number of origins per device block. Defaults to `1024`; None
        removes the row cap so `indicator_bytes`, `count_entries` and the pooled size decide the
        block height alone.
    two_tailed : bool, default=False
        Return the two-tailed p-value and the lower-tail `overfit` flag, as
        :func:`ndtest.ks.ksnd2s` and :func:`ndtest.energy.energynd2s_jax` do: the p-value
        doubles the smaller of the two tails of the permutation null, and `overfit` reports an
        observed statistic in the lower tail at level `alpha`. Refused with
        `permutations=None`.
    alpha : float, default=0.05
        Lower-tail level for `overfit` (two-tailed mode; with a permutation count, warns if
        `permutations < 1 / alpha - 1`).

    Returns
    -------
    D : float
        KS statistic.
    p : float
        The p-value of the upper tail: the probability, under the null hypothesis, of a
        statistic at least as large as `D`; with `two_tailed=True` twice the smaller of the two
        tails, capped at 1.
    overfit : bool, optional
        Returned only when `two_tailed=True`.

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
        empty or holds a value that is not finite, `permutations` is None for a number
        of dimensions other than two or is negative, not an integer or a boolean,
        `indicator_bytes` is None, any of `indicator_bytes`, `count_entries`, `max_block_rows`
        is not a positive integer, or `two_tailed=True` with `alpha` outside `(0, 1)` or
        with `permutations=None`.
    """
    permutations = _check_optional_nonnegative_int("permutations", permutations)
    if two_tailed and not 0 < alpha < 1:
        raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
    if permutations is None and two_tailed:
        raise ValueError(
            "two_tailed=True needs the permutation p-value: the analytic approximation has no "
            "lower tail; give a number of permutations"
        )
    indicator_bytes = _check_positive_int("indicator_bytes", indicator_bytes)
    count_entries = _check_optional_positive_int("count_entries", count_entries)
    max_block_rows = _check_optional_positive_int("max_block_rows", max_block_rows)
    x1, x2 = _as_samples(x1, x2)
    n1, n2 = len(x1), len(x2)
    if permutations is None and x1.shape[1] != 2:
        raise ValueError(
            "the analytic approximation of the p-value exists for two dimensions only; "
            "give a number of permutations"
        )
    labels = jnp.asarray(_split_labels(n1, n1 + n2, permutations, seed).T, dtype=jnp.float32)
    ranks = jnp.asarray(_ranks(x1, x2), dtype=jnp.float32)
    block = _jax_block_rows(
        n1 + n2,
        x1.shape[1],
        labels.shape[1],
        indicator_bytes=indicator_bytes,
        count_entries=count_entries,
        max_block_rows=max_block_rows,
    )
    numerators = np.asarray(_numerators(ranks, labels, n1, block), dtype=np.int64)
    total = numerators[0] + numerators[1]
    D = np.float64(total[0] / (2 * n1 * n2))
    if permutations is None:
        return D, _analytic_p_value(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1], D)
    if two_tailed:
        _warn_if_flag_cannot_fire(permutations, alpha)
    stat, p, *flag = _assemble_pvalue(
        D,
        int(np.sum(total[1:] >= total[0])),
        int(np.sum(total[1:] <= total[0])),
        permutations=permutations,
        two_tailed=two_tailed,
        alpha=alpha,
    )
    return (np.float64(stat), np.float64(p), *flag)


def _split_labels(n1: int, n: int, permutations: int | None, seed: int | None) -> jax.Array:
    """Row 0 is the observed split of the pooled sample, True for its first n1 points; the
    next `permutations` rows are random relabellings with n1 True entries each, drawn on
    the device with `jax.random` from `seed`: a boolean array of shape (1 + permutations, n).
    """
    observed = jnp.arange(n) < n1
    if not permutations:
        return observed[None]
    if seed is None:
        seed = _fresh_seed()
    relabellings = _permutation_rows(jax.random.PRNGKey(seed), permutations, n)
    return jnp.concatenate([observed[None], relabellings < n1])


def _exact_dot(a: jax.Array, b: jax.Array) -> jax.Array:
    """`a @ b` of 0/1 matrices as exact whole numbers: the precision is pinned, so a device
    with a reduced-precision default (TF32) does not round the sums."""
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), precision="highest")


@partial(jax.jit, static_argnames=("n1", "block"))
def _numerators(ranks: jax.Array, labels: jax.Array, n1: int, block: int) -> jax.Array:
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
        # the term of an orthant is |count_own * n_other - count_other * n_own| over n1 * n2: the
        # absolute difference of the fractions of the two samples, the origin counted in the
        # orthant of the full mask, where it lies
        best = jnp.max(jnp.abs(count_own * n_other - count_other * n_own), axis=1)
        return jnp.stack([jnp.max(own * best, axis=0), jnp.max((1 - own) * best, axis=0)])

    blocks = -(-n // block)
    return jnp.max(jax.lax.map(one_block, jnp.arange(blocks)), axis=0)
