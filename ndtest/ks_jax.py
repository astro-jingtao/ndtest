"""Kolmogorov-Smirnov test of two samples of any number of dimensions on a jax device."""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ndtest.ks import (
    _analytic_p_value,
    _as_samples,
    _kstwo_p_value,
    _ranks,
)
from ndtest.permutation import (
    _assemble_pvalue,
    _check_optional_nonnegative_int,
    _check_optional_positive_int,
    _check_positive_int,
    _fresh_seed,
)
from ndtest.permutation_jax import _is_cpu, _key_argument, _permutation_rows, _xla_relabel_rows

__all__ = ["ksnd2s_jax"]

# The indicator matrices of a block of origins together hold at most this many bytes of
# float32 entries, so the memory of a block does not grow with the sample. A block of few
# rows makes the matrix products narrow, which costs time on a CPU: at 10,000 points per
# sample in two dimensions, 52 rows take five times the time of 838.
_INDICATOR_BYTES = 2**29
_MAX_BLOCK_ROWS = 1024
# The numerators of the statistic are int32 while they stay below this bound
_INT32_LIMIT = 2**31


def _reduced_sizes(n1: int, n2: int) -> tuple[int, int, bool]:
    """The sizes that the terms of the statistic are formed over, and whether their numerators
    outgrow int32.

    A term is |c1 n2 - c2 n1| over n1 n2, with c1 and c2 any count up to n1 and n2, so its
    numerators reach n1 n2. Below `_INT32_LIMIT` the product is that bound and the sizes come
    back as given. From the limit on they come back divided by their greatest common divisor g,
    which divides every numerator by the same g and leaves the comparison of the splits
    unchanged: the terms are then whole numbers over n1 n2 / g, so two samples of one size keep
    int32 at every size, and two sizes without a common factor lose it at the limit, 46,341
    points per sample, where int64 takes over.
    """
    n1n2 = n1 * n2
    if n1n2 < _INT32_LIMIT:
        return n1, n2, False
    divisor = math.gcd(n1, n2)
    return n1 // divisor, n2 // divisor, n1n2 // divisor >= _INT32_LIMIT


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


def ksnd2s_jax(
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    permutations: int | None = 200,
    seed: int | None = None,
    indicator_bytes: int = _INDICATOR_BYTES,
    count_entries: int | None = None,
    max_block_rows: int | None = _MAX_BLOCK_ROWS,
) -> tuple[np.floating, np.floating, np.floating | None]:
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
        Number of random relabellings of the pooled sample that estimate the two p-values,
        as in :func:`ndtest.ks.ksnd2s`. None takes the analytic p-value instead, as
        :func:`ndtest.ks.ksnd2s` computes it on the host: the approximation of Press et al.
        (2007) in two dimensions and the survival function of the classic statistic at the
        effective sample size in one dimension, with no lower tail; `p_lower` is then None.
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

    Returns
    -------
    D : float
        KS statistic.
    p_upper : float
        The p-value of the upper tail: the probability, under the null hypothesis, of a
        statistic at least as large as `D`.
    p_lower : float or None
        The p-value of the lower tail: the probability, under the null hypothesis, of a
        statistic at most as large as `D`. None with `permutations=None`, whose analytic
        p-value has no lower tail.

    Notes
    -----
    The counts are whole numbers below 2^24 in float32, so the comparison of the relabellings
    with the observed statistic is exact. The numerators are int32 while n1 n2 divided by the
    greatest common divisor of n1 and n2 stays below 2^31, at every size for two samples of
    one size. Beyond, they are int64, which the device has under jax's 64-bit mode only
    (`jax.config.update("jax_enable_x64", True)` before the first call): without it a call of
    such sizes raises `ValueError` instead of returning a wrong statistic. The variant of
    int64 is compiled only where it is needed. The comparisons of the pooled points do not
    depend on the relabellings: the device builds the indicator matrices of a block of origins
    once and obtains the counts of every relabelling as one matrix product with the labels.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of dimensions differ, a sample is
        empty or holds a value that is not finite, `permutations` is None for a number
        of dimensions other than one and two or is negative, not an integer or a boolean,
        `indicator_bytes` is None, or any of `indicator_bytes`, `count_entries`,
        `max_block_rows` is not a positive integer. Also when n1 n2 over the greatest
        common divisor of n1 and n2 is at least 2^31 and jax's 64-bit mode is off, which
        the int64 numerators of such sizes need.
    """
    permutations = _check_optional_nonnegative_int("permutations", permutations)
    indicator_bytes = _check_positive_int("indicator_bytes", indicator_bytes)
    count_entries = _check_optional_positive_int("count_entries", count_entries)
    max_block_rows = _check_optional_positive_int("max_block_rows", max_block_rows)
    x1, x2 = _as_samples(x1, x2)
    n1, n2 = len(x1), len(x2)
    if permutations is None and x1.shape[1] not in (1, 2):
        raise ValueError(
            "the analytic p-value exists in one and two dimensions only; "
            "give a number of permutations"
        )
    ranks = jnp.asarray(_ranks(x1, x2), dtype=jnp.float32)
    block = _jax_block_rows(
        n1 + n2,
        x1.shape[1],
        1 + (permutations or 0),
        indicator_bytes=indicator_bytes,
        count_entries=count_entries,
        max_block_rows=max_block_rows,
    )
    if permutations:
        seed = _fresh_seed() if seed is None else seed
        if _is_cpu(ranks):
            key = jax.random.PRNGKey(seed)
            labels = jnp.asarray(_split_labels(n1, n1 + n2, permutations, key).T, dtype=jnp.float32)
            numerators = _numerators(ranks, labels, n1, block)
        else:
            numerators = _drawn_numerators(ranks, _key_argument(seed), n1, permutations, block)
    else:
        observed = jnp.asarray((np.arange(n1 + n2) < n1)[:, None], dtype=jnp.float32)
        numerators = _numerators(ranks, observed, n1, block)
    numerators = np.asarray(numerators, dtype=np.int64)
    total = numerators[0] + numerators[1]
    # the numerators are whole numbers over n1 n2, or over that product divided by the common
    # factor of the sizes where it reached int32
    _, n2_reduced, _ = _reduced_sizes(n1, n2)
    D = np.float64(total[0] / (2 * n1 * n2_reduced))
    if permutations is None:
        if x1.shape[1] == 1:
            return D, _kstwo_p_value(n1, n2, D), None
        return D, _analytic_p_value(x1[:, 0], x1[:, 1], x2[:, 0], x2[:, 1], D), None
    stat, p_upper, p_lower = _assemble_pvalue(
        D,
        int(np.sum(total[1:] >= total[0])),
        int(np.sum(total[1:] <= total[0])),
        permutations=permutations,
    )
    return np.float64(stat), np.float64(p_upper), np.float64(p_lower)


def _split_labels(n1: int, n: int, permutations: int, key: jax.Array) -> jax.Array:
    """Row 0 is the observed split of the pooled sample, True for its first n1 points; the
    next `permutations` rows are random relabellings with n1 True entries each, drawn on
    the device with `jax.random` from `key`: a boolean array of shape (1 + permutations, n).
    The CPU device takes this path; the other devices draw the relabellings inside
    :func:`_drawn_numerators`.
    """
    observed = jnp.arange(n) < n1
    relabellings = _permutation_rows(key, permutations, n)
    return jnp.concatenate([observed[None], relabellings < n1])


def _exact_dot(a: jax.Array, b: jax.Array) -> jax.Array:
    """`a @ b` of 0/1 matrices as exact whole numbers: the precision is pinned, so a device
    with a reduced-precision default (TF32) does not round the sums."""
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), precision="highest")


@partial(jax.jit, static_argnames=("n1", "block"))
def _numerators(ranks: jax.Array, labels: jax.Array, n1: int, block: int) -> jax.Array:
    """The numerators of :func:`_numerators_of_labels` for labels drawn on the host, as the
    CPU device draws them, or for the observed split alone: one jitted call."""
    return _numerators_of_labels(ranks, labels, n1, block)


@partial(jax.jit, static_argnames=("n1", "permutations", "block"))
def _drawn_numerators(
    ranks: jax.Array, seed: jax.Array, n1: int, permutations: int, block: int
) -> jax.Array:
    """The numerators of :func:`_numerators_of_labels` for the observed split and
    `permutations` relabellings drawn inside the call, from the key of `seed` (the uint32
    array of :func:`ndtest.permutation_jax._key_argument`) through
    :func:`ndtest.permutation_jax._xla_relabel_rows`: on a device where every eager operation
    costs a host dispatch, the draw and the counts are one dispatch, and the key is built on
    the device from the seed. The rows are those of the CPU device from the same seed."""
    n = ranks.shape[0]
    relabellings = _xla_relabel_rows(jax.random.PRNGKey(seed), permutations, n)
    labels = jnp.concatenate([(jnp.arange(n) < n1)[None], relabellings < n1]).T.astype(jnp.float32)
    return _numerators_of_labels(ranks, labels, n1, block)


def _numerators_of_labels(ranks: jax.Array, labels: jax.Array, n1: int, block: int) -> jax.Array:
    """For every column of `labels`, the statistic of that split as a whole number over
    n1 * n2, in the two maxima that `avgmaxdist` averages: an array of shape (2, columns).

    `ranks` holds the dense rank of every pooled point along every dimension, (n, d), and
    column c of `labels` is 1 where the pooled point lies in the first sample of split c,
    (n, columns). Row 0 maximizes over the origins of the first sample and row 1 over the
    origins of the second sample. The sizes enter the terms divided by their common factor
    where their product reached int32 (:func:`_reduced_sizes`), which divides every numerator
    by it; in int64 where the numerators outgrow int32 even then, which needs jax's 64-bit
    mode and is refused without it.
    """
    n, dims = ranks.shape
    columns = labels.shape[1]
    n1_reduced, n2_reduced, wide = _reduced_sizes(n1, n - n1)
    if wide and not jax.config.jax_enable_x64:
        raise ValueError(
            f"the numerators of the statistic outgrow int32 for samples of {n1} and {n - n1} "
            "points: their product over their greatest common divisor is at least 2^31. The "
            "int64 of the device needs jax's 64-bit mode "
            "(jax.config.update('jax_enable_x64', True) before the first call); or test "
            "samples whose sizes share a common factor, or use ksnd2s on the CPU"
        )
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
        n_own = (n2_reduced + own * (n1_reduced - n2_reduced))[:, None, :]
        n_other = n1_reduced + n2_reduced - n_own
        if wide:
            count_own, count_other = count_own.astype(jnp.int64), count_other.astype(jnp.int64)
            n_own, n_other = n_own.astype(jnp.int64), n_other.astype(jnp.int64)
        # the term of an orthant is |count_own * n_other - count_other * n_own| over n1 n2
        # divided by the common factor of the sizes: the absolute difference of the fractions
        # of the two samples, the origin counted in the orthant of the full mask, where it lies
        best = jnp.max(jnp.abs(count_own * n_other - count_other * n_own), axis=1)
        return jnp.stack([jnp.max(own * best, axis=0), jnp.max((1 - own) * best, axis=0)])

    blocks = -(-n // block)
    return jnp.max(jax.lax.map(one_block, jnp.arange(blocks)), axis=0)
