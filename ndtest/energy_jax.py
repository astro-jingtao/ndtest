"""Energy test of two samples of any number of dimensions, on a jax device.

:func:`energynd2s_jax` is the test of :func:`ndtest.energy.energynd2s` on a device;
:func:`energy_distance_jax` is its statistic. Both compute in float32 unless jax's 64-bit
mode is on and the inputs are float64.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ndtest.energy import (
    _assemble_pvalue,
    _resolve_scale,
    _warn_if_flag_cannot_fire,
)
from ndtest.permutation import _fresh_seed

__all__ = ["energy_distance_jax", "energynd2s_jax"]


def _exact_dot(a: jax.Array, b: jax.Array) -> jax.Array:
    """``a @ b`` at the full precision of the arrays' dtype. The default for a float32
    product is reduced on some devices, which would round every sum."""
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def _jax_cdist_sq(x: jax.Array, y: jax.Array) -> jax.Array:
    """Pairwise squared Euclidean distances between rows of ``x`` and ``y``.

    The squared norms identity ``||x||^2 + ||y||^2 - 2 x.y`` cancels catastrophically in
    float32 for near-coincident points, so the coordinate differences are taken directly.
    The result has the dtype of the inputs; float64 needs jax's 64-bit mode.
    """
    return jnp.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)


def _jax_cdist(x: jax.Array, y: jax.Array) -> jax.Array:
    """Pairwise Euclidean distances between rows of ``x`` and rows of ``y``."""
    return jnp.sqrt(jnp.maximum(_jax_cdist_sq(x, y), 0.0))


def energy_distance_jax(x1: jax.Array, x2: jax.Array) -> jax.Array:
    """V-statistic energy distance ``2 E||x1 - x2|| - E||x1 - x1'|| - E||x2 - x2'||`` between
    samples ``x1`` of shape ``(N, D)`` and ``x2`` of shape ``(M, D)``, the statistic of
    :func:`ndtest.energy.energynd2s`.

    The zero distances on the diagonal make a gradient with respect to the sample values
    infinite: the statistic is for a test, not for a fit.
    """
    if x1.shape[1:] != x2.shape[1:]:
        raise ValueError(
            f"x1 and x2 must have the same feature shape, not {x1.shape} and {x2.shape}"
        )
    d_xx = _jax_cdist(x1, x1)
    d_yy = _jax_cdist(x2, x2)
    d_xy = _jax_cdist(x1, x2)
    return 2.0 * jnp.mean(d_xy) - jnp.mean(d_xx) - jnp.mean(d_yy)


@partial(jax.jit, static_argnames=("batch_size",))
def _energy_test_jax_kernel(
    x1: jax.Array, x2: jax.Array, masks: jax.Array, batch_size: int | None
) -> jax.Array:
    """Observed statistic and the two tail counts of :func:`energynd2s_jax` in one jitted
    call: compiled once per sample shapes, number of relabellings and ``batch_size``."""
    z = jnp.concatenate([x1, x2], axis=0)
    eye_masks = jnp.concatenate(
        [_split_masks(x1.shape[0], z.shape[0], z.dtype)[None], masks], axis=0
    )
    if batch_size is None:
        d = _jax_cdist(z, z)
        left, total = _exact_dot(eye_masks, d), jnp.sum(d)
    else:
        left, total = _masked_energy_stats_blocked(z, eye_masks, batch_size)
    stats = _energy_stats_from_left(left, eye_masks, total, x1.shape[0])
    count_ge = jnp.sum(stats[1:] >= stats[0])
    count_le = jnp.sum(stats[1:] <= stats[0])
    return jnp.stack([stats[0], count_ge, count_le])


def _as_jax_float(a: ArrayLike) -> jax.Array:
    """``a`` as a jax array in its own floating dtype: a float input keeps its
    precision (float64 stays float64 under jax's 64-bit mode), anything else
    becomes jax's default float."""
    arr = jnp.asarray(a)
    return arr if jnp.issubdtype(arr.dtype, jnp.floating) else arr.astype(jnp.array(0.0).dtype)


def _split_masks(nx: int, n: int, dtype: jax.dtypes.DTypeLike) -> jax.Array:
    """The membership mask of the observed split: 1 for the first ``nx`` of
    the ``n`` pooled points, 0 for the rest."""
    return jnp.concatenate([jnp.ones(nx, dtype=dtype), jnp.zeros(n - nx, dtype=dtype)])


def _relabelling_masks(n: int, nx: int, count: int, seed: int) -> jax.Array:
    """Membership masks of ``count`` random relabellings of a pooled sample of ``n`` points,
    drawn on the device with `jax.random` from `seed`: an array of shape ``(count, n)`` whose
    row is 1 where the relabelling puts the point into the first sample, which has ``nx``
    points."""
    keys = jax.random.split(jax.random.PRNGKey(seed), count)
    relabellings = jax.vmap(lambda key: jax.random.permutation(key, n))(keys)
    return (relabellings < nx).astype(jnp.float32)


def _energy_stats_from_left(
    left: jax.Array, eye_masks: jax.Array, total: jax.Array, nx: int
) -> jax.Array:
    """Energy distances of the splits in ``eye_masks`` from their masked
    quadratic forms ``left = eye_masks @ d`` with the pooled distance matrix
    ``d`` and its total ``sum d``: ``S_ab = sum_ij a_i d_ij b_j`` gives the
    within and between sums of every split at once, never by re-indexing
    the matrix."""
    n = eye_masks.shape[1]
    ny = n - nx
    s_xx = jnp.sum(left * eye_masks, axis=1)
    s_xy = jnp.sum(left * (1.0 - eye_masks), axis=1)
    s_yy = total - s_xx - 2 * s_xy
    return 2 * s_xy / (nx * ny) - s_xx / nx**2 - s_yy / ny**2


def _check_batch_size(batch_size: int | None) -> int | None:
    """``batch_size`` as a positive python int, or None for the whole-matrix
    path."""
    if batch_size is None:
        return None
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int or None, not {batch_size!r}")
    return int(batch_size)


def _pad_rows(z: jax.Array, batch_size: int) -> tuple[jax.Array, jax.Array, int, int]:
    """``z`` extended to a whole number of blocks of rows — of
    ``batch_size`` each, or of all the rows when ``batch_size`` is larger —
    by repeating its first row; with the validity mask of the padded rows (1
    for a real point, 0 for padding), the block size and the block count.
    Every slab touching a padded point is zeroed, so the padding changes no
    sum."""
    n = z.shape[0]
    b = min(batch_size, n)
    n_blocks = -(-n // b)
    pad = n_blocks * b - n
    z_padded = jnp.concatenate([z, jnp.repeat(z[:1], pad, axis=0)], axis=0) if pad else z
    return z_padded, (jnp.arange(n_blocks * b) < n).astype(z.dtype), b, n_blocks


def _pad_cols(masks: jax.Array, n_padded: int) -> jax.Array:
    """``masks`` ``(P, n)`` extended with zero columns to the padded pooled
    size, so the block products line up with the padded slabs."""
    pad = n_padded - masks.shape[1]
    return jnp.pad(masks, ((0, 0), (0, pad))) if pad else masks


def _blocked_slab(
    i: jax.Array, z_padded: jax.Array, valid: jax.Array, b: int
) -> tuple[jax.Array, jax.Array]:
    """Row block ``i`` of the pooled distance matrix as a ``(b, n_padded)``
    slab, zeroed where either point is padding, and the validity mask of
    its rows."""
    z_i = jax.lax.dynamic_slice(z_padded, (i * b, 0), (b, z_padded.shape[1]))
    valid_i = jax.lax.dynamic_slice(valid, (i * b,), (b,))
    return _jax_cdist(z_i, z_padded) * valid[None, :] * valid_i[:, None], valid_i


def _masked_energy_stats_blocked(
    z: jax.Array, eye_masks: jax.Array, batch_size: int
) -> tuple[jax.Array, jax.Array]:
    """The masked quadratic form ``eye_masks @ d`` without the whole distance matrix: it is
    accumulated over row blocks of ``batch_size`` pooled points (one ``(1 + P, b) @ (b, n)``
    product per block, the same ``n^2 (1 + P)`` work as whole), holding one slab at a time.
    Returns the accumulated ``left`` ``(1 + P, n)`` and the total ``sum d``."""
    z_padded, valid, b, n_blocks = _pad_rows(z, batch_size)
    eye_padded = _pad_cols(eye_masks, z_padded.shape[0])

    def block(left: jax.Array, i: jax.Array) -> tuple[jax.Array, jax.Array]:
        d_ij, _ = _blocked_slab(i, z_padded, valid, b)
        eye_i = jax.lax.dynamic_slice(eye_padded, (0, i * b), (eye_padded.shape[0], b))
        return left + _exact_dot(eye_i, d_ij), jnp.sum(d_ij)

    left, totals = jax.lax.scan(block, jnp.zeros_like(eye_padded), jnp.arange(n_blocks))
    return left[:, : eye_masks.shape[1]], jnp.sum(totals)


def energynd2s_jax(
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    permutations: int = 200,
    seed: int | None = None,
    scale: ArrayLike | None = None,
    two_tailed: bool = False,
    alpha: float = 0.05,
    batch_size: int | None = None,
) -> tuple[float, float] | tuple[float, float, bool]:
    """Two-sample permutation test on the energy distance, on a jax device.

    The statistic, the scaling and the two-tailed ``overfit`` flag are those of
    :func:`ndtest.energy.energynd2s`. The relabellings are drawn on the device with
    `jax.random` from `seed`, so the same seed does not give the p-value of the CPU test. The
    whole pooled distance matrix is held on the device unless `batch_size` is given.

    Parameters
    ----------
    x1, x2 : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``.
    permutations : int, default=200
        Number of random relabellings of the pooled sample that estimate the p-value; the
        p-value is a multiple of ``1 / (1 + permutations)`` and is never 0.
    seed : int or None, optional
        Seed of the relabellings, a non-negative integer below `2^32 - 1`. None draws a fresh
        seed.
    scale : array_like, {'unit_variance'}, or None, optional
        Per-feature multipliers ``(D,)`` applied before the distances, or ``'unit_variance'``,
        as in :func:`ndtest.energy.energynd2s`.
    two_tailed : bool, default=False
        Return the two-tailed p-value and the lower-tail ``overfit`` flag.
    alpha : float, default=0.05
        Lower-tail level for ``overfit`` (two-tailed mode; warns if
        ``permutations < 1 / alpha - 1``).
    batch_size : int or None, optional
        Size of the row blocks in which the pooled distance matrix is accumulated instead
        of being held whole on the device.

    Returns
    -------
    test_stat : float
        Energy distance between ``x1`` and ``x2``.
    p_value : float
        One-tailed or two-tailed permutation p-value.
    overfit : bool, optional
        Returned only when ``two_tailed=True``.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of features differ, a sample holds
        a value that is not finite, `scale` or `batch_size` is invalid, or ``two_tailed=True``
        and ``alpha`` is outside ``(0, 1)``.
    """
    if two_tailed and not 0 < alpha < 1:
        raise ValueError(f"alpha must be strictly between 0 and 1, not {alpha}")
    if two_tailed:
        _warn_if_flag_cannot_fire(permutations, alpha)
    x1 = _as_jax_float(x1)
    x2 = _as_jax_float(x2)
    if x1.ndim < 2 or x2.ndim < 2:
        raise ValueError(f"x1 and x2 must be at least 2D (N, D), not {x1.shape} and {x2.shape}")
    if x1.shape[1:] != x2.shape[1:]:
        raise ValueError(
            f"x1 and x2 must have the same feature shape, not {x1.shape} and {x2.shape}"
        )
    if not (np.all(np.isfinite(np.asarray(x1))) and np.all(np.isfinite(np.asarray(x2)))):
        raise ValueError("Input contains NaN or Inf")
    scale = _resolve_scale(scale, np.asarray(x1), np.asarray(x2))
    if scale is not None:
        scale = jnp.asarray(scale, dtype=x1.dtype)
        x1 = x1 * scale
        x2 = x2 * scale
    batch_size = _check_batch_size(batch_size)
    if seed is None:
        seed = _fresh_seed()
    masks = _relabelling_masks(x1.shape[0] + x2.shape[0], x1.shape[0], permutations, seed)
    test_stat, count_ge, count_le = _energy_test_jax_kernel(
        x1, x2, masks.astype(x1.dtype), batch_size
    )
    return _assemble_pvalue(
        test_stat,
        int(count_ge),
        int(count_le),
        permutations=permutations,
        two_tailed=two_tailed,
        alpha=alpha,
    )
