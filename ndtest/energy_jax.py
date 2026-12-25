"""Energy test of two samples of any number of dimensions, on a jax device.

:func:`energynd2s_jax` is the test of :func:`ndtest.energy.energynd2s` on a device, with
its permutation p-value, its closed-form p-value and its chunked estimation;
:func:`energy_distance_jax` is its statistic. Both compute in float32 unless jax's 64-bit
mode is on and the inputs are float64; :func:`normalize` centres and scales a pair of samples
into that dtype for samples whose units float32 cannot hold.
"""

from __future__ import annotations

from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from ndtest.energy import (
    _INVERSION_BYTES,
    _QF_WORK,
    DEFAULT_NULL_LAW,
    EnergyNull,
    _as_energy_samples,
    _assemble_energy_null,
    _check_law,
    _check_layout,
    _check_mode_budget,
    _check_quadratic_budgets,
    _check_relative_tolerance,
    _chunk_within_scales,
    _law_of_test,
    _NullSums,
    _resolve_scale,
)
from ndtest.permutation import (
    _assemble_pvalue,
    _check_optional_nonnegative_int,
    _fresh_seed,
)
from ndtest.permutation_jax import _is_cpu, _key_argument, _permutation_rows, _xla_relabel_rows

__all__ = ["energy_distance_jax", "energy_null_jax", "energynd2s_jax", "normalize"]


def normalize(x1: ArrayLike, x2: ArrayLike) -> tuple[np.ndarray, np.ndarray, float]:
    """Two samples centred and scaled for the float32 of a jax device, and the scale to undo.

    The tests on a jax device compute in float32 unless jax's 64-bit mode is on, and cast the
    samples as they are: a sample whose squared distances overflow float32 (above about
    1.8e19 per distance) gives an inf or a NaN, and a sample whose spread lies below the
    float32 spacing of its offset (0.25 days at a Julian day of 2.46 million) collapses to a
    few values. The test
    is right within the range of its dtype, as any float32 computation is, and the caller
    holds the units. This function prepares a pair of samples for it: the energy distance is
    the same under a common translation of the two samples and scales under a common
    scaling, so the pooled mean of every feature is subtracted and every coordinate is
    divided by a power of two that brings the largest absolute coordinate to 1 at most; the
    samples are then float32. Returns ``(x1, x2, scale)`` with float32 arrays of the shapes
    given, and the energy distance of the samples given equal to ``scale * energy_distance_jax(x1, x2)``
    up to the rounding of float32; the scaling by a power of two rounds nothing.

    Parameters
    ----------
    x1, x2 : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``, checked as
        :func:`ndtest.energy.energynd2s` checks them.

    Returns
    -------
    x1, x2 : numpy.ndarray, float32
        The samples centred on their pooled mean and scaled, of the shapes given.
    scale : float
        The positive power of two that the coordinates were divided by.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of features differ, a sample is empty
        or holds a value that is not finite, or every coordinate of the pooled sample equals
        its mean, a sample without spread, which has no scale.

    Examples
    --------
    Two samples in centimetres, 3.1e21 apart in one coordinate, overflow float32:

    >>> cm = 3.086e21
    >>> x1 = np.array([[0.0, 0.0], [1.0, 1.0]])
    >>> x2 = np.array([[cm, 2.0], [cm, 3.0]]) + 1.0
    >>> energy_distance_jax(x1, x2)
    Array(inf, dtype=float32)
    >>> a, b, scale = normalize(x1, x2)
    >>> scale, a.dtype
    (2.3611832414348226e+21, dtype('float32'))
    >>> float(energy_distance_jax(a, b)) * scale
    6.171999767626449e+21
    >>> energy_distance(x1, x2)
    6.172e+21

    See Also
    --------
    ndtest.energy_jax.energynd2s_jax : the test on a jax device.
    ndtest.energy.energy_distance : the statistic with numpy, in float64.
    """
    x1, x2 = _as_energy_samples(x1, x2)
    pooled = np.concatenate([x1, x2], axis=0)
    centre = pooled.mean(axis=0)
    largest = np.abs(pooled - centre).max()
    if largest == 0:
        raise ValueError("the pooled sample has no spread: there is no scale to bring it to 1")
    scale = float(2.0 ** math.ceil(math.log2(largest)))
    return (
        ((x1 - centre) / scale).astype(np.float32),
        ((x2 - centre) / scale).astype(np.float32),
        scale,
    )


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


def _as_jax_energy_samples(
    x1: ArrayLike, x2: ArrayLike, *, skip_check: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Validate two energy-test samples and convert them to 2D floating jax arrays, or with
    ``skip_check=True`` convert them alone. The checks run on the host, on the samples as
    numpy arrays, before the transfer to the device, so the entry points that call it are not
    traced by `jax.jit`; a sample that is already on the device is copied back for them, and
    with ``skip_check=True`` it reaches the kernels as it lies."""
    if not isinstance(skip_check, bool):
        raise TypeError(f"skip_check must be a bool, not {skip_check!r}")
    if skip_check:
        return _as_jax_float(x1), _as_jax_float(x2)
    x1, x2 = np.asarray(x1), np.asarray(x2)
    if x1.ndim != 2 or x2.ndim != 2:
        raise ValueError(f"x1 and x2 must be 2D (N, D), not {x1.shape} and {x2.shape}")
    if x1.shape[1:] != x2.shape[1:]:
        raise ValueError(
            f"x1 and x2 must have the same feature shape, not {x1.shape} and {x2.shape}"
        )
    if x1.shape[0] == 0 or x2.shape[0] == 0:
        raise ValueError("both samples must be non-empty")
    if not (np.all(np.isfinite(x1)) and np.all(np.isfinite(x2))):
        raise ValueError("Input contains NaN or Inf")
    # the two samples are transferred apart: one transfer of their concatenation would save
    # about 0.1 ms at 1,000 points on a Tesla V100, for a loop on host arrays, at the price of
    # a (z, nx) form of the whole-sample kernels beside their (x1, x2)
    return _as_jax_float(x1), _as_jax_float(x2)


def energy_distance_jax(x1: ArrayLike, x2: ArrayLike, *, skip_check: bool = False) -> jax.Array:
    """V-statistic energy distance ``2 E||x1 - x2|| - E||x1 - x1'|| - E||x2 - x2'||`` between
    samples ``x1`` of shape ``(N, D)`` and ``x2`` of shape ``(M, D)``, the statistic of
    :func:`ndtest.energy.energynd2s`.

    The zero distances on the diagonal make a gradient with respect to the sample values
    infinite: the statistic is for a test, not for a fit. It takes array-likes. By default
    the samples are checked on the host, which refuses values that are not finite with a
    `ValueError`, and the statistic is then computed in one jitted call; the function itself
    is not traced by `jax.jit`, because of the check. The check reads the samples on the
    host, so a sample that already lies on the device is copied back for it; with
    ``skip_check=True`` the samples reach the kernel as they are and a device-resident
    sample makes the call one dispatch.

    The samples are cast to float32 as they are, unless jax's 64-bit mode is on and they are
    float64, so the statistic is right within the range of float32: a sample whose squared
    distances overflow it or whose spread lies below its spacing at the offset of the sample
    gives an inf, a NaN or a wrong value, and the caller holds the units. :func:`normalize`
    centres and scales a pair of samples into the range and gives the scale that undoes it.

    Parameters
    ----------
    x1, x2 : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``; a sample may lie on
        the device already.
    skip_check : bool, default=False
        Skip the validation of the samples: the caller vouches for two-dimensional samples
        of the same number of features, neither empty, whose values are all finite. A sample
        that breaks one of these then gives a wrong statistic, a NaN, or an error of jax in
        place of the `ValueError`; which of the three comes out depends on the version of jax.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the two samples have different numbers of
        features, a sample is empty, or a sample holds a value that is not finite: a NaN
        or an Inf in a coordinate makes every distance that touches it meaningless. None
        of these is checked with ``skip_check=True``.
    TypeError
        If ``skip_check`` is not a bool.

    See Also
    --------
    ndtest.energy.energy_distance : the statistic with numpy.
    """
    x1, x2 = _as_jax_energy_samples(x1, x2, skip_check=skip_check)
    return _energy_distance_kernel(x1, x2)


@jax.jit
def _energy_distance_kernel(x1: jax.Array, x2: jax.Array) -> jax.Array:
    """The energy distance of two samples that lie on the device, in one jitted call compiled
    once per shapes and dtype: eagerly, every operation of it is dispatched on its own and
    materializes its intermediate arrays, where the jitted call fuses them."""
    d_xx = _jax_cdist(x1, x1)
    d_yy = _jax_cdist(x2, x2)
    d_xy = _jax_cdist(x1, x2)
    return 2.0 * jnp.mean(d_xy) - jnp.mean(d_xx) - jnp.mean(d_yy)


@partial(jax.jit, static_argnames=("batch_size",))
def _energy_test_jax_kernel(
    x1: jax.Array, x2: jax.Array, masks: jax.Array, batch_size: int | None, r_tol: float
) -> jax.Array:
    """Observed statistic and the two tail counts of :func:`energynd2s_jax` for relabelling
    masks drawn on the host, as the CPU device draws them, or for none at all: one jitted
    call. ``r_tol`` is traced, so a tolerance changes no compilation."""
    return _energy_test_of_masks(x1, x2, masks, batch_size, r_tol)


@partial(jax.jit, static_argnames=("permutations", "batch_size"))
def _energy_test_jax_kernel_drawn(
    x1: jax.Array,
    x2: jax.Array,
    seed: jax.Array,
    permutations: int,
    batch_size: int | None,
    *,
    r_tol: float,
) -> jax.Array:
    """Observed statistic and the two tail counts of :func:`energynd2s_jax` with the
    `permutations` relabelling masks drawn inside the call from the key of `seed` through
    :func:`ndtest.permutation_jax._xla_relabel_rows`: on a device where every eager operation
    costs a host dispatch, the draw and the statistics are one dispatch, and the key is
    built on the device from the seed, which saves the transfer of a key drawn on the host.
    The relabellings are those of the CPU device from the same seed. Compiled once per sample
    shapes, number of relabellings and ``batch_size``."""
    key = jax.random.PRNGKey(seed)
    relabellings = _xla_relabel_rows(key, permutations, x1.shape[0] + x2.shape[0])
    masks = (relabellings < x1.shape[0]).astype(x1.dtype)
    return _energy_test_of_masks(x1, x2, masks, batch_size, r_tol)


def _energy_test_of_masks(
    x1: jax.Array, x2: jax.Array, masks: jax.Array, batch_size: int | None, r_tol: float
) -> jax.Array:
    """Observed statistic and the two tail counts of :func:`energynd2s_jax` from the
    relabelling masks ``(P, n)``, a relabelled statistic within ``r_tol`` times the mean of
    the pooled distance matrix of the observed one counting in both tails: compiled once per
    sample shapes, number of relabellings and ``batch_size``."""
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
    tol = r_tol * total / z.shape[0] ** 2
    count_ge = jnp.sum(stats[1:] >= stats[0] - tol)
    count_le = jnp.sum(stats[1:] <= stats[0] + tol)
    return jnp.stack([stats[0], count_ge, count_le])


def _as_jax_float(a: ArrayLike) -> jax.Array:
    """``a`` as a jax array in its own floating dtype: a float input keeps its
    precision (float64 stays float64 under jax's 64-bit mode), anything else
    becomes jax's default float. A floating jax array is returned as it lies:
    `jnp.asarray` would dispatch it again, a fixed cost on a GPU."""
    if isinstance(a, jax.Array) and jnp.issubdtype(a.dtype, jnp.floating):
        return a
    arr = jnp.asarray(a)
    return arr if jnp.issubdtype(arr.dtype, jnp.floating) else arr.astype(jnp.array(0.0).dtype)


def _split_masks(nx: int, n: int, dtype: jax.dtypes.DTypeLike) -> jax.Array:
    """The membership mask of the observed split: 1 for the first ``nx`` of
    the ``n`` pooled points, 0 for the rest."""
    return jnp.concatenate([jnp.ones(nx, dtype=dtype), jnp.zeros(n - nx, dtype=dtype)])


def _relabelling_masks(n: int, nx: int, count: int, key: jax.Array) -> jax.Array:
    """Membership masks of ``count`` random relabellings of a pooled sample of ``n`` points,
    drawn with `jax.random` from `key`: an array of shape ``(count, n)`` whose
    row is 1 where the relabelling puts the point into the first sample, which has ``nx``
    points. The CPU device takes this path; the other devices draw the masks inside
    :func:`_energy_test_jax_kernel_drawn`."""
    relabellings = _permutation_rows(key, count, n)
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


@partial(jax.jit, static_argnames=("nx", "batch_size", "law"))
def _energy_null_jax_kernel(z: jax.Array, nx: int, batch_size: int | None, law: str) -> jax.Array:
    """The ingredients of the closed-form null in one jitted call: the observed statistic,
    then the trace, the sum of the squared entries and the sum of the squared diagonal of
    the centered matrix ``A = -C d C``, then what the law adds, the trace of its cube for
    the three-moment law and its eigenvalues, largest first, for the quadratic law. With
    `batch_size` the pooled distance matrix is walked in slabs that are never held together;
    the trace of the cube is then a sum over the pairs of slabs of the product of two slabs,
    so every slab is built once more per slab."""
    n = z.shape[0]
    if batch_size is None:
        d = _jax_cdist(z, z)
        eye = _split_masks(nx, n, z.dtype)[None]
        left, total = _exact_dot(eye, d), jnp.sum(d)
        stat = _energy_stats_from_left(left, eye, total, nx)[0]
        row_mean = jnp.mean(d, axis=1)
        centered = -(d - row_mean[:, None] - row_mean[None, :] + jnp.mean(d))
        sums = jnp.stack(
            [stat, jnp.trace(centered), jnp.sum(centered**2), jnp.sum(jnp.diagonal(centered) ** 2)]
        )
        if law == "rank_one":
            return sums
        if law == "three_moment":
            squared = _exact_dot(centered, centered)
            return jnp.concatenate([sums, jnp.sum(squared * centered)[None]])
        return jnp.concatenate([sums, jnp.linalg.eigvalsh(centered)[::-1]])

    z_padded, valid, b, n_blocks = _pad_rows(z, batch_size)
    in_first = jnp.arange(n_blocks * b) < nx
    in_second = (1 - in_first).astype(z.dtype)

    def block_sums(i: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Row sums of slab `i`, its total, and the sums of its distances within the first
        sample and between the two samples."""
        d_ij, _ = _blocked_slab(i, z_padded, valid, b)
        rows_first = d_ij * jax.lax.dynamic_slice(in_first, (i * b,), (b,))[:, None]
        return (
            jnp.sum(d_ij, axis=1),
            jnp.sum(d_ij),
            jnp.sum(rows_first * in_first[None, :]),
            jnp.sum(rows_first * in_second[None, :]),
        )

    rows, totals, s_xx, s_xy = jax.lax.map(block_sums, jnp.arange(n_blocks))
    total, s_xx, s_xy = jnp.sum(totals), jnp.sum(s_xx), jnp.sum(s_xy)
    ny = n - nx
    stat = 2 * s_xy / (nx * ny) - s_xx / nx**2 - (total - s_xx - 2 * s_xy) / ny**2
    row_mean = jnp.concatenate([rows.reshape(-1)[:n] / n, jnp.zeros(n_blocks * b - n, z.dtype)])
    grand_mean = total / n**2

    def centered_slab(i: jax.Array) -> jax.Array:
        """Slab `i` of the centered matrix, zero at the padding."""
        d_ij, valid_i = _blocked_slab(i, z_padded, valid, b)
        row_i = jax.lax.dynamic_slice(row_mean, (i * b,), (b,))
        return (
            -(d_ij - row_i[:, None] - row_mean[None, :] + grand_mean)
            * valid[None, :]
            * valid_i[:, None]
        )

    def cube_share(a_ij: jax.Array) -> jax.Array:
        """The share of a slab ``a_ij = A[I, :]`` in the trace of the cube of ``A``: the
        blocks ``A[I, :] @ A[:, J]`` against ``A[I, J]``, one block of columns at a time."""

        def columns(j: jax.Array) -> jax.Array:
            product = _exact_dot(a_ij, centered_slab(j).T)
            a_block = jax.lax.dynamic_slice(a_ij, (0, j * b), (b, b))
            return jnp.sum(product * a_block)

        return jnp.sum(jax.lax.map(columns, jnp.arange(n_blocks)))

    zero = jnp.zeros((), dtype=z.dtype)

    def slab_sums(
        carry: tuple[jax.Array, jax.Array, jax.Array, jax.Array], i: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array, jax.Array], None]:
        """Add the contributions of slab `i` to the three sums, and to the trace of the cube
        when the three-moment law asks for it."""
        a_ij = centered_slab(i)
        diagonal = jnp.diagonal(jax.lax.dynamic_slice(a_ij, (0, i * b), (b, b)))
        trace, sq_sum, diag_sq, cube = carry
        if law == "three_moment":
            cube = cube + cube_share(a_ij)
        return (
            trace + jnp.sum(diagonal),
            sq_sum + jnp.sum(a_ij**2),
            diag_sq + jnp.sum(diagonal**2),
            cube,
        ), None

    (trace, sq_sum, diag_sq, cube), _ = jax.lax.scan(
        slab_sums, (zero, zero, zero, zero), jnp.arange(n_blocks)
    )
    sums = jnp.stack([stat, trace, sq_sum, diag_sq])
    return sums if law == "rank_one" else jnp.concatenate([sums, cube[None]])


def _energy_null_jax(
    x1: jax.Array,
    x2: jax.Array,
    law: str,
    batch_size: int | None,
    *,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
) -> tuple[EnergyNull, float | None]:
    """The closed-form null of `law` on the device: the device gives the sums of the
    centered matrix, and under the three-moment law the trace of its cube; the host turns
    them into the exact mean and standard deviation, the standardized statistic and the
    p-value, in float64. Returns the :class:`EnergyNull` and, for the quadratic law, its
    lower-tail probability (None otherwise)."""
    nx = x1.shape[0]
    n = nx + x2.shape[0]
    if n < 4:
        raise ValueError(f"the closed-form null needs at least 4 pooled points, not {n}")
    out = np.asarray(
        _energy_null_jax_kernel(jnp.concatenate([x1, x2]), nx, batch_size, law),
        dtype=np.float64,
    )
    stat, trace, sq_sum, diag_sq = out[:4]
    return _assemble_energy_null(
        _NullSums(
            stat,
            trace,
            sq_sum,
            diag_sq,
            nx,
            n,
            float(out[4]) if law == "three_moment" else None,
            out[4:] if law == "quadratic" else None,
        ),
        law=law,
        work_cap=work_cap,
        inversion_bytes=inversion_bytes,
    )


def energy_null_jax(
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    scale: ArrayLike | None = None,
    law: str = DEFAULT_NULL_LAW,
    batch_size: int | None = None,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
    skip_check: bool = False,
) -> EnergyNull:
    """Closed-form permutation null of the energy distance between ``x1`` and ``x2``, on a
    jax device: :func:`ndtest.energy.energy_null` with the pooled distance matrix and the
    sums of its centered form computed on the device, in its working dtype, float32 unless
    jax's 64-bit mode is on and the samples are float64: a sample outside the range of
    float32 (squared distances overflowing it, or a spread below its spacing at the offset
    of the sample) gives a wrong null, and the caller holds the units; :func:`normalize`
    centres and scales a pair of samples into the range, and the statistic it returns is in
    the units of the samples given to it.

    Parameters
    ----------
    x1, x2 : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``; a sample may lie
        on the device already.
    scale, law, batch_size, work_cap, inversion_bytes
        The options of :func:`ndtest.energy.energy_null`.
    skip_check : bool, default=False
        Skip the validation of the samples, as in :func:`energy_distance_jax`: the check
        reads the samples on the host and copies back a sample that already lies on the
        device, and with ``skip_check=True`` a device-resident sample reaches the kernel
        without that copy. The caller vouches for two-dimensional samples of the same
        number of features, neither empty, whose values are all finite; the check for
        fewer than 4 pooled points and for a pooled sample without spread stays. A sample
        that breaks one of these then gives a wrong null, a NaN, or an error of jax in
        place of the `ValueError`; which of the three comes out depends on the version of jax.

    Returns
    -------
    EnergyNull
        Observed statistic, exact null moments, ``z``, ``p``, and law fields, as
        :func:`ndtest.energy.energy_null` returns them.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of features differ, a sample is
        empty or holds a value that is not finite, ``law`` is unknown, ``batch_size``,
        ``work_cap`` or ``inversion_bytes`` is invalid, ``batch_size`` is given with
        ``law='quadratic'``, the pooled sample holds fewer than 4 points, or it has no
        spread. None of the sample checks runs with ``skip_check=True``.
    TypeError
        If ``skip_check`` is not a bool.
    """
    _check_law(law)
    work_cap, inversion_bytes = _check_quadratic_budgets(work_cap, inversion_bytes, law=law)
    batch_size, _, _ = _check_layout(batch_size, None, None, law)
    x1, x2 = _as_jax_energy_samples(x1, x2, skip_check=skip_check)
    # the jax arrays go in as they are: a None or a numeric `scale` reads their shape alone,
    # and only the "unit_variance" preset copies the pooled sample back to the host
    scale = _resolve_scale(scale, x1, x2)
    if scale is not None:
        scale = jnp.asarray(scale, dtype=x1.dtype)
        x1 = x1 * scale
        x2 = x2 * scale
    return _energy_null_jax(
        x1, x2, law, batch_size, work_cap=work_cap, inversion_bytes=inversion_bytes
    )[0]


# Byte budget for one block of int32 relabelling orders in the chunked test:
# 64 MiB holds 2^24 order indices (4 bytes per entry).
_CHUNK_BLOCK_BYTES = 2**26


def _chunk_block_size(n: int, chunk_block_bytes: int = _CHUNK_BLOCK_BYTES) -> int:
    """Number of relabellings per block in :func:`_energy_test_chunked_jax`."""
    return max(1, chunk_block_bytes // (4 * n))


@partial(jax.jit, static_argnames=("nx", "chunk_size", "chunk_iter", "chunk_unbiased"))
def _energy_test_chunked_jax_kernel(
    z: jax.Array,
    orders: jax.Array,
    keys: jax.Array,
    *,
    nx: int,
    chunk_size: int,
    chunk_iter: int,
    chunk_unbiased: bool = False,
) -> jax.Array:
    """The chunked statistics of :func:`_chunked_statistics` for orders and start keys drawn
    on the host, as the CPU device draws them, and for the observed split: one jitted call."""
    return _chunked_statistics(
        z,
        orders,
        keys,
        nx=nx,
        chunk_size=chunk_size,
        chunk_iter=chunk_iter,
        chunk_unbiased=chunk_unbiased,
    )


@partial(jax.jit, static_argnames=("nx", "chunk_size", "chunk_iter", "chunk_unbiased", "draws"))
def _energy_test_chunked_jax_kernel_drawn(  # noqa: PLR0913 - the options are those of the test; a grouping would change the call
    z: jax.Array,
    key: jax.Array,
    key_starts: jax.Array,
    first: jax.Array,
    *,
    nx: int,
    chunk_size: int,
    chunk_iter: int,
    chunk_unbiased: bool = False,
    draws: int,
) -> jax.Array:
    """The chunked statistics of :func:`_chunked_statistics` for relabellings ``first`` to
    ``first + draws - 1`` drawn inside the call: the orders of the pooled sample from `key`
    through :func:`ndtest.permutation_jax._xla_relabel_rows` and the start key of every
    statistic from `key_starts` folded in with its number, so on a device where every eager
    operation costs a host dispatch one block of relabellings is one dispatch. ``first`` may
    be a traced value; ``draws`` fixes the shape of the result. The statistics are those of
    the CPU device from the same keys."""
    orders = _xla_relabel_rows(key, draws, z.shape[0], first)
    keys = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(key_starts, jnp.arange(draws) + first)
    return _chunked_statistics(
        z,
        orders,
        keys,
        nx=nx,
        chunk_size=chunk_size,
        chunk_iter=chunk_iter,
        chunk_unbiased=chunk_unbiased,
    )


@partial(jax.jit, static_argnames=("nx", "n"))
def _observed_order(key: jax.Array, nx: int, n: int) -> jax.Array:
    """The order of the pooled sample of the observed split of the chunked test, drawn inside
    one jitted call: a random order of the first ``nx`` points and one of the rest, from the
    two halves of `key`."""
    key_first, key_second = jax.random.split(key)
    return jnp.concatenate(
        [_xla_relabel_rows(key_first, 1, nx)[0], nx + _xla_relabel_rows(key_second, 1, n - nx)[0]]
    )


def _chunked_statistics(
    z: jax.Array,
    orders: jax.Array,
    keys: jax.Array,
    *,
    nx: int,
    chunk_size: int,
    chunk_iter: int,
    chunk_unbiased: bool = False,
) -> jax.Array:
    """The chunked statistics of the splits whose orders of the pooled sample ``z`` are the
    rows of ``orders``, one jitted call that is compiled once per sample shape and chunk
    options. A split takes the first ``nx`` points of its order as its first sample and the
    rest as its second. Its statistic is the chunked estimate of
    :func:`ndtest.energy._energy_test_chunked`: the average of `chunk_iter` energy distances
    of random sub-samples, one of each sample. A sub-sample is a block of `chunk_size`
    consecutive points of its sample in the order of the split, from a start that ``keys``
    gives to every estimate, to the end of the sample and around: a sub-sample drawn without
    replacement. Returns, per order, the estimate and the mean of the pooled distance
    matrices of its sub-sample pairs, the scale of a tie; shape ``(len(orders), 2)``."""
    ny = z.shape[0] - nx
    c_a, c_b = min(chunk_size, nx), min(chunk_size, ny)
    scale_xx, scale_yy = _chunk_within_scales(nx, ny, chunk_size, chunk_unbiased)

    def chunk_distance(a: jax.Array, b: jax.Array) -> jax.Array:
        d_xx = _jax_cdist(a, a)
        d_yy = _jax_cdist(b, b)
        d_xy = _jax_cdist(a, b)
        s_xx, s_yy, s_xy = jnp.sum(d_xx), jnp.sum(d_yy), jnp.sum(d_xy)
        return jnp.stack(
            [
                2.0 * jnp.mean(d_xy) - scale_xx * jnp.mean(d_xx) - scale_yy * jnp.mean(d_yy),
                (s_xx + s_yy + 2 * s_xy) / (a.shape[0] + b.shape[0]) ** 2,
            ]
        )

    def estimate(order: jax.Array, key: jax.Array) -> jax.Array:
        key_a, key_b = jax.random.split(key)
        starts_a = jax.random.randint(key_a, (chunk_iter,), 0, nx)
        starts_b = jax.random.randint(key_b, (chunk_iter,), 0, ny)
        pos_a = (starts_a[:, None] + jnp.arange(c_a)[None, :]) % nx
        pos_b = nx + (starts_b[:, None] + jnp.arange(c_b)[None, :]) % ny
        return jnp.mean(jax.vmap(chunk_distance)(z[order[pos_a]], z[order[pos_b]]), axis=0)

    return jax.lax.map(lambda args: estimate(*args), (orders, keys))


def _energy_test_chunked_jax(  # noqa: PLR0913 - the options are those of the test; a grouping would change the call
    z: jax.Array,
    permutations: int,
    seed: int,
    *,
    nx: int,
    chunk_size: int,
    chunk_iter: int,
    chunk_unbiased: bool = False,
    chunk_block_bytes: int = _CHUNK_BLOCK_BYTES,
    r_tol: float = 0.0,
) -> tuple[float, int, int]:
    """Observed statistic and the two tail counts of the chunked test on the device, a
    relabelled estimate within ``r_tol`` times the mean sub-sample distance of the observed
    estimate counting in both tails.

    The relabellings are the rows of :func:`_permutation_rows` under `seed`, drawn in blocks
    whose int32 orders stay within `chunk_block_bytes`; a row depends on the seed and on its number
    only, so the blocks change no statistic. The observed statistic keeps the split and gives
    each sample a random order of its own, so that its sub-samples are drawn like those of the
    relabellings. On a CPU device the rows are drawn eagerly and numpy sorts them; on every
    other device each block, and the order of the observed split, is drawn inside its jitted
    call (:func:`_energy_test_chunked_jax_kernel_drawn`, :func:`_observed_order`).
    """
    n = z.shape[0]
    key_observed, key_relabelled, key_observed_starts, key_starts = jax.random.split(
        jax.random.PRNGKey(seed), 4
    )
    options = {
        "nx": nx,
        "chunk_size": chunk_size,
        "chunk_iter": chunk_iter,
        "chunk_unbiased": chunk_unbiased,
    }
    on_cpu = _is_cpu(key_relabelled)
    if on_cpu:
        key_first, key_second = jax.random.split(key_observed)
        observed = jnp.concatenate(
            [
                _permutation_rows(key_first, 1, nx)[0],
                nx + _permutation_rows(key_second, 1, n - nx)[0],
            ]
        )
    else:
        observed = _observed_order(key_observed, nx, n)
    observed_estimate = np.asarray(
        _energy_test_chunked_jax_kernel(z, observed[None], key_observed_starts[None], **options)
    )[0]
    test_stat, mean_distance = float(observed_estimate[0]), float(observed_estimate[1])
    tol = r_tol * mean_distance
    count_ge = count_le = 0
    block = _chunk_block_size(n, chunk_block_bytes)
    for begin in range(0, permutations, block):
        end = min(begin + block, permutations)
        if on_cpu:
            orders = _permutation_rows(key_relabelled, end - begin, n, first=begin)
            keys_starts = jax.vmap(jax.random.fold_in, in_axes=(None, 0))(
                key_starts, jnp.arange(begin, end)
            )
            stats = _energy_test_chunked_jax_kernel(z, orders, keys_starts, **options)[:, 0]
        else:
            stats = _energy_test_chunked_jax_kernel_drawn(
                z, key_relabelled, key_starts, begin, draws=end - begin, **options
            )[:, 0]
        count_ge += int(jnp.sum(stats >= test_stat - tol))
        count_le += int(jnp.sum(stats <= test_stat + tol))
    return test_stat, count_ge, count_le


def energynd2s_jax(  # noqa: PLR0913 - the options are those of the test; a grouping would change the call
    x1: ArrayLike,
    x2: ArrayLike,
    *,
    permutations: int | None = 200,
    seed: int | None = None,
    scale: ArrayLike | None = None,
    batch_size: int | None = None,
    chunk_size: int | None = None,
    chunk_iter: int | None = None,
    chunk_unbiased: bool = False,
    law: str | None = None,
    chunk_block_bytes: int = _CHUNK_BLOCK_BYTES,
    r_tol: float = 0.0,
    work_cap: int | None = _QF_WORK,
    inversion_bytes: int = _INVERSION_BYTES,
    skip_check: bool = False,
) -> tuple[float, float, float | None]:
    """Two-sample test on the energy distance, on a jax device.

    The statistic, the scaling, the chunked estimation and the two p-values are those of
    :func:`ndtest.energy.energynd2s`: the upper and the lower tail of the permutation null,
    whose two-tailed p-value is ``min(1, 2 min(p_upper, p_lower))``. The relabellings are the
    ranks of random keys that `jax.random` draws for `seed`, so the same seed does not give the
    p-values of the CPU test. With ``permutations=None`` no relabelling is drawn and the
    p-values are those of the closed-form null under ``law``. The whole pooled distance matrix
    is held on the device unless `batch_size` is given, and never in the chunked mode. The
    samples are cast to float32 as they are, unless jax's 64-bit mode is on and they are
    float64, so the test is right within the range of float32: a sample whose squared
    distances overflow it or whose spread lies below its spacing at the offset of the sample
    gives a wrong statistic or a NaN, and the caller holds the units; :func:`normalize`
    centres and scales a pair of samples into the range and gives the scale that undoes it
    on the statistic.

    Parameters
    ----------
    x1, x2 : array_like
        Samples of shapes ``(N, D)`` and ``(M, D)`` with matching ``D``; a sample may lie on
        the device already.
    permutations : int or None, default=200
        Number of random relabellings of the pooled sample that estimate the two p-values;
        each is a multiple of ``1 / (1 + permutations)`` and never 0. None returns instead
        the p-values of the closed-form null under ``law``.
    seed : int or None, optional
        Seed of the relabellings, a non-negative integer below `2^32 - 1`. None draws a fresh
        seed. The closed-form p-values draw nothing.
    skip_check : bool, default=False
        Skip the validation of the samples, as in :func:`energy_distance_jax`: the check
        reads the samples on the host and copies back a sample that already lies on the
        device, and with ``skip_check=True`` a device-resident sample reaches the kernel
        without that copy. The caller vouches for two-dimensional samples of the same
        number of features, neither empty, whose values are all finite; a sample that breaks
        one of these then gives a wrong statistic, a NaN, or an error of jax in place of
        the `ValueError`, and which of the three comes out depends on the version of jax.
    scale : array_like, {'unit_variance'}, or None, optional
        Per-feature multipliers ``(D,)`` applied before the distances, or ``'unit_variance'``,
        as in :func:`ndtest.energy.energynd2s`.
    batch_size : int or None, optional
        Size of the row blocks in which the pooled distance matrix is accumulated instead
        of being held whole on the device. The chunked mode holds none of it, and the
        quadratic law needs all of it.
    chunk_size, chunk_iter : int or None, optional
        The Monte Carlo estimation of every statistic, as in
        :func:`ndtest.energy.energynd2s` (provide both or neither, both positive): each
        statistic, the observed one and that of every relabelling, is the average of
        ``chunk_iter`` energy distances, each between random sub-samples of ``chunk_size``
        points of the two samples, drawn without replacement. No pooled distance matrix
        is built.
    chunk_unbiased : bool, default=False
        When True in chunked mode, exclude sub-sample self-pairs and scale back by the
        whole samples' self-pair shares so the estimate is unbiased for the whole-sample
        V-statistic energy distance, as in :func:`ndtest.energy.energynd2s`. Requires
        ``chunk_size >= 2`` and both samples to have at least 2 points; refused outside
        chunked mode.
    law : {'three_moment', 'rank_one', 'quadratic'} or None, optional
        Law of the closed-form null that gives the p-values when ``permutations`` is None;
        None is ``'three_moment'``. ``'rank_one'`` and ``'three_moment'`` give no
        ``p_lower`` (None), having no probability mass below their lower support boundary;
        ``'quadratic'`` gives both, None again where its inversion fell back past
        ``work_cap``. With a number of relabellings it must be left None.
    chunk_block_bytes : int, default=2**26
        Byte budget of one block of int32 relabelling orders in chunked mode (64 MiB by
        default, holding ``2^24`` order indices). Non-default values are refused outside
        chunked mode: the test on the whole samples draws all its relabelling masks at once,
        and ``batch_size`` blocks the pooled distance matrix there.
    r_tol : float, default=0
        Ties of the permutation comparison, relative to the mean of the pooled distance
        matrix, as in :func:`ndtest.energy.energynd2s`; in chunked mode, relative to the
        mean distance of the sub-samples of the observed estimate. 0 compares exactly. The
        default is 0 because the float32 of the device rounds a tie to within `2.5e-5` of
        that mean at most, a hundred to two hundred of its roundings by the version of XLA,
        where a continuous sample has relabelled statistics that are not ties at `1e-7`: a
        tolerance wide enough for the ties takes in statistics that are not ties too. `3e-5`
        takes in every tie of a binary feature at 5 percent, whose nearest other statistic
        lies at `1.6e-4` times that mean, and 0.85 to 4.4 percent of the relabellings of
        continuous samples, each p-value growing by that share; a balanced binary feature has
        its nearest other statistic at `5e-5` times that mean and above, too close to the
        rounding for a tolerance to separate the two. In chunked mode the sub-samples are
        smaller and their sums round less, so the window is wider there. Under jax's 64-bit
        mode the discrepancies are those of the CPU test and `1e-8` takes in the ties alone.
        Non-default values are refused with ``permutations=None``.
    work_cap : int or None, default=20_000_000
        Maximum ``n_panels * n_positive_eigenvalues`` product integrated on the host by
        Imhof's inversion under ``permutations=None`` and ``law='quadratic'`` before
        falling back to the three-moment law. None removes the cap. Non-default values are
        refused outside ``law='quadratic'``.
    inversion_bytes : int, default=2**24
        Byte budget for one chunk's ``(panels, 16, n_terms)`` float64 tensor during
        host-side Imhof inversion under ``permutations=None`` and ``law='quadratic'``
        (16 MiB by default). Non-default values are refused outside ``law='quadratic'``.

    Returns
    -------
    test_stat : float
        Energy distance between ``x1`` and ``x2``, or its Monte Carlo estimate with the
        chunk options.
    p_upper : float
        The p-value of the upper tail: with a number of relabellings the probability, under
        the null hypothesis, of a statistic at least as large as the observed one; with
        ``permutations=None`` the upper-tail p-value of the closed-form null.
    p_lower : float or None
        The p-value of the lower tail; None with ``permutations=None`` under ``'rank_one'``
        and ``'three_moment'``, and under ``'quadratic'`` where the inversion fell back.

    Raises
    ------
    ValueError
        If a sample is not two-dimensional, the numbers of features differ, a sample is
        empty or holds a value that is not finite, ``permutations`` is negative, not an
        integer or a boolean, `scale`, `batch_size`, the chunk options, `r_tol`, or the
        budget options (`chunk_block_bytes`, `work_cap`, `inversion_bytes`) are invalid, or
        the options name no
        test: ``law`` with a number of relabellings, ``permutations=None`` with the chunk
        options, `batch_size` with the chunk options, the quadratic law with
        `batch_size`, a non-default `chunk_block_bytes` outside chunked mode, a non-default
        `r_tol` with ``permutations=None``, or a non-default
        `work_cap` / `inversion_bytes` outside ``law='quadratic'``. The sample checks do not
        run with ``skip_check=True``.
    TypeError
        If ``skip_check`` is not a bool.
    """
    permutations = _check_optional_nonnegative_int("permutations", permutations)
    chunked = chunk_size is not None or chunk_iter is not None or bool(chunk_unbiased)
    law = _law_of_test(permutations, law, chunked=chunked)
    chunk_block_bytes = _check_mode_budget(
        "chunk_block_bytes",
        chunk_block_bytes,
        default=_CHUNK_BLOCK_BYTES,
        active=law is None and chunked,
        inactive_message=(
            "chunk_block_bytes applies to chunked mode only in energynd2s_jax; "
            "use batch_size to block the pooled distance matrix"
        ),
    )
    r_tol = _check_relative_tolerance("r_tol", r_tol)
    if law is not None and r_tol != 0.0:
        raise ValueError("r_tol applies to the permutation p-values only in energynd2s_jax")
    work_cap, inversion_bytes = _check_quadratic_budgets(work_cap, inversion_bytes, law=law)
    x1, x2 = _as_jax_energy_samples(x1, x2, skip_check=skip_check)
    batch_size, chunk_size, chunk_iter = _check_layout(
        batch_size,
        chunk_size,
        chunk_iter,
        law,
        chunk_unbiased=chunk_unbiased,
        nx=x1.shape[0],
        ny=x2.shape[0],
    )
    scale = _resolve_scale(scale, x1, x2)
    if scale is not None:
        scale = jnp.asarray(scale, dtype=x1.dtype)
        x1 = x1 * scale
        x2 = x2 * scale
    if law is not None:
        null, p_lower = _energy_null_jax(
            x1, x2, law, batch_size, work_cap=work_cap, inversion_bytes=inversion_bytes
        )
        return null.stat, null.p, p_lower
    if seed is None:
        seed = _fresh_seed()
    if chunk_size is not None:
        test_stat, count_ge, count_le = _energy_test_chunked_jax(
            jnp.concatenate([x1, x2], axis=0),
            permutations,
            seed,
            nx=x1.shape[0],
            chunk_size=chunk_size,
            chunk_iter=chunk_iter,
            chunk_unbiased=chunk_unbiased,
            chunk_block_bytes=chunk_block_bytes,
            r_tol=r_tol,
        )
        return _assemble_pvalue(test_stat, count_ge, count_le, permutations=permutations)
    n = x1.shape[0] + x2.shape[0]
    if permutations and _is_cpu(x1):
        key = jax.random.PRNGKey(seed)
        masks = _relabelling_masks(n, x1.shape[0], permutations, key)
        out = _energy_test_jax_kernel(x1, x2, masks.astype(x1.dtype), batch_size, r_tol)
    elif permutations:
        out = _energy_test_jax_kernel_drawn(
            x1, x2, _key_argument(seed), permutations, batch_size, r_tol=r_tol
        )
    else:
        out = _energy_test_jax_kernel(x1, x2, jnp.zeros((0, n), x1.dtype), batch_size, r_tol)
    # one transfer of the whole output: each scalar read on its own is a dispatch
    test_stat, count_ge, count_le = np.asarray(out)
    return _assemble_pvalue(test_stat, int(count_ge), int(count_le), permutations=permutations)
